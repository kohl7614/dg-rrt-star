"""Amortised prior: build an offline library of solved queries, then answer new
queries by *retrieval + repair* instead of running a planner from scratch.

Why this and not a neural network
---------------------------------
The prior-quality study says the final path cost tracks the prior's cost
(Pearson +0.72, slope 0.233).  Expensive planning produces good priors; cheap
planning does not.  Amortisation is the cheapest possible test of "can offline
compute buy a better online prior?": no training, no model, just a library.

Pipeline
--------
offline   for L training queries per map: long RRT* + heavy shortcutting -> path
online    for a new (start, goal): pick the library entry whose endpoints are
          closest, cut the sub-path between the nearest waypoints, splice the
          real start/goal on with a local RRT repair, then refine with tube(4k)

Compared against the current best practice: a fresh RRT-Connect prior (~19 ms)
+ tube(4k).  Reported cost includes the amortised build time (build / n_queries)
so the comparison is honest.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import problem as P                                        # noqa: E402
from problem import Arm7Problem                            # noqa: E402
from planners7d import RRTStar, shortcut_path              # noqa: E402
from repair import splice_repair, local_connect, path_cost  # noqa: E402
from run_baselines import MAX_STEP, REWIRE, SHORTCUT_TRIES, TUBE_RADIUS  # noqa: E402
from run_prior_ablation import acquire                     # noqa: E402

MAPS = ("sparse_a", "cluttered_a", "wall_a")
LIB_ITERS = 12000
ITERS = 4000
N_LIB = 24
N_QUERY = 10


# ----------------------------------------------------------------------
# query generation
# ----------------------------------------------------------------------

def gen_pairs(scen: str, n: int, seed: int, use_side: bool = True):
    from make_scenarios import candidate_pairs
    prob = Arm7Problem(scen)
    try:
        rng = np.random.default_rng(seed)
        cand = candidate_pairs(prob, n_samples=max(160, n * 10), rng=rng)
        side = P.SIDE_CONSTRAINTS.get(scen) if use_side else None
        out, used = [], set()
        for i in range(len(cand)):
            for j in range(i + 1, len(cand)):
                if len(out) >= n:
                    return out
                qa, ea = cand[i]
                qb, eb = cand[j]
                if float(np.linalg.norm(eb - ea)) < 0.60:
                    continue
                if side is not None and not side(ea, eb):
                    continue
                if (i, j) in used:
                    continue
                if prob.is_valid_edge(qa, qb):
                    continue
                used.add((i, j))
                out.append((qa.tolist(), qb.tolist()))
        return out
    finally:
        prob.close()


# ----------------------------------------------------------------------
# offline library
# ----------------------------------------------------------------------

def build_one(args):
    scen, idx, qs, qg = args
    prob = Arm7Problem(scen)
    try:
        best, best_cost, ms = None, float("inf"), 0.0
        for k in range(2):
            random.seed(50_000 + idx * 2 + k)
            np.random.seed(50_000 + idx * 2 + k)
            pl = RRTStar(prob, max_iter=LIB_ITERS, max_step=MAX_STEP,
                         rewire_radius=REWIRE)
            pl.prob.start = np.asarray(qs, float)
            pl.prob.goal = np.asarray(qg, float)
            t0 = time.perf_counter()
            path, _, _ = pl.plan()
            ms = (time.perf_counter() - t0) * 1000.0
            if not path:
                continue
            short = shortcut_path(prob, path, tries=400)
            c = path_cost(short)
            if c < best_cost:
                best, best_cost = [q.tolist() for q in short], c
        return {"scenario": scen, "idx": idx, "start": qs, "goal": qg,
                "path": best, "cost": best_cost, "build_ms": ms}
    finally:
        prob.close()


# ----------------------------------------------------------------------
# online retrieval + repair
# ----------------------------------------------------------------------

def retrieve(prob, lib, qs, qg):
    """Nearest library entry by endpoint distance, then adapt + repair."""
    if not lib:
        return None, None
    ds = np.array([np.linalg.norm(np.asarray(e["start"]) - qs) for e in lib])
    dg = np.array([np.linalg.norm(np.asarray(e["goal"]) - qg) for e in lib])
    order = np.argsort(ds + dg)
    for k in order[:8]:
        e = lib[k]
        if not e.get("path"):
            continue
        path = [np.asarray(q, float) for q in e["path"]]
        dist_s = [np.linalg.norm(q - qs) for q in path]
        dist_g = [np.linalg.norm(q - qg) for q in path]
        i, j = int(np.argmin(dist_s)), int(np.argmin(dist_g))
        if i > j:
            i, j = j, i
        sub = path[i:j + 1]
        proposal = [qs] + sub + [qg]
        fixed = splice_repair(prob, proposal, max_iter=250, max_step=MAX_STEP)
        if fixed is not None:
            return fixed, e["idx"]
    return None, None


def run_query(args):
    scen, qs, qg, lib, seed, build_ms_total, n_queries = args
    prob = Arm7Problem(scen)
    try:
        qs = np.asarray(qs, float)
        qg = np.asarray(qg, float)
        prob.start, prob.goal = qs, qg

        # --- baseline: fresh cheap prior
        random.seed(seed)
        np.random.seed(seed)
        t0 = time.perf_counter()
        cheap, _, _ = acquire(prob, seed)
        cheap_ms = (time.perf_counter() - t0) * 1000.0

        # --- retrieval prior
        t0 = time.perf_counter()
        retr, src_idx = retrieve(prob, lib, qs, qg)
        retr_ms = (time.perf_counter() - t0) * 1000.0

        out = {"scenario": scen, "seed": seed, "src_idx": src_idx,
               "cheap_ms": cheap_ms, "retr_ms": retr_ms,
               "cheap_cost": path_cost(cheap) if cheap else None,
               "retr_cost": path_cost(retr) if retr else None,
               "build_ms_amortised": build_ms_total / max(1, n_queries)}

        for tag, prior in (("cheap", cheap), ("retr", retr)):
            if prior is None:
                out[f"tube_{tag}_success"] = False
                out[f"tube_{tag}_cost"] = None
                out[f"tube_{tag}_ms"] = None
                continue
            random.seed(seed)
            np.random.seed(seed)
            pl = RRTStar(prob, max_iter=ITERS, max_step=MAX_STEP,
                         rewire_radius=REWIRE, seed_path=prior, tube=TUBE_RADIUS)
            t0 = time.perf_counter()
            path, _, _ = pl.plan()
            ms = (time.perf_counter() - t0) * 1000.0
            short = shortcut_path(prob, path, tries=SHORTCUT_TRIES) if path else []
            out[f"tube_{tag}_success"] = bool(path)
            out[f"tube_{tag}_cost"] = path_cost(short) if short else None
            out[f"tube_{tag}_ms"] = ms
        return out
    finally:
        prob.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["pairs", "library", "query", "all"],
                    default="all")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    res = os.path.join(HERE, "results7d")
    os.makedirs(res, exist_ok=True)

    pairs_path = os.path.join(res, "amort_pairs.json")
    if args.stage in ("pairs", "all"):
        pairs = {m: {"lib": gen_pairs(m, N_LIB, seed=1, use_side=False),
                     "query": gen_pairs(m, N_QUERY, seed=2)} for m in MAPS}
        with open(pairs_path, "w", encoding="utf-8") as f:
            json.dump(pairs, f)
        print("pairs:", {m: (len(v["lib"]), len(v["query"])) for m, v in pairs.items()})

    with open(pairs_path, encoding="utf-8") as f:
        pairs = json.load(f)

    lib_path = os.path.join(res, "amort_library.json")
    if args.stage in ("library", "all"):
        cells = [(m, i, qs, qg) for m in MAPS
                 for i, (qs, qg) in enumerate(pairs[m]["lib"])]
        lib, t0 = {}, time.time()
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futs = {pool.submit(build_one, c): c for c in cells}
            for i, f in enumerate(as_completed(futs), 1):
                r = f.result()
                lib.setdefault(r["scenario"], []).append(r)
                if i % 10 == 0 or i == len(cells):
                    print(f"  library {i}/{len(cells)}  {time.time()-t0:.0f}s", flush=True)
        with open(lib_path, "w", encoding="utf-8") as f:
            json.dump(lib, f)
        print("library built")

    if args.stage in ("query", "all"):
        with open(lib_path, encoding="utf-8") as f:
            lib = json.load(f)
        cells = []
        for m in MAPS:
            build_total = sum(e["build_ms"] for e in lib[m])
            for k, (qs, qg) in enumerate(pairs[m]["query"]):
                cells.append((m, qs, qg, lib[m], 900 + k, build_total, N_QUERY))
        out, t0 = [], time.time()
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futs = {pool.submit(run_query, c): c for c in cells}
            for i, f in enumerate(as_completed(futs), 1):
                out.append(f.result())
                if i % 5 == 0 or i == len(cells):
                    print(f"  query {i}/{len(cells)}  {time.time()-t0:.0f}s", flush=True)
        with open(os.path.join(res, "amort_results.json"), "w", encoding="utf-8") as f:
            json.dump(out, f)
        print("done")


if __name__ == "__main__":
    main()
