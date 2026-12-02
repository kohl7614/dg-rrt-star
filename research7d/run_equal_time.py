"""Equal-time comparison: spend the compute on the prior or on the iterations?

Arms (all 6 scenarios x 30 seeds):
  cheap+4k     RRT-Connect prior (~17 ms)  + tube  4 000 iterations
  cheap+12k    RRT-Connect prior           + tube 12 000 iterations
  ref+4k       long-RRT* reference (~27 s) + tube  4 000 iterations

The reference is built once per scenario and reused across seeds, which is the
honest framing for a fixed query: if the same task is re-planned (after a
disturbance, or for a pick-and-place cell), an expensive prior is an amortised
asset.  Both accounting views are reported:

  per-query   build time counted once against the run
  reused      build time amortised over all 30 seeds of that scenario

Output: results7d/equal_time.json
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
from run_baselines import MAX_STEP, REWIRE, SHORTCUT_TRIES, TUBE_RADIUS  # noqa: E402
from run_prior_ablation import acquire                     # noqa: E402

ARMS = {
    "cheap+4k": ("cheap", 4000),
    "cheap+12k": ("cheap", 12000),
    "ref+4k": ("ref", 4000),
}
REF_ITERS = 12000
REF_SEEDS = 2


# ----------------------------------------------------------------------
# reference priors (one per scenario)
# ----------------------------------------------------------------------

def build_ref(scen: str):
    """Best prior for this scenario, escalated until something feasible exists.

    A long RRT* alone is not reliable enough (it fails outright on the two
    hardest scenarios), so the search escalates over seeds and finally falls
    back to RRT-Connect.  A prior arm that silently has no prior on 2 of 6
    scenarios would make the whole comparison meaningless.
    """
    from planners7d import RRTConnect

    prob = Arm7Problem(scen)
    try:
        best, best_cost, total_ms = None, float("inf"), 0.0

        for k in range(REF_SEEDS):
            random.seed(31_000 + k)
            np.random.seed(31_000 + k)
            pl = RRTStar(prob, max_iter=REF_ITERS, max_step=MAX_STEP,
                         rewire_radius=REWIRE)
            t0 = time.perf_counter()
            path, _, _ = pl.plan()
            total_ms += (time.perf_counter() - t0) * 1000.0
            if not path:
                continue
            short = shortcut_path(prob, path, tries=400)
            c = prob.path_cost(short)
            if c < best_cost:
                best, best_cost = [q.tolist() for q in short], c

        if best is None:                    # escalate with RRT-Connect
            for k in range(8):
                for budget in (600, 1500, 3000, 6000):
                    random.seed(41_000 + k)
                    np.random.seed(41_000 + k)
                    pc = RRTConnect(prob, max_iter=budget, max_step=MAX_STEP)
                    t0 = time.perf_counter()
                    path, _, _ = pc.plan()
                    total_ms += (time.perf_counter() - t0) * 1000.0
                    if path:
                        short = shortcut_path(prob, path, tries=400)
                        c = prob.path_cost(short)
                        if c < best_cost:
                            best, best_cost = [q.tolist() for q in short], c
                        break
                if best is not None:
                    break

        return scen, {"path": best, "cost": best_cost, "build_ms": total_ms}
    finally:
        prob.close()


# ----------------------------------------------------------------------
# arms
# ----------------------------------------------------------------------

def run_cell(args):
    scen, arm, seed, refs = args
    prior_kind, iters = ARMS[arm]
    prob = Arm7Problem(scen)
    try:
        random.seed(seed)
        np.random.seed(seed)

        if prior_kind == "cheap":
            t0 = time.perf_counter()
            prior, _, _ = acquire(prob, seed)
            prior_ms = (time.perf_counter() - t0) * 1000.0
            build_ms = 0.0
        else:
            ref = refs[scen]
            if not ref["path"]:
                return {"scenario": scen, "arm": arm, "seed": seed,
                        "success": False, "cost_short": None, "refine_ms": None,
                        "prior_ms": None, "build_ms": ref["build_ms"],
                        "prior_cost": None}
            prior = [np.asarray(q, float) for q in ref["path"]]
            prior_ms = 0.0
            build_ms = ref["build_ms"]

        if prior is None:
            return {"scenario": scen, "arm": arm, "seed": seed, "success": False,
                    "cost_short": None, "refine_ms": None, "prior_ms": prior_ms,
                    "build_ms": build_ms, "prior_cost": None}

        pl = RRTStar(prob, max_iter=iters, max_step=MAX_STEP,
                     rewire_radius=REWIRE, seed_path=prior, tube=TUBE_RADIUS)
        t0 = time.perf_counter()
        path, _, _ = pl.plan()
        refine_ms = (time.perf_counter() - t0) * 1000.0
        short = shortcut_path(prob, path, tries=SHORTCUT_TRIES) if path else []
        return {"scenario": scen, "arm": arm, "seed": seed,
                "success": bool(path),
                "cost_short": prob.path_cost(short) if short else None,
                "refine_ms": refine_ms, "prior_ms": prior_ms,
                "build_ms": build_ms,
                "prior_cost": prob.path_cost(prior)}
    finally:
        prob.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=30)
    ap.add_argument("--workers", type=int, default=9)
    ap.add_argument("--arms", default="all",
                    help="comma separated subset of arms, or 'all'")
    ap.add_argument("--merge", action="store_true",
                    help="merge with the existing equal_time.json instead of overwriting")
    args = ap.parse_args()

    res = os.path.join(HERE, "results7d")
    os.makedirs(res, exist_ok=True)
    refs_path = os.path.join(res, "equal_time_refs.json")

    if os.path.exists(refs_path):
        with open(refs_path, encoding="utf-8") as f:
            refs = json.load(f)
        print("references: reused cache")
    else:
        print("building reference priors ...", flush=True)
        refs, t0 = {}, time.time()
        with ProcessPoolExecutor(max_workers=6) as pool:
            for scen, r in pool.map(build_ref, P.SCENARIOS):
                refs[scen] = r
                print(f"  {scen:14s} cost={r['cost']:.2f} "
                      f"build={r['build_ms']/1000:.1f}s", flush=True)
        with open(refs_path, "w", encoding="utf-8") as f:
            json.dump(refs, f)
        print(f"references ready in {time.time()-t0:.0f}s", flush=True)

    arm_list = list(ARMS) if args.arms == "all" else args.arms.split(",")
    cells = [(s, a, seed, refs) for s in P.SCENARIOS for a in arm_list
             for seed in range(args.runs)]
    out_path = os.path.join(res, "equal_time.json")
    done, t0 = [], time.time()
    if args.merge and os.path.exists(out_path):
        with open(out_path, encoding="utf-8") as fh:
            done = [r for r in json.load(fh) if r["arm"] not in arm_list]
        print(f"merged: keeping {len(done)} rows from other arms", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(run_cell, c): c for c in cells}
        for i, f in enumerate(as_completed(futs), 1):
            done.append(f.result())
            if i % 50 == 0 or i == len(cells):
                print(f"  {i}/{len(cells)}  {time.time()-t0:.0f}s", flush=True)
                with open(out_path, "w", encoding="utf-8") as fh:
                    json.dump(done, fh)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(done, fh)
    print(f"done in {time.time()-t0:.0f}s -> {out_path}")


if __name__ == "__main__":
    main()
