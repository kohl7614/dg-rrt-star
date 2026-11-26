"""Oracle-prior upper bound in 7-DOF.

The quality-transfer fit says a prior's excess cost shrinks by ~23% by the time
the planner finishes.  That predicts a *ceiling*: even a perfect prior cannot do
much better than 0.23 x c_opt + 3.27.  This script closes the loop by actually
buying the best prior available -- a long RRT* run, shortened -- and using it as
the seed for every trial.

If ``tube / oracle prior`` lands where the fit predicts, the headroom for a
learned prior is measured, not speculated.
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

SCENARIOS = tuple(P.SCENARIOS)
REF_ITERS = 12000
REF_SEEDS = 6
ITERS = 4000


def build_reference(scen: str):
    """Best path from a long RRT* run, escalated; RRT-Connect as a fallback."""
    from planners7d import RRTConnect

    prob = Arm7Problem(scen)
    try:
        best, best_cost, best_ms = None, float("inf"), None
        for seed in range(REF_SEEDS):
            random.seed(10_000 + seed)
            np.random.seed(10_000 + seed)
            pl = RRTStar(prob, max_iter=REF_ITERS, max_step=MAX_STEP,
                         rewire_radius=REWIRE)
            t0 = time.perf_counter()
            path, _, _ = pl.plan()
            if not path:
                continue
            short = shortcut_path(prob, path, tries=400)
            c = prob.path_cost(short)
            if c < best_cost:
                best, best_cost = [q.tolist() for q in short], c
                best_ms = (time.perf_counter() - t0) * 1000.0

        if best is None:                    # RRT* never connected: use RRT-Connect
            for seed in range(6):
                for budget in (600, 1500, 3000, 6000):
                    random.seed(20_000 + seed)
                    np.random.seed(20_000 + seed)
                    pc = RRTConnect(prob, max_iter=budget, max_step=MAX_STEP)
                    t0 = time.perf_counter()
                    path, _, _ = pc.plan()
                    if path:
                        short = shortcut_path(prob, path, tries=400)
                        c = prob.path_cost(short)
                        if c < best_cost:
                            best, best_cost = [q.tolist() for q in short], c
                            best_ms = (time.perf_counter() - t0) * 1000.0
                        break
                if best is not None:
                    break
        return {"scenario": scen, "path": best, "cost": best_cost,
                "build_ms": best_ms}
    finally:
        prob.close()


def run_one(args):
    scen, ref_cost, ref_path, seed = args
    prob = Arm7Problem(scen)
    try:
        random.seed(seed)
        np.random.seed(seed)
        prior = [np.asarray(q, float) for q in ref_path]
        pl = RRTStar(prob, max_iter=ITERS, max_step=MAX_STEP,
                     rewire_radius=REWIRE, seed_path=prior, tube=TUBE_RADIUS)
        t0 = time.perf_counter()
        path, _, st = pl.plan()
        plan_ms = (time.perf_counter() - t0) * 1000.0
        raw = list(path) if path else []
        short = shortcut_path(prob, raw, tries=SHORTCUT_TRIES) if raw else []
        return {"scenario": scen, "family": P.FAMILY[scen], "variant": "tube_oracle",
                "seed": seed, "success": bool(raw),
                "cost_raw": prob.path_cost(raw) if raw else None,
                "cost_short": prob.path_cost(short) if short else None,
                "prior_cost": ref_cost, "plan_ms": plan_ms,
                "first_iter": st.first_iter}
    finally:
        prob.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=30)
    ap.add_argument("--workers", type=int, default=7)
    args = ap.parse_args()

    print("building reference paths ...", flush=True)
    refs = {}
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=min(6, len(SCENARIOS))) as pool:
        for r in pool.map(build_reference, SCENARIOS):
            refs[r["scenario"]] = r
            bm = r["build_ms"]
            print(f"  {r['scenario']:14s} cost={r['cost']:.2f} "
                  f"build={'n/a' if bm is None else f'{bm:.0f} ms'}", flush=True)
    print(f"reference build took {time.time()-t0:.0f}s", flush=True)

    usable = [s for s in SCENARIOS if refs[s]["path"] is not None]
    missing = [s for s in SCENARIOS if refs[s]["path"] is None]
    if missing:
        print(f"WARNING: no reference path for {missing}; skipped", flush=True)
    cells = [(s, refs[s]["cost"], refs[s]["path"], seed)
             for s in usable for seed in range(args.runs)]
    out_path = os.path.join(HERE, "results7d", "oracle_prior.json")
    done = []
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(run_one, c): c for c in cells}
        for i, f in enumerate(as_completed(futs), 1):
            done.append(f.result())
            if i % 30 == 0 or i == len(cells):
                print(f"  {i}/{len(cells)}  {time.time()-t0:.0f}s", flush=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump({"reference": refs, "runs": done}, fh)
    print(f"done -> {out_path}")


if __name__ == "__main__":
    main()
