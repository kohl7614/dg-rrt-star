"""Strongest *cheap* classical pipeline vs the prior-based method.

BIT* was implemented and spot-checked (see report): on sparse_a it reaches
4.58 rad in 0.6 s, i.e. the same as the prior+refine arm (4.54) -- but in this
7-DOF setting it fails outright on cluttered scenes and occasionally takes
minutes, so it cannot serve as the main baseline.  What can:

  classical_light   one RRT-Connect + 150 shortcut attempts
  classical_heavy   5 RRT-Connect restarts, keep the best, 400 shortcut attempts
  informed          4000-iteration Informed RRT*
  tube              cheap prior + 4000-iteration tube refinement  (our method)

All four under identical collision-check accounting.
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
from planners7d import (RRTConnect, RRTStar, InformedRRTStar,  # noqa: E402
                        shortcut_path)
from run_baselines import MAX_STEP, REWIRE, SHORTCUT_TRIES, TUBE_RADIUS  # noqa: E402
from run_prior_ablation import acquire                     # noqa: E402

ARMS = ("classical_light", "classical_heavy", "informed", "tube")
ITERS = 4000


def run_cell(args):
    scen, arm, seed = args
    prob = Arm7Problem(scen)
    try:
        random.seed(seed)
        np.random.seed(seed)
        t0 = time.perf_counter()

        if arm == "classical_light":
            random.seed(seed)
            np.random.seed(seed)
            path, _, _ = RRTConnect(prob, max_iter=1500, max_step=MAX_STEP).plan()
            raw = list(path) if path else []
            short = shortcut_path(prob, raw, tries=SHORTCUT_TRIES) if raw else []
        elif arm == "classical_heavy":
            best, best_cost = None, float("inf")
            for k in range(5):
                random.seed(seed * 100 + k)
                np.random.seed(seed * 100 + k)
                path, _, _ = RRTConnect(prob, max_iter=1500, max_step=MAX_STEP).plan()
                if not path:
                    continue
                c = prob.path_cost(path)
                if c < best_cost:
                    best, best_cost = path, c
            short = shortcut_path(prob, best, tries=400) if best else []
            raw = list(best) if best else []
        elif arm == "informed":
            pl = InformedRRTStar(prob, max_iter=ITERS, max_step=MAX_STEP,
                                 rewire_radius=REWIRE)
            path, _, _ = pl.plan()
            raw = list(path) if path else []
            short = shortcut_path(prob, raw, tries=SHORTCUT_TRIES) if raw else []
        elif arm == "tube":
            prior, _, _ = acquire(prob, seed)
            if prior is None:
                return {"scenario": scen, "arm": arm, "seed": seed,
                        "success": False, "cost_raw": None, "cost_short": None,
                        "ms": None, "checks": prob.state_checks}
            pl = RRTStar(prob, max_iter=ITERS, max_step=MAX_STEP,
                         rewire_radius=REWIRE, seed_path=prior, tube=TUBE_RADIUS)
            path, _, _ = pl.plan()
            raw = list(path) if path else []
            short = shortcut_path(prob, raw, tries=SHORTCUT_TRIES) if raw else []
        else:
            raise ValueError(arm)

        return {"scenario": scen, "arm": arm, "seed": seed,
                "success": bool(raw),
                "cost_raw": prob.path_cost(raw) if raw else None,
                "cost_short": prob.path_cost(short) if short else None,
                "ms": (time.perf_counter() - t0) * 1000.0,
                "checks": prob.state_checks}
    finally:
        prob.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=30)
    ap.add_argument("--workers", type=int, default=9)
    args = ap.parse_args()

    cells = [(s, a, seed) for s in P.SCENARIOS for a in ARMS
             for seed in range(args.runs)]
    out_path = os.path.join(HERE, "results7d", "classical_baseline.json")
    done, t0 = [], time.time()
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
