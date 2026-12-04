"""Prior comparison on public MovingAI mazes (100x100 crops, 8 solvable cases).

Methods, all with the same iteration budget and the same collision-check
accounting:

  rrt        uniform RRT*
  informed   RRT* + informed ellipse
  oracle     guided sampling from a Gaussian corridor around the A* path
  corridor   guided sampling from the geodesic informed set (non-learned)
  random     guided sampling from a random heatmap (control)

The prior is injected exactly as in the hand-made 2D study, so this run tests
whether the earlier conclusion ("a prior buys first-solution time, not final
cost") survives on public benchmark geometry.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import harness as H                        # noqa: E402

CASES = os.path.join(HERE, "results", "movingai_cases.json")
OUT = os.path.join(HERE, "results", "movingai_runs.json")
METHODS = ("rrt", "informed", "oracle", "corridor", "random")


def _case(idx):
    with open(CASES, encoding="utf-8") as f:
        data = json.load(f)
    c = data[idx]
    c["grid"] = np.asarray(c["grid"], dtype=bool)
    return c


def run_cell(args):
    idx, method, seed = args
    c = _case(idx)
    gm = H.FastGridMap(c["grid"])
    prior = None
    if method in ("oracle", "corridor", "random"):
        kind = {"oracle": "oracle", "corridor": "corridor", "random": "random"}[method]
        prior, _ = H.make_prior(kind, gm, c["start"], c["goal"],
                                sigma=3.0, tau_frac=0.05, seed=seed)
    random.seed(seed)
    np.random.seed(seed)
    if method == "rrt":
        pl = H.RRTStarBase(gm, c["start"], c["goal"], max_iter=c["iters"],
                           max_step=c["max_step"], rewire_radius=c["rewire"],
                           goal_sample_rate=0.05)
    elif method == "informed":
        pl = H.InformedRRTStar(gm, c["start"], c["goal"], max_iter=c["iters"],
                               max_step=c["max_step"], rewire_radius=c["rewire"],
                               goal_sample_rate=0.05)
    else:
        pl = H.GuidedRRTStar(gm, c["start"], c["goal"], heatmap=prior, p=0.3,
                             use_ellipse=True, max_iter=c["iters"],
                             max_step=c["max_step"], rewire_radius=c["rewire"],
                             goal_sample_rate=0.05)
    r = H.run_full(pl, c["iters"], check_every=100, cache_seed=seed + 10_000)
    r.pop("path", None)
    r.update({"case": c["name"], "method": method, "seed": seed})
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    with open(CASES, encoding="utf-8") as f:
        n_cases = len(json.load(f))
    cells = [(i, m, seed) for i in range(n_cases) for m in METHODS
             for seed in range(args.runs)]
    done = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(run_cell, c): c for c in cells}
        for i, f in enumerate(as_completed(futs), 1):
            done.append(f.result())
            if i % 20 == 0 or i == len(cells):
                print(f"  {i}/{len(cells)}", flush=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(done, f)
    print(f"written -> {OUT}")


if __name__ == "__main__":
    main()
