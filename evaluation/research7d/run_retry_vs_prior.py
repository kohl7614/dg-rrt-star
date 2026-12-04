"""Retries versus a prior, on one difficulty axis.

The paper reports reliability as "success rises from 12% to 100%", but the 12%
belongs to RRT*, which spends its whole budget growing one tree and cannot retry.
A single RRT-Connect attempt already succeeds on 83% of these scenes, and five
retries reach 84%.  So the question is not "does a prior improve reliability" but
**"does a prior buy reliability that retries cannot, at a comparable price?"**

This experiment answers it on a single axis: the same robot, the same query
sampling rule, only the number of obstacles changes.

  arm        what it is
  classic1   one RRT-Connect + shortcutting          (the cheap default)
  classic5   five restarts, best path kept           (the strong baseline)
  tube       cheap prior -> RRT* in a shrinking tube (our pipeline)

The query is drawn per level from valid configurations with a fixed seed, so the
level -- not the query -- is what varies, and every arm faces the identical query.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import problem as P                                          # noqa: E402
import planners7d as PL                                      # noqa: E402
from problem import Arm7Problem                              # noqa: E402

LEVELS = (8, 12, 18, 24, 30, 36)
ITERS = 4000


def build_levels():
    """Register one scene per obstacle count and pick a valid pair for each."""
    out = {}
    for n in LEVELS:
        name = f"rp_{n:02d}"
        P.SCENARIOS[name] = (lambda n=n: P._scenario_cluttered(0, n))
        prob = Arm7Problem(name)
        try:
            rng = np.random.default_rng(777 + n)
            pair = None
            for _ in range(4000):
                a = rng.uniform(prob.lower, prob.upper)
                b = rng.uniform(prob.lower, prob.upper)
                if (prob.is_valid(a) and prob.is_valid(b)
                        and np.linalg.norm(a - b) > 1.5):
                    pair = (a, b)
                    break
            if pair is None:
                continue
            P.START_GOAL[name] = pair
            out[name] = n
        finally:
            prob.close()
    return out


_LEVELS = None


def ensure():
    global _LEVELS
    if _LEVELS is None:
        _LEVELS = build_levels()


def run_cell(args):
    scen, arm, seed = args
    ensure()
    prob = Arm7Problem(scen)
    try:
        random.seed(seed)
        np.random.seed(seed)
        t0 = time.perf_counter()
        if arm == "classic1":
            path, _, _ = PL.RRTConnect(prob, max_iter=1500, max_step=0.8).plan()
            raw = list(path) if path else []
        elif arm == "classic5":
            best, best_cost = None, float("inf")
            for k in range(5):
                random.seed(seed * 100 + k)
                np.random.seed(seed * 100 + k)
                path, _, _ = PL.RRTConnect(prob, max_iter=1500, max_step=0.8).plan()
                if not path:
                    continue
                c = prob.path_cost(path)
                if c < best_cost:
                    best, best_cost = path, c
            raw = list(best) if best else []
        elif arm == "tube":
            from run_prior_ablation import acquire
            prior, _, _ = acquire(prob, seed)
            if prior is None:
                return {"scenario": scen, "arm": arm, "seed": seed,
                        "success": False, "cost": None, "ms": None}
            pl = PL.RRTStar(prob, max_iter=ITERS, max_step=0.8, rewire_radius=1.5,
                            seed_path=prior, tube=1.2)
            path, _, _ = pl.plan()
            raw = list(path) if path else []
        else:
            raise ValueError(arm)

        short = PL.shortcut_path(prob, raw, tries=400) if raw else []
        return {"scenario": scen, "arm": arm, "seed": seed,
                "success": bool(short),
                "cost": prob.path_cost(short) if short else None,
                "ms": (time.perf_counter() - t0) * 1000}
    finally:
        prob.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    global _LEVELS
    _LEVELS = build_levels()
    levels = list(_LEVELS)
    print("levels:", {k: v for k, v in _LEVELS.items()}, flush=True)

    arms = ("classic1", "classic5", "tube")
    cells = [(s, a, seed) for s in levels for a in arms for seed in range(args.seeds)]
    print(f"{len(cells)} runs", flush=True)

    rows, t0 = [], time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(run_cell, c): c for c in cells}
        for i, f in enumerate(as_completed(futs), 1):
            rows.append(f.result())
            if i % 30 == 0 or i == len(cells):
                print(f"  {i}/{len(cells)}  {time.time()-t0:.0f}s", flush=True)

    path = os.path.join(HERE, "results7d", "retry_vs_prior.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({"seeds": args.seeds, "levels": _LEVELS, "rows": rows}, fh, indent=2)

    print(f"\n{'level':10s} {'n':>3s}" + "".join(f"{a:>10s}" for a in arms))
    for lv in levels:
        line = f"{lv:10s} {_LEVELS[lv]:3d}"
        for a in arms:
            sub = [r for r in rows if r["scenario"] == lv and r["arm"] == a]
            line += f"{np.mean([r['success'] for r in sub]):10.0%}"
        print(line)
    print(f"\nwritten -> {path}")


if __name__ == "__main__":
    main()
