"""Dose-response: how the prior's value scales with scene difficulty.

The paper's boundary condition -- "priors pay where the classical pipeline cannot
retry its way to a solution" -- was induced from six hand-picked scenes.  This
experiment turns it into a controlled sweep: the same start/goal pair, the same
robot, the same planners, and only the *difficulty* of the environment changes.

Two difficulty axes, both already parameterised in problem.py:

  cluttered   number of spheres       n in {4, 8, 12, 16, 20, 24}
  wall        width of the gap        in {0.80, 0.60, 0.40, 0.25, 0.15} m

Arms: the strongest cheap classical pipeline (RRT-Connect x5 + shortcutting) and
the prior-plus-refinement pipeline (cheap prior -> RRT* in a shrinking tube).

If the boundary condition is right, the classical success rate should fall
monotonically with difficulty while the prior arm stays high, and the *gap*
between them -- the prior's value -- should grow in exactly the region where the
classical pipeline starts failing.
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

import problem as P                                          # noqa: E402
import planners7d as PL                                      # noqa: E402
from problem import Arm7Problem                              # noqa: E402

ITERS = 4000
SEEDS = 12


def build_registry():
    """Sweep *upward* in difficulty from each family's own anchor scene.

    The anchor pair is valid (and solvable) in the anchor geometry; adding
    obstacles or narrowing the gap only removes free space, so the pair stays
    valid -- the difficulty is the only variable that changes.
    """
    cn = P._load_generated("cluttered_a") or P._load_generated("cluttered_b")
    wn = P._load_generated("wall_a") or P._load_generated("wall_b")
    levels = {}
    if cn is not None:
        q0, q1 = np.asarray(cn[0], float), np.asarray(cn[1], float)
        for n in (12, 16, 20, 24):
            name = f"clut_{n:02d}"
            P.SCENARIOS[name] = (lambda n=n: P._scenario_cluttered(0, n))
            P.START_GOAL[name] = (q0, q1)
            levels[name] = ("cluttered", n)
    if wn is not None:
        q0, q1 = np.asarray(wn[0], float), np.asarray(wn[1], float)
        for w in (0.45, 0.35, 0.25, 0.15):
            tag = f"{w:.2f}".replace(".", "")
            name = f"wall_{tag}"
            P.SCENARIOS[name] = (
                lambda w=w: P._scenario_wall(0, gap_lo=0.60, gap_hi=0.60 + w))
            P.START_GOAL[name] = (q0, q1)
            levels[name] = ("wall", w)
    return levels


def base_pair():
    """Start/goal of sparse_a, so difficulty is the only variable."""
    pair = P._load_generated("sparse_a")
    if pair is not None:
        return np.asarray(pair[0], float), np.asarray(pair[1], float)
    prob = Arm7Problem("sparse_a")
    try:
        return np.asarray(prob.start, float), np.asarray(prob.goal, float)
    finally:
        prob.close()


_PAIR = None


_LEVELS = None


def ensure_registered():
    """Workers are separate processes, so each must register the sweep itself."""
    global _LEVELS
    if _LEVELS is None:
        _LEVELS = build_registry()


def run_cell(args):
    scen, arm, seed = args
    if scen not in P.SCENARIOS:
        ensure_registered()
    prob = Arm7Problem(scen)
    try:
        random.seed(seed)
        np.random.seed(seed)
        t0 = time.perf_counter()

        if arm == "classical":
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
                return {"scenario": scen, "arm": arm, "seed": seed, "success": False,
                        "cost": None, "ms": (time.perf_counter() - t0) * 1000}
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
    ap.add_argument("--seeds", type=int, default=SEEDS)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    global _LEVELS
    _LEVELS = build_registry()
    levels = []
    for name in _LEVELS:
        prob = Arm7Problem(name)
        try:
            ok = prob.is_valid(prob.start) and prob.is_valid(prob.goal)
        finally:
            prob.close()
        if ok:
            levels.append(name)
        else:
            print(f"drop {name}: start/goal invalid at this difficulty")
    cells = [(s, arm, seed) for s in levels for arm in ("classical", "tube")
             for seed in range(args.seeds)]
    print(f"{len(cells)} runs over {len(levels)} levels", flush=True)

    rows, t0 = [], time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(run_cell, c): c for c in cells}
        for i, f in enumerate(as_completed(futs), 1):
            rows.append(f.result())
            if i % 20 == 0 or i == len(cells):
                print(f"  {i}/{len(cells)}  {time.time()-t0:.0f}s", flush=True)

    out = {"seeds": args.seeds, "levels": levels, "rows": rows}
    path = os.path.join(HERE, "results7d", "difficulty_sweep.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)

    print(f"\n{'level':18s} {'classical':>10s} {'tube':>8s} {'gap':>7s}")
    for lv in levels:
        c = [r for r in rows if r["scenario"] == lv and r["arm"] == "classical"]
        t = [r for r in rows if r["scenario"] == lv and r["arm"] == "tube"]
        cs = np.mean([r["success"] for r in c])
        ts = np.mean([r["success"] for r in t])
        print(f"{lv:18s} {cs:10.0%} {ts:8.0%} {(ts-cs)*100:+6.0f}pp")
    print(f"\nwritten -> {path}")


if __name__ == "__main__":
    main()
