"""The 2x2 that decides whether the negative claim is about priors or about seeds.

Section 4.2's control compares two *seeds* under the same refinement, so it does
not separate "prior" from "refinement" -- an external reader pointed this out.
This runs the comparison that does:

    three seed sources   x   {no refinement, tube refinement}
    classical   best of five RRT-Connect restarts
    cheap       the paper's acquire(): escalating RRT-Connect
    offline     20 independent acquire() runs, best kept

Every arm starts its clock *before* the seed exists and gets BUDGET_S of wall
clock in total, so a seed that is expensive to build leaves less time to refine.
That is the honest accounting the earlier tables did not do.

Refinement is the paper's 4k tube block; if it finishes early and time remains,
another block is run from the improved path.  The first block's reading is the
paper's original setting, so the reproduction check still applies.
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

from problem import Arm7Problem                              # noqa: E402
import planners7d as PL                                      # noqa: E402
from run_prior_ablation import acquire                        # noqa: E402

SCENES = ("sparse_a", "sparse_b", "cluttered_a", "cluttered_b", "wall_a", "wall_b")
ITERS = 4000
MAX_STEP = 0.8
REWIRE = 1.5
TUBE = 1.2
BUDGET_S = 5.0
K_OFFLINE = 20
OFFLINE_BUDGETS = (200, 600, 1500, 3000, 10000, 30000)


# ------------------------------------------------------------------ builders
def build_classical(prob, seed):
    """Best of five RRT-Connect restarts, as in the strong baseline."""
    t0 = time.perf_counter()
    best, best_cost = None, float("inf")
    for k in range(5):
        random.seed(seed * 100 + k)
        np.random.seed(seed * 100 + k)
        path, _, _ = PL.RRTConnect(prob, max_iter=1500, max_step=MAX_STEP).plan()
        if not path:
            continue
        c = prob.path_cost(path)
        if c < best_cost:
            best, best_cost = path, c
    return (list(best) if best else None), (time.perf_counter() - t0) * 1000.0


def build_cheap(prob, seed):
    t0 = time.perf_counter()
    path, _, _ = acquire(prob, seed)
    return path, (time.perf_counter() - t0) * 1000.0


def build_offline(prob, seed):
    """Twenty independent acquire() runs; the best path is kept."""
    t0 = time.perf_counter()
    best, best_cost = None, float("inf")
    for k in range(K_OFFLINE):
        path, _, _ = acquire(prob, seed * 1000 + k)
        if not path:
            continue
        c = prob.path_cost(path)
        if c < best_cost:
            best, best_cost = path, c
    if best is None:                     # one last, much larger attempt
        for budget in OFFLINE_BUDGETS:
            random.seed(seed)
            np.random.seed(seed)
            path, _, _ = PL.RRTConnect(prob, max_iter=budget, max_step=MAX_STEP).plan()
            if path:
                best = list(path)
                break
    return (list(best) if best else None), (time.perf_counter() - t0) * 1000.0


BUILDERS = {"classical": build_classical, "cheap": build_cheap,
            "offline": build_offline}


# --------------------------------------------------------------------- arms
def refine_until(prob, seed, path, t_arm):
    """Run the 4k tube block until the arm's deadline; return the last path."""
    stop_at = t_arm + BUDGET_S
    blocks, block1 = 0, (None, None)
    while path and time.perf_counter() < stop_at:
        random.seed(seed + blocks)
        np.random.seed(seed + blocks)
        pl = PL.RRTStar(prob, max_iter=ITERS, max_step=MAX_STEP,
                        rewire_radius=REWIRE, seed_path=list(path), tube=TUBE)
        new, _, _ = pl.plan(deadline=stop_at)
        if not new:
            break
        path = list(new)
        blocks += 1
        if blocks == 1:
            short1 = PL.shortcut_path(prob, list(path), tries=150)
            block1 = (prob.path_cost(short1) if short1 else None,
                      (time.perf_counter() - t_arm) * 1000.0)
    return path, {"blocks": blocks, "block1_cost": block1[0],
                  "block1_ms": block1[1]}


def run_arm(scen, seed, source, refined):
    # a fresh problem per arm: the collision cache must not carry over
    prob = Arm7Problem(scen)
    try:
        t0, c0 = time.perf_counter(), time.process_time()
        path, build_ms = BUILDERS[source](prob, seed)
        cost_seed = prob.path_cost(path) if path else None
        extra = {}
        if path and refined:
            path, extra = refine_until(prob, seed, path, t0)
        short = (PL.shortcut_path(prob, list(path), tries=150 if refined else 400)
                 if path else [])
        return {"scenario": scen, "seed": seed, "source": source,
                "refined": refined, "success": bool(short),
                "cost_seed": cost_seed, "build_ms": build_ms,
                "within_budget": build_ms <= BUDGET_S * 1000.0,
                "cost_short": prob.path_cost(short) if short else None,
                "ms": (time.perf_counter() - t0) * 1000.0,
                "cpu_ms": (time.process_time() - c0) * 1000.0, **extra}
    finally:
        prob.close()


def run_grid_cell(args):
    scen, seed = args
    return [run_arm(scen, seed, src, ref)
            for src in ("classical", "cheap", "offline")
            for ref in (False, True)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("table21", "grid"), default="table21")
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default="grid2x2.json")
    args = ap.parse_args()

    if args.mode == "table21":
        cells = [(s, seed) for s in SCENES for seed in range(args.seeds)]
        rows = []
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futs = {pool.submit(run_arm, s, seed, "classical", True): (s, seed)
                    for s, seed in cells}
            for i, f in enumerate(as_completed(futs), 1):
                rows.append(f.result())
                if i % 20 == 0 or i == len(cells):
                    print(f"  {i}/{len(cells)}", flush=True)
        path = os.path.join(HERE, "results7d", "refine_classical2.json")
        json.dump({"rows": rows}, open(path, "w", encoding="utf-8"), indent=2)
        print("written ->", path)
        return

    cells = [(s, seed) for s in SCENES for seed in range(args.seeds)]
    print(f"{len(cells)} cells x 6 arms = {len(cells)*6} runs", flush=True)
    rows, t0 = [], time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(run_grid_cell, c): c for c in cells}
        for i, f in enumerate(as_completed(futs), 1):
            rows.extend(f.result())
            if i % 10 == 0 or i == len(cells):
                print(f"  {i}/{len(cells)} cells  {time.time()-t0:.0f}s", flush=True)

    path = os.path.join(HERE, "results7d", args.out)
    json.dump({"budget_s": BUDGET_S, "iters": ITERS, "tube": TUBE,
               "k_offline": K_OFFLINE, "rows": rows},
              open(path, "w", encoding="utf-8"), indent=2)
    print(f"\nwritten -> {path}")

    print(f"{'source':10s}{'refined':>9s}{'success':>9s}{'pooled cost':>13s}"
          f"{'median build ms':>17s}{'median arm ms':>15s}")
    for src in ("classical", "cheap", "offline"):
        for ref in (False, True):
            sub = [r for r in rows if r["source"] == src and r["refined"] == ref]
            ok = [r for r in sub if r["cost_short"]]
            print(f"{src:10s}{str(ref):>9s}"
                  f"{np.mean([r['success'] for r in sub]):>9.0%}"
                  f"{(np.mean([r['cost_short'] for r in ok]) if ok else float('nan')):>13.2f}"
                  f"{np.median([r['build_ms'] for r in sub]):>17.0f}"
                  f"{np.median([r['ms'] for r in sub]):>15.0f}")


if __name__ == "__main__":
    main()
