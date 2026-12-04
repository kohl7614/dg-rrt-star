"""Is the success step at ~18 obstacles geometric, or an artefact of max_step?

Success falls from 100% to 10% between 12 and 18 obstacles.  Two explanations:

  A. the free space really does break apart at that density -- a geometric
     phase transition, independent of the planner;
  B. the planner's step (max_step = 0.8 rad) is too short to cross the gaps
     that appear, so the step is a parameter artefact.

This script runs the two measurements that separate them.

  --mode planner   success against obstacle count for several max_step values.
                   If the curve only shifts right with a longer step, the
                   collapse point is set by the planner's resolution.

  --mode graph     an RGG connectivity probe that never runs the planner:
                   sample valid configurations, connect pairs within radius r,
                   and ask whether start and goal end up in the same component.
                   This measures the geometry at scale r directly.  If the
                   connectivity curves move with r in exactly the way the
                   planner curves move with max_step, the step is a property of
                   scale, not of the algorithm.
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

LEVELS = (12, 15, 18, 21, 24)
STEPS = (0.4, 0.8, 1.2, 1.8, 2.4)
RADII = (0.6, 0.8, 1.2, 1.8)
SAMPLES = 900


HARDEST = 36
PAIR_SEED = 12345


def shared_pair():
    """One start/goal pair, valid at the hardest level, reused at every level.

    ``_scenario_cluttered(0, n)`` draws from a fixed RNG, so the obstacle set for
    a small n is a prefix of the set for a larger n: free space shrinks
    monotonically with n.  A pair valid at n = 36 is therefore valid everywhere,
    which makes the obstacle count the only variable.  Without this, each level
    gets its own random query and the resulting curve is not a dose-response at
    all -- it is one query per point.
    """
    name = f"tr_{HARDEST:02d}"
    P.SCENARIOS[name] = (lambda n=HARDEST: P._scenario_cluttered(0, n))
    prob = Arm7Problem(name)
    try:
        rng = np.random.default_rng(PAIR_SEED)
        for _ in range(8000):
            a = rng.uniform(prob.lower, prob.upper)
            b = rng.uniform(prob.lower, prob.upper)
            if prob.is_valid(a) and prob.is_valid(b) and np.linalg.norm(a - b) > 1.5:
                return a, b
        raise RuntimeError("no valid pair found")
    finally:
        prob.close()


LEVELS = (8, 12, 15, 18, 21, 24, 30, 36)

_PAIR = None


def build_levels():
    global _PAIR
    if _PAIR is None:
        _PAIR = shared_pair()
    out = {}
    for n in LEVELS:
        name = f"tr_{n:02d}"
        P.SCENARIOS[name] = (lambda n=n: P._scenario_cluttered(0, n))
        P.START_GOAL[name] = _PAIR
        out[name] = n
    return out




_LEVELS = None


def ensure():
    global _LEVELS
    if _LEVELS is None:
        _LEVELS = build_levels()


# --------------------------------------------------------------- planner mode
def plan_cell(args):
    scen, step, seed = args
    ensure()
    prob = Arm7Problem(scen)
    try:
        random.seed(seed)
        np.random.seed(seed)
        t0 = time.perf_counter()
        path, _, _ = PL.RRTConnect(prob, max_iter=1500, max_step=step).plan()
        short = PL.shortcut_path(prob, list(path) if path else [], tries=200)
        return {"mode": "planner", "scenario": scen, "step": step, "seed": seed,
                "success": bool(short),
                "ms": (time.perf_counter() - t0) * 1000}
    finally:
        prob.close()


# ----------------------------------------------------------------- graph mode
class _UF:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, a):
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


def graph_cell(args):
    scen, radius = args
    ensure()
    prob = Arm7Problem(scen)
    try:
        rng = np.random.default_rng(4242)
        pts = []
        tries = 0
        while len(pts) < SAMPLES and tries < SAMPLES * 40:
            q = rng.uniform(prob.lower, prob.upper)
            tries += 1
            if prob.is_valid(q):
                pts.append(q)
        pts = np.array(pts)
        nodes = np.vstack([np.asarray(prob.start, float)[None, :],
                           np.asarray(prob.goal, float)[None, :], pts])
        n = len(nodes)
        uf = _UF(n)
        from scipy.spatial import cKDTree
        tree = cKDTree(nodes)
        pairs = tree.query_pairs(r=radius, output_type="ndarray")
        # the two query nodes may be isolated; the probe is about the free volume
        edges = 0
        for a, b in pairs[:6000]:
            if uf.find(int(a)) == uf.find(int(b)):
                continue
            if prob.is_valid_edge(nodes[a], nodes[b]):
                uf.union(int(a), int(b))
                edges += 1
        connected = uf.find(0) == uf.find(1)
        comp = {}
        for i in range(n):
            comp[uf.find(i)] = comp.get(uf.find(i), 0) + 1
        return {"mode": "graph", "scenario": scen, "radius": radius,
                "connected": bool(connected), "edges": edges,
                "samples": int(len(pts)),
                "largest": int(max(comp.values())) if comp else 0,
                "component_of_start": int(comp.get(uf.find(0), 0))}
    finally:
        prob.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("planner", "graph"), required=True)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    global _LEVELS
    _LEVELS = build_levels()
    levels = list(_LEVELS)
    print("levels:", _LEVELS, flush=True)

    if args.mode == "planner":
        cells = [(s, st, seed) for s in levels for st in STEPS
                 for seed in range(args.seeds)]
        fn = plan_cell
    else:
        cells = [(s, r) for s in levels for r in RADII]
        fn = graph_cell
    print(f"{len(cells)} cells", flush=True)

    rows, t0 = [], time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(fn, c): c for c in cells}
        for i, f in enumerate(as_completed(futs), 1):
            rows.append(f.result())
            if i % 20 == 0 or i == len(cells):
                print(f"  {i}/{len(cells)}  {time.time()-t0:.0f}s", flush=True)

    name = args.out or f"transition_{args.mode}.json"
    path = os.path.join(HERE, "results7d", name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({"levels": _LEVELS, "rows": rows}, fh, indent=2)

    if args.mode == "planner":
        print(f"\n{'n':>3s}" + "".join(f"{st:>9.1f}" for st in STEPS))
        for lv in levels:
            line = f"{_LEVELS[lv]:3d}"
            for st in STEPS:
                sub = [r for r in rows if r["scenario"] == lv and r["step"] == st]
                line += f"{np.mean([r['success'] for r in sub]):9.0%}"
            print(line)
    else:
        print(f"\n{'n':>3s}" + "".join(f"{r:>12.1f}" for r in RADII))
        for lv in levels:
            line = f"{_LEVELS[lv]:3d}"
            for rr in RADII:
                sub = [r for r in rows if r["scenario"] == lv and r["radius"] == rr]
                if sub:
                    line += f"{('OK' if sub[0]['connected'] else 'split'):>12s}"
            print(line)
    print(f"\nwritten -> {path}")


if __name__ == "__main__":
    main()
