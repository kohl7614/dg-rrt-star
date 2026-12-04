"""What actually makes a 7-DOF query hard: the query, not the obstacle count.

The previous regime map varied the obstacle count but also re-drew the start/goal
pair at every level, so it measured one query per point.  Re-run with a single
pair valid at the hardest level, success is 100% at every density up to 36
obstacles and every step size: density does not drive failure at all in this
workspace.

So the difficulty axis is the *query*.  This experiment fixes the density and
draws many random queries, which is what the paper's six scenes were a small
sample of.

For each query three arms run once:
  classic1   one RRT-Connect + shortcutting
  classic5   five restarts
  tube       cheap prior -> RRT* in a shrinking tube

Reported: the success of each arm over the query distribution, and -- on the
subset where the strong baseline fails -- whether a prior recovers it.  That
subset is the regime the paper's boundary condition is about.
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

DENSITIES = (18, 24)
QUERIES = 30
ITERS = 4000


def build_density(n):
    name = f"qd_{n:02d}"
    P.SCENARIOS[name] = (lambda n=n: P._scenario_cluttered(0, n))
    return name


def make_query(n, qi):
    """The qi-th valid pair drawn from the density-n free space."""
    name = build_density(n)
    prob = Arm7Problem(name)
    try:
        rng = np.random.default_rng(9000 + 100 * n + qi)
        for _ in range(6000):
            a = rng.uniform(prob.lower, prob.upper)
            b = rng.uniform(prob.lower, prob.upper)
            if (prob.is_valid(a) and prob.is_valid(b)
                    and np.linalg.norm(a - b) > 1.5):
                return name, a, b
        return None
    finally:
        prob.close()


_QUERIES = None
_QUERY_PAIRS = {}


def ensure(density):
    global _QUERIES
    if _QUERIES is None:
        _QUERIES = {}
        for n in DENSITIES:
            for qi in range(QUERIES):
                got = make_query(n, qi)
                if got is None:
                    continue
                name, a, b = got
                key = (n, qi)
                _QUERIES[key] = name
                _QUERY_PAIRS[key] = (a, b)
                P.START_GOAL[name] = (a, b)
    return _QUERIES


def run_cell(args):
    n, qi, arm = args
    ensure(n)
    name = f"qd_{n:02d}"
    P.START_GOAL[name] = _QUERY_PAIRS[(n, qi)]
    prob = Arm7Problem(name)
    try:
        seed = 1000 + qi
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
        else:
            from run_prior_ablation import acquire
            # the prior must NOT be built with the compared arm's seed: with the
            # same seed and an escalating budget the prior is literally the path
            # classic1 would find, which makes "tube == classic1" an identity
            prior, _, _ = acquire(prob, seed + 7919)
            if prior is None:
                return {"n": n, "query": qi, "arm": arm, "success": False,
                        "cost": None, "ms": None}
            pl = PL.RRTStar(prob, max_iter=ITERS, max_step=0.8, rewire_radius=1.5,
                            seed_path=prior, tube=1.2)
            path, _, _ = pl.plan()
            raw = list(path) if path else []
        short = PL.shortcut_path(prob, raw, tries=400) if raw else []
        return {"n": n, "query": qi, "arm": arm, "success": bool(short),
                "cost": prob.path_cost(short) if short else None,
                "ms": (time.perf_counter() - t0) * 1000}
    finally:
        prob.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    cells = [(n, qi, arm) for n in DENSITIES for qi in range(QUERIES)
             for arm in ("classic1", "classic5", "tube")]
    print(f"{len(cells)} runs", flush=True)

    rows, t0 = [], time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(run_cell, c): c for c in cells}
        for i, f in enumerate(as_completed(futs), 1):
            rows.append(f.result())
            if i % 30 == 0 or i == len(cells):
                print(f"  {i}/{len(cells)}  {time.time()-t0:.0f}s", flush=True)

    path = os.path.join(HERE, "results7d", "query_difficulty.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({"densities": DENSITIES, "queries": QUERIES, "rows": rows}, fh,
                  indent=2)

    print()
    for n in DENSITIES:
        sub = [r for r in rows if r["n"] == n]
        print(f"n = {n}")
        for arm in ("classic1", "classic5", "tube"):
            a = [r for r in sub if r["arm"] == arm]
            print(f"  {arm:9s} success {np.mean([r['success'] for r in a]):6.0%}")
        hard = {r["query"] for r in sub
                if r["arm"] == "classic5" and not r["success"]}
        print(f"  queries where five restarts fail: {len(hard)}/{QUERIES}")
        if hard:
            tube = [r["success"] for r in sub
                    if r["arm"] == "tube" and r["query"] in hard]
            c1 = [r["success"] for r in sub
                  if r["arm"] == "classic1" and r["query"] in hard]
            print(f"    on those: classic1 {np.mean(c1):.0%}  tube {np.mean(tube):.0%}")
    print(f"\nwritten -> {path}")


if __name__ == "__main__":
    main()
