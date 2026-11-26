"""Run the follow-up experiments.

Studies
-------
A. Which prior, and how good can a heatmap possibly be?
   RRT* / Informed RRT* / Guided-{oracle σ=3, oracle σ=1, corridor, random,
   flat} (+ one no-ellipse variant).  p = 0.3, 50 runs per cell.
   ``oracle σ=3`` reproduces the paper's label bandwidth; ``oracle σ=1`` is
   the same information made sharp, i.e. a true upper bound.
   ``corridor`` is the *non-learned* competitor (two Dijkstra passes).
   ``flat`` / ``random`` are controls that isolate the sampling-cache
   mechanism from the heatmap itself.

B. Guidance-probability sweep, p in {0.05 ... 1.0}, for two strong priors.

C. Generalisation to three procedurally generated maps nobody tuned on.

Results go to ``results/*.json`` incrementally.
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

import harness as H  # noqa: E402
from configs import (  # noqa: E402
    GOAL_BIAS, MAPS, MAX_ITER, MAX_STEP, P, P_SWEEP, REWIRE,
    VARIANTS_A, VARIANTS_C,
)

RESULTS = os.path.join(HERE, "results")
os.makedirs(RESULTS, exist_ok=True)


def _random_map(seed: int):
    """Procedurally generated 100x100 map with a guaranteed clear ring."""
    rng = np.random.default_rng(1000 + seed)
    size = 100
    m = np.zeros((size, size), dtype=bool)
    for _ in range(110):
        cx, cy = int(rng.integers(2, size - 14)), int(rng.integers(2, size - 8))
        w, h = int(rng.integers(6, 18)), int(rng.integers(2, 9))
        m[cy:cy + h, cx:cx + w] = True
    m[2:12, 2:12] = False
    m[size - 13:size - 2, size - 13:size - 2] = False
    m[6, 6:size - 7] = False
    m[6:size - 7, size - 8] = False
    m[size - 8, 6:size - 7] = False
    m[6:size - 7, 6] = False
    return m, (6.0, 6.0), (float(size - 8), float(size - 8))


def _map_for(kind: str, map_seed: int = 0):
    if kind == "random":
        return _random_map(map_seed)
    return H.build_map(kind)


def _trial(args):
    (label, variant, prior, p, use_ellipse, kind, map_seed,
     seed, max_iter) = args

    arr, s, g = _map_for(kind, map_seed)
    gm = H.FastGridMap(arr)
    heat = None
    if prior is not None:
        pkind, psigma, ptau = prior
        heat, _ = H.make_prior(pkind, gm, s, g, sigma=psigma,
                               tau_frac=ptau, seed=seed)

    random.seed(seed)
    np.random.seed(seed)
    planner = H.make_planner(variant, gm, s, g, heat, p, use_ellipse,
                             MAX_STEP, REWIRE, GOAL_BIAS, max_iter)
    res = H.run_full(planner, max_iter, check_every=50, cache_seed=seed + 10_000)
    res.pop("path", None)
    res.update({"label": label, "map": kind, "map_seed": map_seed, "seed": seed,
                "p": p, "ellipse": use_ellipse,
                "prior": None if prior is None else prior[0],
                "prior_sigma": None if prior is None else prior[1]})
    return res


def run_cells(cells, workers=8, out_name="run.json"):
    path = os.path.join(RESULTS, out_name)
    done = []
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            done = json.load(f)
    print(f"[{out_name}] {len(cells)} cells, {len(done)} already done", flush=True)

    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_trial, c): c for c in cells}
        for i, fut in enumerate(as_completed(futures), 1):
            done.append(fut.result())
            if i % 50 == 0 or i == len(cells):
                el = time.time() - t0
                print(f"  {i}/{len(cells)}  {el:6.1f}s  "
                      f"eta {el / i * (len(cells) - i):6.1f}s", flush=True)
                with open(path, "w", encoding="utf-8") as f:
                    json.dump(done, f)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(done, f)
    print(f"[{out_name}] done in {time.time() - t0:.1f}s -> {path}", flush=True)
    return done


def cells_a(runs: int):
    out = []
    for label, (variant, prior, p, ell) in VARIANTS_A.items():
        for kind in MAPS:
            for seed in range(runs):
                out.append((label, variant, prior, p, ell, kind, 0, seed, MAX_ITER))
    return out


def cells_b(runs: int):
    out = []
    for plabel, prior in (("oracle σ=1", P("oracle", 1.0)),
                          ("corridor", P("corridor", 1.0, 0.05))):
        for p in P_SWEEP:
            label = f"Guided-{plabel} p={p}"
            for kind in MAPS:
                for seed in range(runs):
                    out.append((label, "guided", prior, p, True, kind, 0,
                                seed, MAX_ITER))
    return out


def cells_c(runs: int):
    out = []
    for label, (variant, prior, p, ell) in VARIANTS_C.items():
        for map_seed in (0, 1, 2):
            for seed in range(runs):
                out.append((label, variant, prior, p, ell, "random",
                            map_seed, seed, MAX_ITER))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--study", default="all", choices=["a", "b", "c", "all"])
    ap.add_argument("--runs-a", type=int, default=50)
    ap.add_argument("--runs-b", type=int, default=20)
    ap.add_argument("--runs-c", type=int, default=20)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    if args.study in ("a", "all"):
        run_cells(cells_a(args.runs_a), args.workers, "study_a.json")
    if args.study in ("b", "all"):
        run_cells(cells_b(args.runs_b), args.workers, "study_b.json")
    if args.study in ("c", "all"):
        run_cells(cells_c(args.runs_c), args.workers, "study_c.json")


if __name__ == "__main__":
    main()
