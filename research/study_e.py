"""Study E - generalisation to unseen maps that *do* contain bottlenecks.

Study C used randomly cluttered maps with a guaranteed clear corridor; those
are easy for any planner (all methods ~100% success, 400-900 iterations), so
they cannot show whether a prior helps.  This study generates unseen maps that
keep the structure the paper cares about: two full-width walls, each pierced by
a *single-cell* gap at a random position.  A prior that has learned "where does
the path go" should matter here; a prior that only memorised the three
benchmark maps should not.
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

import harness as H                                  # noqa: E402
from configs import GOAL_BIAS, MAX_ITER, MAX_STEP, REWIRE  # noqa: E402

VARIANTS = {
    "Informed RRT*": ("informed", None, 0.0, True),
    "Guided-oracle σ=1": ("guided", ("oracle", 1.0, 0.05), 0.3, True),
    "Guided-oracle σ=3": ("guided", ("oracle", 3.0, 0.05), 0.3, True),
    "Guided-corridor": ("guided", ("corridor", 1.0, 0.05), 0.3, True),
    "Guided-random": ("guided", ("random", 0.0, 0.05), 0.3, True),
}


def bottleneck_map(seed: int, size: int = 100):
    """Clutter + two full-width walls, each with one single-cell gap."""
    rng = np.random.default_rng(5000 + seed)
    m = np.zeros((size, size), dtype=bool)
    for _ in range(70):
        cx, cy = int(rng.integers(2, size - 12)), int(rng.integers(2, size - 7))
        w, h = int(rng.integers(5, 14)), int(rng.integers(2, 7))
        m[cy:cy + h, cx:cx + w] = True

    for row_frac in (0.35, 0.68):
        row = int(row_frac * size)
        gap = int(rng.integers(8, size - 8))
        m[row, :] = True
        m[row, gap] = False                 # single-cell passage
        # clear the approach so the one-cell door is actually reachable
        m[row - 1:row + 2, max(0, gap - 1):gap + 2] = False
    # keep the start/goal neighbourhoods free
    m[2:12, 2:12] = False
    m[size - 13:size - 2, size - 13:size - 2] = False

    # a map where start and goal are not connected would be a silent failure
    if not _connected(m, (6, 6), (size - 8, size - 8)):
        m[6:size - 7, 6] = False
        m[size - 8, 6:size - 7] = False
        m[6:size - 7, size - 8] = False
    return m, (6.0, 6.0), (float(size - 8), float(size - 8))


def _connected(m, a, b):
    from collections import deque
    H_, W_ = m.shape
    seen = {a}
    q = deque([a])
    while q:
        x, y = q.popleft()
        if (x, y) == b:
            return True
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nx, ny = x + dx, y + dy
            if 0 <= nx < W_ and 0 <= ny < H_ and not m[ny, nx] and (nx, ny) not in seen:
                seen.add((nx, ny))
                q.append((nx, ny))
    return False


def _worker(args):
    label, variant, prior, p, ell, map_seed, seed = args
    arr, s, g = bottleneck_map(map_seed)
    gm = H.FastGridMap(arr)
    heat = None
    if prior is not None:
        heat, _ = H.make_prior(prior[0], gm, s, g, sigma=prior[1],
                               tau_frac=prior[2], seed=seed)
    random.seed(seed)
    np.random.seed(seed)
    planner = H.make_planner(variant, gm, s, g, heat, p, ell,
                             MAX_STEP, REWIRE, GOAL_BIAS, MAX_ITER)
    res = H.run_full(planner, MAX_ITER, check_every=50, cache_seed=seed + 10_000)
    res.pop("path", None)
    res.update({"label": label, "map": f"bottleneck{map_seed}",
                "map_seed": map_seed, "seed": seed, "p": p, "ellipse": ell,
                "prior": None if prior is None else prior[0]})
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--maps", type=int, default=3)
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()

    cells = []
    for label, (variant, prior, p, ell) in VARIANTS.items():
        for ms in range(args.maps):
            for seed in range(args.runs):
                cells.append((label, variant, prior, p, ell, ms, seed))

    path = os.path.join(HERE, "results", "study_e.json")
    t0, done = time.time(), []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(_worker, c): c for c in cells}
        for i, f in enumerate(as_completed(futs), 1):
            done.append(f.result())
            if i % 50 == 0 or i == len(cells):
                print(f"  {i}/{len(cells)}  {time.time()-t0:.1f}s", flush=True)
                with open(path, "w", encoding="utf-8") as fh:
                    json.dump(done, fh)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(done, fh)
    print(f"study_e done in {time.time()-t0:.1f}s -> {path}")


if __name__ == "__main__":
    main()
