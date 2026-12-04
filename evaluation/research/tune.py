"""Quick map calibration: find parameters where baselines succeed ~100%
and first-solution takes a few hundred iterations."""

import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness as H


def narrow(w, gaps, size=100):
    m = np.zeros((size, size), dtype=bool)
    for row_f, gap_f in zip((0.30, 0.60, 0.85), gaps):
        row, gap = int(row_f * size), int(gap_f * size)
        m[row, :gap] = True
        m[row, gap + w:] = True
    return m, (8.0, 8.0), (90.0, 90.0)


def maze(n_walls, cover, w, size=100):
    m = np.zeros((size, size), dtype=bool)
    rows = np.linspace(0.15, 0.85, n_walls + 2)[1:-1]
    for i, row_f in enumerate(rows):
        row = int(row_f * size)
        span = int(cover * size)
        if i % 2 == 0:
            m[row, :span] = True
            gap_at = max(3, span - w)          # opening at the right end
            m[row, gap_at:gap_at + w] = False
        else:
            m[row, size - span:] = True
            gap_at = min(size - w - 3, size - span)
            m[row, gap_at:gap_at + w] = False
    return m, (10.0, 10.0), (90.0, 90.0)


def extreme(n_cols, size=100):
    m = np.ones((size, size), dtype=bool)
    cols = [int(f * size) for f in np.linspace(0.15, 0.90, n_cols)]
    for i, c in enumerate(cols):
        rows = range(2, size - 2) if i % 2 == 0 else range(size - 3, 1, -1)
        for r in rows:
            m[r, c] = False
    for c in range(cols[0], cols[-1] + 1):
        if c not in cols:
            m[2, c] = False
            m[size - 3, c] = False
    return m, (float(cols[0]), 2.0), (float(cols[-1]), float(size - 3))


CANDIDATES = []
for w in (6, 8):
    for gaps in ((0.33, 0.62, 0.30), (0.30, 0.55, 0.80)):
        CANDIDATES.append((f"narrow w={w} gaps={gaps}",
                           narrow(w, gaps)))
for n_walls in (4, 5):
    for cover in (0.55, 0.70):
        CANDIDATES.append((f"maze n={n_walls} cover={cover}",
                           maze(n_walls, cover, 10)))
for n_cols in (4, 6):
    CANDIDATES.append((f"extreme cols={n_cols}", extreme(n_cols)))


def evaluate(arr, s, g, runs=6, max_iter=2000):
    gm = H.FastGridMap(arr)
    costs, iters, ok = [], [], 0
    for seed in range(runs):
        random.seed(seed)
        np.random.seed(seed)
        pl = H.make_planner("rrt", gm, s, g, None, 0.0, False,
                            10.0, 25.0, 0.05, max_iter)
        r = H.run_full(pl, max_iter, check_every=max_iter)
        if r["success"]:
            ok += 1
            costs.append(r["cost"])
            iters.append(r["first_iter"])
    return {
        "succ": ok / runs,
        "cost": float(np.mean(costs)) if costs else float("nan"),
        "iter": float(np.mean(iters)) if iters else float("nan"),
        "free": int((~arr).sum()),
    }


def main():
    for name, (arr, s, g) in CANDIDATES:
        st = evaluate(arr, s, g)
        print(f"{name:38s} succ={st['succ']:4.0%} cost={st['cost']:7.1f} "
              f"iter={st['iter']:7.0f} free={st['free']:5d}")


if __name__ == "__main__":
    main()
