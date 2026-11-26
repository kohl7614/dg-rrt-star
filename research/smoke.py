"""Smoke test: run the repo's own RRT* on a 100x100 map and time it."""

import os
import random
import sys
import time

import numpy as np

REPO = os.environ.get("DGRRT_REPO", r"D:\Harness\阅读科研项目\repo")
sys.path.insert(0, REPO)

from utils.grid_map import GridMap                      # noqa: E402
from planners.rrt_star_base import RRTStarBase          # noqa: E402


def build_100(cls="narrow_passage"):
    """100x100 version of the paper's three map families."""
    if cls == "narrow_passage":
        m = np.zeros((100, 100), dtype=bool)
        for row, gap, width in ((30, 35, 4), (60, 65, 4), (85, 30, 4)):
            m[row, :gap] = True
            m[row, gap + width:] = True
        start, goal = (8.0, 8.0), (90.0, 90.0)
    elif cls == "maze":
        m = np.zeros((100, 100), dtype=bool)
        for row, gap, width in ((20, 70, 5), (40, 20, 5), (60, 70, 5), (80, 25, 5)):
            m[row, :gap] = True
            m[row, gap + width:] = True
        start, goal = (10.0, 10.0), (90.0, 90.0)
    else:  # extreme_narrow: single-cell serpentine
        m = np.ones((100, 100), dtype=bool)
        cols = [15, 30, 45, 60, 75, 90]
        for i, c in enumerate(cols):
            rng = range(2, 98) if i % 2 == 0 else range(97, 1, -1)
            for r in rng:
                m[r, c] = False
        for c in range(cols[0], cols[-1] + 1):
            if c not in cols:
                m[2, c] = False
                m[97, c] = False
        start, goal = (float(cols[0]), 2.0), (float(cols[-1]), 97.0)
    return m, start, goal


def main():
    for cls in ("narrow_passage", "maze", "extreme_narrow"):
        arr, s, g = build_100(cls)
        gm = GridMap(arr)
        random.seed(0)
        np.random.seed(0)
        t0 = time.perf_counter()
        path, nodes, ok = RRTStarBase(
            gm, s, g, max_iter=2000, max_step=10.0,
            rewire_radius=25.0, goal_sample_rate=0.05,
        ).plan()
        dt = time.perf_counter() - t0
        cost = float("nan")
        if ok:
            cost = sum(float(np.hypot(b[0] - a[0], b[1] - a[1]))
                       for a, b in zip(path, path[1:]))
        print(f"{cls:16s} ok={ok}  nodes={len(nodes):5d}  cost={cost:7.2f}  "
              f"time={dt*1000:7.1f} ms  (first solution, base returns early)")
        print(f"   free cells = {(~arr).sum()}   start={s} goal={g}")


if __name__ == "__main__":
    main()
