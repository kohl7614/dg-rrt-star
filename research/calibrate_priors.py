"""Calibrate prior sharpness using a task-relevant diagnostic.

Metric: the probability that *one guided sample* lands within 2 cells of the
optimal (A*) path.  Uniform sampling is the floor; a useful prior should be
well above it without collapsing all mass onto one region.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness as H


def mass_near_path(hm, gm, start, goal, radius=2.0):
    path = H._astar_path(gm, start, goal)
    if not path:
        return float("nan")
    H_, W_ = hm.shape
    yy, xx = np.mgrid[0:H_, 0:W_]
    hit = np.zeros_like(hm, dtype=bool)
    for (x0, y0) in path:
        hit |= ((xx - x0) ** 2 + (yy - y0) ** 2) <= radius * radius
    return float(hm[hit].sum())


def main():
    for kind in ("narrow_passage", "maze", "extreme_narrow"):
        arr, s, g = H.build_map(kind)
        gm = H.FastGridMap(arr)
        free_frac = float((~arr).mean())
        print(f"\n== {kind}  (uniform baseline mass = {free_frac:.3f})")
        for p in ("flat", "random", "oracle", "corridor", "distance"):
            for extra in ({"sigma": 3.0, "lam": 20.0},
                          {"sigma": 1.0, "lam": 60.0},
                          {"sigma": 1.0, "lam": 120.0}):
                hm, _ = H.make_prior(p, gm, s, g,
                                     sigma=extra["sigma"], lam=extra["lam"])
                m = mass_near_path(hm, gm, s, g)
                print(f"   {p:9s} sigma={extra['sigma']:4.1f} lam={extra['lam']:5.0f}"
                      f"  P(on path ±2) = {m:.3f}")
            if p in ("oracle", "corridor"):
                break


if __name__ == "__main__":
    main()
