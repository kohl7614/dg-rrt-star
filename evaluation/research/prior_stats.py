"""Per-map reference quantities and a diagnostic for each prior.

Two things are computed here that the main analysis needs:

* ``c_min``  the A* (8-connected, no corner cutting) path length, i.e. the best
  cost any planner can reach on the grid.  Normalising reported costs by it
  makes the three maps comparable and says how far from optimal we are.
* ``p_on_path``  the probability that one *guided draw* lands within 2 cells of
  the optimal path.  This is the quantity that should predict how much a prior
  can help, and it is independent of the planner -- which lets us test whether
  planning gain really tracks prior quality.
"""

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness as H                      # noqa: E402
from configs import VARIANTS_A, MAPS     # noqa: E402
from experiments import _map_for         # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def p_on_path(hm, gm, start, goal, radius=2.0):
    path = H._astar_path(gm, start, goal)
    if not path:
        return float("nan")
    H_, W_ = hm.shape
    yy, xx = np.mgrid[0:H_, 0:W_]
    hit = np.zeros(hm.shape, dtype=bool)
    for (x0, y0) in path:
        hit |= ((xx - x0) ** 2 + (yy - y0) ** 2) <= radius * radius
    return float(hm[hit].sum())


def main():
    out = {"maps": {}, "priors": {}}
    for kind in MAPS:
        arr, s, g = _map_for(kind, 0)
        gm = H.FastGridMap(arr)
        path = H._astar_path(gm, s, g)
        c_min = (sum(float(np.hypot(b[0] - a[0], b[1] - a[1]))
                     for a, b in zip(path, path[1:])) if path else None)
        out["maps"][kind] = {
            "free_cells": int((~arr).sum()),
            "free_frac": float((~arr).mean()),
            "c_min": c_min,
            "astar_waypoints": len(path) if path else 0,
            "start": list(s), "goal": list(g),
        }

    # prior diagnostics, keyed by the same label used in study A
    for label, (variant, prior, p, ell) in VARIANTS_A.items():
        if prior is None:
            continue
        pkind, psigma, ptau = prior
        for kind in MAPS:
            arr, s, g = _map_for(kind, 0)
            gm = H.FastGridMap(arr)
            hm, _ = H.make_prior(pkind, gm, s, g, sigma=psigma,
                                 tau_frac=ptau, seed=0)
            flat = hm.ravel()
            top1 = float(np.sort(flat)[-max(1, len(flat) // 100):].sum())
            ent = float(-(flat[flat > 0] * np.log(flat[flat > 0])).sum())
            out["priors"][f"{label}|{kind}"] = {
                "kind": pkind, "sigma": psigma, "tau_frac": ptau,
                "p_on_path": p_on_path(hm, gm, s, g),
                "top1pct_mass": top1,
                "entropy": ent,
                "uniform_entropy": float(np.log(len(flat))),
                "nonzero_frac": float((flat > 0).mean()),
            }

    path = os.path.join(HERE, "results", "map_prior_stats.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out["maps"], indent=2))
    print(f"\nwritten -> {path}")


if __name__ == "__main__":
    main()
