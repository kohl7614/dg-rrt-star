"""The baseline that decides the thesis: refine the strong classical path itself.

§4.3 says prior+tube reaches 6.13 rad while multi-restart RRT-Connect reaches
6.28. But §4.4 shows refinement improves *any* feasible prior by 4.8-25.2%, so
the honest control is: take the strong baseline's own path and give it the same
4k-iteration tube refinement. If that lands at 6.13 too, then what 6.13 measures
is refinement, not the prior.

This runs only the new arm; the classical and prior arms are already in
results7d/classical_baseline.json and are joined on (scenario, seed).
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

SCENES = ("sparse_a", "sparse_b", "cluttered_a", "cluttered_b", "wall_a", "wall_b")
ITERS = 4000
MAX_STEP = 0.8
REWIRE = 1.5
TUBE = 1.2


def run_cell(args):
    scen, seed = args
    prob = Arm7Problem(scen)
    try:
        # ---- the strong classical pipeline, exactly as in §4.3 -----------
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
        if best is None:
            return {"scenario": scen, "seed": seed, "success": False,
                    "cost_classical": None, "cost_refined": None, "ms": None}
        classical_short = PL.shortcut_path(prob, list(best), tries=400)
        cost_classical = prob.path_cost(classical_short) if classical_short else None

        # ---- give that very path the same tube refinement ----------------
        t0 = time.perf_counter()
        random.seed(seed)
        np.random.seed(seed)
        pl = PL.RRTStar(prob, max_iter=ITERS, max_step=MAX_STEP,
                        rewire_radius=REWIRE, seed_path=list(best), tube=TUBE)
        path, _, _ = pl.plan()
        ms = (time.perf_counter() - t0) * 1000
        short = PL.shortcut_path(prob, list(path), tries=150) if path else []
        return {"scenario": scen, "seed": seed, "success": bool(short),
                "cost_classical": cost_classical,
                "cost_refined": prob.path_cost(short) if short else None,
                "ms": ms}
    finally:
        prob.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    cells = [(s, seed) for s in SCENES for seed in range(args.seeds)]
    print(f"{len(cells)} cells", flush=True)
    rows = []
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(run_cell, c): c for c in cells}
        for i, f in enumerate(as_completed(futs), 1):
            rows.append(f.result())
            if i % 20 == 0 or i == len(cells):
                print(f"  {i}/{len(cells)}  {time.time()-t0:.0f}s", flush=True)

    path = os.path.join(HERE, "results7d", "refine_classical.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({"iters": ITERS, "tube": TUBE, "rows": rows}, fh, indent=2)

    ok = [r for r in rows if r["success"]]
    print(f"\nsuccess {len(ok)/len(rows):.0%}  "
          f"classical {np.mean([r['cost_classical'] for r in ok if r['cost_classical']]):.2f}  "
          f"refined {np.mean([r['cost_refined'] for r in ok]):.2f}")
    print(f"written -> {path}")


if __name__ == "__main__":
    main()
