"""Is the cheap prior the bottleneck, or the iteration budget?

tube(cheap prior) at 4000 iterations ends at ~6.1 rad.  If raising the budget to
20k barely changes that, the refinement has plateaued and only a *better prior*
can help -- which would justify building one.  If 20k keeps dropping, the honest
answer is "just run longer", and a learned prior is not the lever.

Three budgets, same prior source (own RRT-Connect), same seeds.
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

import problem as P                                        # noqa: E402
from problem import Arm7Problem                            # noqa: E402
from planners7d import RRTStar, shortcut_path              # noqa: E402
from run_baselines import MAX_STEP, REWIRE, SHORTCUT_TRIES, TUBE_RADIUS  # noqa: E402
from run_prior_ablation import acquire                     # noqa: E402

BUDGETS = (4000, 12000)


def run_one(args):
    scen, budget, seed = args
    prob = Arm7Problem(scen)
    try:
        random.seed(seed)
        np.random.seed(seed)
        prior, _, _ = acquire(prob, seed)
        if prior is None:
            return {"scenario": scen, "family": P.FAMILY[scen], "budget": budget,
                    "seed": seed, "success": False, "cost_short": None,
                    "prior_cost": None, "plan_ms": None}
        pl = RRTStar(prob, max_iter=budget, max_step=MAX_STEP,
                     rewire_radius=REWIRE, seed_path=prior, tube=TUBE_RADIUS)
        t0 = time.perf_counter()
        path, _, _ = pl.plan()
        plan_ms = (time.perf_counter() - t0) * 1000.0
        raw = list(path) if path else []
        short = shortcut_path(prob, raw, tries=SHORTCUT_TRIES) if raw else []
        return {"scenario": scen, "family": P.FAMILY[scen], "budget": budget,
                "seed": seed, "success": bool(raw),
                "cost_short": prob.path_cost(short) if short else None,
                "prior_cost": prob.path_cost(prior), "plan_ms": plan_ms}
    finally:
        prob.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=30)
    ap.add_argument("--workers", type=int, default=7)
    args = ap.parse_args()

    cells = [(s, b, seed) for s in P.SCENARIOS for b in BUDGETS
             for seed in range(args.runs)]
    out = os.path.join(HERE, "results7d", "budget_scaling.json")
    done, t0 = [], time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(run_one, c): c for c in cells}
        for i, f in enumerate(as_completed(futs), 1):
            done.append(f.result())
            if i % 50 == 0 or i == len(cells):
                print(f"  {i}/{len(cells)}  {time.time()-t0:.0f}s", flush=True)
                with open(out, "w", encoding="utf-8") as fh:
                    json.dump(done, fh)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(done, fh)
    print(f"done in {time.time()-t0:.0f}s -> {out}")


if __name__ == "__main__":
    main()
