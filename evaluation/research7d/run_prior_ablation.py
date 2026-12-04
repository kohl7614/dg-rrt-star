"""Does the prior's *content* matter, or only its *feasibility*?

Four variants, same planner (warm start + tube), differing only in which prior
path is used as the seed:

  own     the RRT-Connect prior obtained with this seed        (related)
  other   a prior obtained with a *different* seed             (feasible, unrelated route)
  weak    a prior from a deliberately starved RRT-Connect (20 iterations)
          -> feasible but jagged and much longer                (related, poor quality)

If ``other`` and ``weak`` perform like ``own``, then the seed only needs to be
*a* feasible path: the prior is a free initial solution, and its quality and
identity do not matter.  That would collapse the "learned prior" question into
"can you produce a feasible path cheaply?" -- which RRT-Connect already does.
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

import problem as P                                       # noqa: E402
from problem import Arm7Problem                           # noqa: E402
from planners7d import RRTStar, InformedRRTStar, RRTConnect, shortcut_path  # noqa: E402
from run_baselines import ITERS, MAX_STEP, REWIRE, SHORTCUT_TRIES, TUBE_RADIUS  # noqa: E402

SCENARIOS = tuple(P.SCENARIOS)
VARIANTS = ("informed", "tube_own", "tube_other", "tube_weak", "tube_straight")


def acquire(prob, seed, budget_list=(200, 600, 1500, 3000)):
    for budget in budget_list:
        random.seed(seed)
        np.random.seed(seed)
        pl = RRTConnect(prob, max_iter=budget, max_step=MAX_STEP)
        t0 = time.perf_counter()
        path, _, _ = pl.plan()
        dt = (time.perf_counter() - t0) * 1000.0
        if path:
            return path, budget, dt
    return None, budget_list[-1], 0.0


def straight_line(prob, n: int = 40):
    """Trivially interpolated start->goal path, accepted only if feasible."""
    q0, q1 = prob.start, prob.goal
    pts = [q0 + (q1 - q0) * (k / (n - 1)) for k in range(n)]
    for a, b in zip(pts, pts[1:]):
        if not prob.is_valid_edge(a, b):
            return None
    return pts


def run_one(args):
    scen, variant, seed, runs = args
    prob = Arm7Problem(scen)
    try:
        random.seed(seed)
        np.random.seed(seed)
        prob.state_checks = prob.cache_hits = 0
        prob.self_contacts = prob.env_contacts = 0
        t0 = time.perf_counter()

        prior = None
        prior_iters = None
        prior_ms = None
        if variant.startswith("tube"):
            if variant == "tube_own":
                prior, prior_iters, prior_ms = acquire(prob, seed)
            elif variant == "tube_other":
                prior, prior_iters, prior_ms = acquire(prob, (seed + 1) % runs)
            elif variant == "tube_weak":
                random.seed(seed + 777)
                np.random.seed(seed + 777)
                t0w = time.perf_counter()
                pl = RRTConnect(prob, max_iter=20, max_step=MAX_STEP)
                prior, _, _ = pl.plan()
                prior_iters, prior_ms = 20, (time.perf_counter() - t0w) * 1000.0
                if prior is None:                 # starved planner failed
                    prior, prior_iters, prior_ms = acquire(prob, seed)
            elif variant == "tube_straight":
                prior = straight_line(prob)
                prior_iters, prior_ms = 0, 0.0
                if prior is None:
                    prior, prior_iters, prior_ms = acquire(prob, seed)

        if variant == "informed":
            pl = InformedRRTStar(prob, max_iter=ITERS, max_step=MAX_STEP,
                                 rewire_radius=REWIRE)
        else:
            if prior is None:
                return {"scenario": scen, "family": P.FAMILY[scen],
                        "variant": variant, "seed": seed, "success": False,
                        "cost_raw": None, "cost_short": None,
                        "prior_cost": None, "prior_ratio": None,
                        "plan_ms": None, "prior_ms": prior_ms}
            pl = RRTStar(prob, max_iter=ITERS, max_step=MAX_STEP,
                         rewire_radius=REWIRE, seed_path=prior,
                         tube=TUBE_RADIUS)

        path, _, st = pl.plan()
        plan_ms = (time.perf_counter() - t0) * 1000.0
        raw = list(path) if path else []
        cost_raw = prob.path_cost(raw) if raw else None
        short = shortcut_path(prob, raw, tries=SHORTCUT_TRIES) if raw else []
        cost_short = prob.path_cost(short) if short else None
        prior_cost = prob.path_cost(prior) if prior else None

        return {
            "scenario": scen, "family": P.FAMILY[scen], "variant": variant,
            "seed": seed, "success": bool(raw),
            "cost_raw": cost_raw, "cost_short": cost_short,
            "prior_cost": prior_cost,
            "prior_ratio": (prior_cost / cost_short) if (prior_cost and cost_short) else None,
            "plan_ms": plan_ms, "prior_ms": prior_ms,
            "prior_iters": prior_iters,
            "first_iter": st.first_iter,
            "self_contacts": prob.self_contacts,
        }
    finally:
        prob.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=30)
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--out", default="results7d/prior_ablation.json")
    args = ap.parse_args()

    cells = [(s, v, seed, args.runs) for s in SCENARIOS for v in VARIANTS
             for seed in range(args.runs)]
    out_path = os.path.join(HERE, args.out)
    t0, done = time.time(), []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(run_one, c): c for c in cells}
        for i, f in enumerate(as_completed(futs), 1):
            done.append(f.result())
            if i % 50 == 0 or i == len(cells):
                print(f"  {i}/{len(cells)}  {time.time()-t0:.0f}s", flush=True)
                with open(out_path, "w", encoding="utf-8") as fh:
                    json.dump(done, fh)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(done, fh)
    print(f"done in {time.time()-t0:.0f}s -> {out_path}")


if __name__ == "__main__":
    main()
