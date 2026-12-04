"""7-DOF baselines + mechanism transfer, with shortcutting and 6 scenarios.

Planners
--------
rrt_connect   two-tree greedy planner (first-solution baseline)
rrt_star      single tree, choose-parent + rewire, full budget
informed      RRT* + ellipsoidal sampling after the first solution
warm          RRT* seeded with a cheap prior path (prior cost -> c_best at t=0)
tube          warm start + sampling confined to a shrinking tube

Every planner's final path is additionally polished by the *same* random
shortcutting routine, so ``cost_raw`` (algorithm) and ``cost_short``
(algorithm + polish) are both reported.

Prior source: a cheap RRT-Connect run with an escalating budget; its cost and
wall-clock time are logged separately (``prior_cost`` / ``prior_ms``).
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

import problem as P                                                # noqa: E402
from problem import Arm7Problem                                    # noqa: E402
from planners7d import (RRTConnect, RRTStar, InformedRRTStar,      # noqa: E402
                        shortcut_path)

SCENARIOS = tuple(P.SCENARIOS)
MAX_STEP = 0.8
REWIRE = 1.5
ITERS = 4000
TUBE_RADIUS = 1.2
SHORTCUT_TRIES = 150


def _prior(prob, seed):
    """Cheap RRT-Connect prior, escalated until it succeeds."""
    for budget in (200, 600, 1500, 3000):
        random.seed(seed)
        np.random.seed(seed)
        pl = RRTConnect(prob, max_iter=budget, max_step=MAX_STEP)
        t0 = time.perf_counter()
        path, _, _ = pl.plan()
        dt = (time.perf_counter() - t0) * 1000.0
        if path:
            return path, budget, dt
    return None, 3000, 0.0


def run_one(args):
    scen, planner, seed = args
    prob = Arm7Problem(scen)
    try:
        random.seed(seed)
        np.random.seed(seed)
        prob.state_checks = 0
        prob.cache_hits = 0
        prob.self_contacts = 0
        prob.env_contacts = 0
        t0 = time.perf_counter()

        prior, prior_iters, prior_ms = None, None, None
        if planner in ("warm", "tube"):
            prior, prior_iters, prior_ms = _prior(prob, seed)

        if planner == "rrt_connect":
            pl = RRTConnect(prob, max_iter=1500, max_step=MAX_STEP)
        elif planner == "rrt_star":
            pl = RRTStar(prob, max_iter=ITERS, max_step=MAX_STEP,
                         rewire_radius=REWIRE)
        elif planner == "informed":
            pl = InformedRRTStar(prob, max_iter=ITERS, max_step=MAX_STEP,
                                 rewire_radius=REWIRE)
        elif planner == "warm":
            if not prior:
                return _fail(scen, planner, seed, prob, prior_iters, prior_ms)
            pl = RRTStar(prob, max_iter=ITERS, max_step=MAX_STEP,
                         rewire_radius=REWIRE, seed_path=prior)
        elif planner == "tube":
            if not prior:
                return _fail(scen, planner, seed, prob, prior_iters, prior_ms)
            pl = RRTStar(prob, max_iter=ITERS, max_step=MAX_STEP,
                         rewire_radius=REWIRE, seed_path=prior,
                         tube=TUBE_RADIUS)
        else:
            raise ValueError(planner)

        path, _, st = pl.plan()
        plan_ms = (time.perf_counter() - t0) * 1000.0

        raw = list(path) if path else []
        cost_raw = prob.path_cost(raw) if raw else None
        short = shortcut_path(prob, raw, tries=SHORTCUT_TRIES) if raw else []
        cost_short = prob.path_cost(short) if short else None
        total_ms = (time.perf_counter() - t0) * 1000.0

        return {
            "scenario": scen,
            "family": P.FAMILY.get(scen, scen),
            "planner": planner,
            "seed": seed,
            "success": bool(raw),
            "cost_raw": cost_raw,
            "cost_short": cost_short,
            "prior_cost": prob.path_cost(prior) if prior else None,
            "prior_iters": prior_iters,
            "prior_ms": prior_ms,
            "plan_ms": plan_ms,
            "total_ms": total_ms,
            "state_checks": prob.state_checks,
            "cache_hits": prob.cache_hits,
            "self_contacts": prob.self_contacts,
            "env_contacts": prob.env_contacts,
            "edge_checks": st.edge_checks,
            "nodes": st.nodes,
            "first_iter": st.first_iter,
        }
    finally:
        prob.close()


def _fail(scen, planner, seed, prob, prior_iters, prior_ms):
    return {"scenario": scen, "family": P.FAMILY.get(scen, scen),
            "planner": planner, "seed": seed, "success": False,
            "cost_raw": None, "cost_short": None, "prior_cost": None,
            "prior_iters": prior_iters, "prior_ms": prior_ms,
            "plan_ms": None, "total_ms": None,
            "state_checks": prob.state_checks, "cache_hits": prob.cache_hits,
            "edge_checks": 0, "nodes": 0, "first_iter": None}


PLANNERS = ("rrt_connect", "rrt_star", "informed", "warm", "tube")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=30)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", default="results7d/baselines_v2.json")
    args = ap.parse_args()

    cells = [(s, pl, seed) for s in SCENARIOS for pl in PLANNERS
             for seed in range(args.runs)]
    out_path = os.path.join(HERE, args.out)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    t0, done = time.time(), []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(run_one, c): c for c in cells}
        for i, f in enumerate(as_completed(futs), 1):
            done.append(f.result())
            if i % 25 == 0 or i == len(cells):
                print(f"  {i}/{len(cells)}  {time.time()-t0:.0f}s", flush=True)
                with open(out_path, "w", encoding="utf-8") as fh:
                    json.dump(done, fh)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(done, fh)
    print(f"done in {time.time()-t0:.0f}s -> {out_path}")


if __name__ == "__main__":
    main()
