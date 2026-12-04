"""Insurance experiment: in scenes where the cheap pipeline fails, what does an
expensive prior buy, and what does it cost?

Arms (same 30 seeds per scene):
  classical          RRT-Connect x5 + shortcut            (~0.7 s, no prior)
  cheap_prior+tube   cheap RRT-Connect prior + tube 4k    (prior may not exist)
  exp_prior+tube     prior from an *escalated* search      (built once per
                     scene, reused across seeds) + tube 4k

The escalated prior is the "insurance premium": it is bought offline, once, and
then reused.  Its build time is reported separately and also amortised over the
30 seeds, because whether the insurance is worth it depends entirely on how many
times the same task is re-planned.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import problem as P                                        # noqa: E402
from problem import Arm7Problem                            # noqa: E402
from planners7d import RRTConnect, RRTStar, shortcut_path  # noqa: E402

HARD = ("cluttered_b", "cluttered_e", "cluttered_j", "cluttered_g")
MAX_STEP = 0.8
REWIRE = 1.5
TUBE_RADIUS = 1.2
ITERS = 4000
SHORTCUT = 150


def classical(prob, seed):
    best, bc = None, float("inf")
    for k in range(5):
        random.seed(seed * 100 + k)
        np.random.seed(seed * 100 + k)
        path, _, _ = RRTConnect(prob, max_iter=1500, max_step=MAX_STEP).plan()
        if not path:
            continue
        c = prob.path_cost(path)
        if c < bc:
            best, bc = path, c
    if best is None:
        return None
    return shortcut_path(prob, best, tries=SHORTCUT)


def cheap_prior(prob, seed):
    random.seed(seed)
    np.random.seed(seed)
    path, _, _ = RRTConnect(prob, max_iter=1500, max_step=MAX_STEP).plan()
    return path


def escalated_prior(prob):
    """Buy the best prior we can: growing RRT-Connect budgets, then long RRT*."""
    t0 = time.perf_counter()
    best, bc = None, float("inf")
    for budget in (1500, 6000, 20000):
        for seed in range(8):
            random.seed(seed)
            np.random.seed(seed)
            path, _, _ = RRTConnect(prob, max_iter=budget, max_step=MAX_STEP).plan()
            if not path:
                continue
            short = shortcut_path(prob, path, tries=400)
            c = prob.path_cost(short)
            if c < bc:
                best, bc = short, c
            break                      # this budget worked; stop escalating
        if best is not None:
            break
    if best is None:
        for seed in range(3):
            random.seed(100 + seed)
            np.random.seed(100 + seed)
            pl = RRTStar(prob, max_iter=12000, max_step=MAX_STEP,
                         rewire_radius=REWIRE)
            path, _, _ = pl.plan()
            if not path:
                continue
            short = shortcut_path(prob, path, tries=400)
            c = prob.path_cost(short)
            if c < bc:
                best, bc = short, c
            break
    return best, (time.perf_counter() - t0) * 1000.0


def refine(prob, prior, seed):
    if prior is None:
        return None
    random.seed(seed)
    np.random.seed(seed)
    pl = RRTStar(prob, max_iter=ITERS, max_step=MAX_STEP,
                 rewire_radius=REWIRE, seed_path=prior, tube=TUBE_RADIUS)
    path, _, _ = pl.plan()
    if not path:
        return None
    return shortcut_path(prob, path, tries=SHORTCUT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=30)
    args = ap.parse_args()

    rows = []
    priors = {}
    for scene in HARD:
        prob = Arm7Problem(scene)
        try:
            t0 = time.perf_counter()
            prior, build_ms = escalated_prior(prob)
            print(f"{scene}: escalated prior "
                  f"{'built' if prior else 'NOT FOUND'} "
                  f"cost={prob.path_cost(prior) if prior else float('nan'):.2f} "
                  f"in {build_ms/1000:.1f}s", flush=True)
            priors[scene] = {"cost": prob.path_cost(prior) if prior else None,
                             "build_ms": build_ms}
            prior_list = [q.tolist() for q in prior] if prior else None

            for seed in range(args.runs):
                t0 = time.perf_counter()
                c_path = classical(prob, seed)
                c_ms = (time.perf_counter() - t0) * 1000.0

                cp = cheap_prior(prob, seed)
                t0 = time.perf_counter()
                cp_path = refine(prob, cp, seed) if cp is not None else None
                cp_ms = (time.perf_counter() - t0) * 1000.0

                ep = [np.asarray(q, float) for q in prior_list] if prior_list else None
                t0 = time.perf_counter()
                ep_path = refine(prob, ep, seed) if ep is not None else None
                ep_ms = (time.perf_counter() - t0) * 1000.0

                rows.append({
                    "scenario": scene, "seed": seed,
                    "classical": {"success": c_path is not None,
                                  "cost": prob.path_cost(c_path) if c_path else None,
                                  "ms": c_ms},
                    "cheap": {"success": cp_path is not None,
                              "cost": prob.path_cost(cp_path) if cp_path else None,
                              "ms": cp_ms,
                              "prior_exists": cp is not None},
                    "exp": {"success": ep_path is not None,
                            "cost": prob.path_cost(ep_path) if ep_path else None,
                            "ms": ep_ms,
                            "prior_exists": ep is not None},
                })
                if (seed + 1) % 10 == 0:
                    print(f"  {scene} {seed+1}/{args.runs}", flush=True)
        finally:
            prob.close()

    out = os.path.join(HERE := os.path.dirname(os.path.abspath(__file__)),
                       "results7d", "insurance.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"priors": priors, "runs": rows}, f)
    print(f"\nwritten -> {out}")

    # quick summary
    for scene in HARD:
        sub = [r for r in rows if r["scenario"] == scene]
        print(f"\n== {scene}  (prior cost {priors[scene]['cost']}, "
              f"build {priors[scene]['build_ms']/1000:.1f}s)")
        for arm in ("classical", "cheap", "exp"):
            ok = [r[arm] for r in sub if r[arm]["success"]]
            c = np.mean([r["cost"] for r in ok]) if ok else float("nan")
            t = np.mean([r[arm]["ms"] for r in sub]) / 1000
            print(f"   {arm:10s} success={len(ok)/len(sub):5.0%}  cost={c:6.2f}  "
                  f"time={t:5.2f}s")


if __name__ == "__main__":
    main()
