"""The null hypothesis for the insurance claim: spend the premium on retries.

Our positive result is that in hard scenes an offline prior restores 100% success
where the classical pipeline gets 0-47%.  The obvious objection is that the prior
is simply *more compute*: give the classical pipeline the same wall clock and it
should catch up.

This experiment tests exactly that.  For each hard scene the classical pipeline
receives the same **amortised per-query budget** as the prior arm:

    budget = prior_build / n_replans  +  refinement_time

and spends it on as many RRT-Connect restarts as fit, keeping the best path.
If classical reaches the same success rate, the insurance claim is dead and the
prior is just compute.  If it stays low, the claim survives for a reason we can
state precisely: restarts do not explore new homotopy classes here, so more of
them do not help.

Arms
  cheap     5 restarts, fixed (the earlier baseline)
  budgeted  restarts until the amortised budget is exhausted
  prior     the offline prior + 4k refinement (from the insurance suite)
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from problem import Arm7Problem                            # noqa: E402
from planners7d import RRTConnect, RRTStar, shortcut_path  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
MAX_STEP = 0.8
REWIRE = 1.5
TUBE_RADIUS = 1.2
ITERS = 4000
SHORTCUT = 150
N_REPLANS = 30          # the amortisation horizon used in the insurance study


def run_cell(args):
    scene, seed, prior, budget_s = args
    prob = Arm7Problem(scene)
    try:
        out = {"scenario": scene, "seed": seed, "budget_s": budget_s}

        # ---- cheap arm: fixed 5 restarts ------------------------------
        t0 = time.perf_counter()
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
        if best is not None:
            short = shortcut_path(prob, best, tries=SHORTCUT)
            out["cheap"] = {"success": True, "cost": prob.path_cost(short),
                            "ms": (time.perf_counter() - t0) * 1000}
        else:
            out["cheap"] = {"success": False, "cost": None,
                            "ms": (time.perf_counter() - t0) * 1000}

        # ---- budgeted arm: restarts until the budget runs out ---------
        t0 = time.perf_counter()
        best, bc, k = None, float("inf"), 0
        while (time.perf_counter() - t0) < budget_s and k < 400:
            random.seed(seed * 1000 + k)
            np.random.seed(seed * 1000 + k)
            path, _, _ = RRTConnect(prob, max_iter=1500, max_step=MAX_STEP).plan()
            k += 1
            if not path:
                continue
            c = prob.path_cost(path)
            if c < bc:
                best, bc = path, c
        elapsed = (time.perf_counter() - t0) * 1000
        short = shortcut_path(prob, best, tries=SHORTCUT) if best is not None else None
        out["budgeted"] = {"success": short is not None,
                           "cost": prob.path_cost(short) if short else None,
                           "ms": elapsed, "restarts": k}

        # ---- prior arm: offline prior + 4k refinement -----------------
        t0 = time.perf_counter()
        res = None
        if prior is not None:
            ep = [np.asarray(q, float) for q in prior]
            random.seed(seed)
            np.random.seed(seed)
            pl = RRTStar(prob, max_iter=ITERS, max_step=MAX_STEP,
                         rewire_radius=REWIRE, seed_path=ep, tube=TUBE_RADIUS)
            path, _, _ = pl.plan()
            if path:
                res = shortcut_path(prob, path, tries=SHORTCUT)
        out["prior"] = {"success": res is not None,
                        "cost": prob.path_cost(res) if res else None,
                        "ms": (time.perf_counter() - t0) * 1000}
        return out
    finally:
        prob.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=30)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    with open(os.path.join(HERE, "results7d", "insurance_suite.json"),
              encoding="utf-8") as f:
        ins = json.load(f)
    priors = ins["priors"]

    # amortised per-query budget = build/30 + the prior arm's refinement time
    refine = {}
    for sc in priors:
        ms = [r["exp"]["ms"] for r in ins["runs"]
              if r["scenario"] == sc and r["exp"]["success"] and r["exp"]["ms"]]
        refine[sc] = float(np.mean(ms)) / 1000 if ms else 3.0
    budget = {sc: priors[sc]["build_ms"] / 1000 / N_REPLANS + refine[sc]
              for sc in priors}
    for sc in budget:
        print(f"  {sc:14s} prior_build={priors[sc]['build_ms']/1000:5.1f}s  "
              f"amortised={priors[sc]['build_ms']/1000/N_REPLANS:4.2f}s  "
              f"refine={refine[sc]:4.2f}s  -> budget={budget[sc]:5.2f}s",
              flush=True)

    cells = [(sc, seed, priors[sc]["path"], budget[sc])
             for sc in priors for seed in range(args.runs)]
    rows, t0 = [], time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(run_cell, c): c for c in cells}
        for i, f in enumerate(as_completed(futs), 1):
            rows.append(f.result())
            if i % 20 == 0 or i == len(cells):
                print(f"  {i}/{len(cells)}  {time.time()-t0:.0f}s", flush=True)

    out_path = os.path.join(HERE, "results7d", "premium_vs_retries.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"budget": budget, "runs": rows}, f)
    print(f"\nwritten -> {out_path}")

    print(f"\n{'scene':14s} {'budget':>6s} {'cheap':>7s} {'restarts':>8s} "
          f"{'budgeted':>8s} {'prior':>7s}")
    for sc in priors:
        sub = [r for r in rows if r["scenario"] == sc]
        c = np.mean([r["cheap"]["success"] for r in sub]) * 100
        b = np.mean([r["budgeted"]["success"] for r in sub]) * 100
        p = np.mean([r["prior"]["success"] for r in sub]) * 100
        kr = np.mean([r["budgeted"]["restarts"] for r in sub])
        print(f"{sc:14s} {budget[sc]:6.2f} {c:6.0f}% {kr:8.1f} {b:7.0f}% "
              f"{p:6.0f}%")


if __name__ == "__main__":
    main()
