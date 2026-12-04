"""BIT* baseline: equal-wall-clock comparison against the prior+refinement arm.

The earlier BIT* attempts could not be used as a baseline (empty-queue deadlock,
then premature batch termination, then the goal vertex never being proposed as an
edge).  The version in ``bitstar.py`` fixes those and improves monotonically with
batches, so it can now be run under a *time* budget and compared properly.

Why a time budget rather than a collision-check budget: a BIT* edge is a long
chord and ``is_valid_edge`` discretises at EDGE_RES, so its checks count scales
with edge length.  Comparing at equal checks therefore flatters the RRT* family;
wall clock is the honest common currency, and the check count is reported as well
so both readings are available.

Each seed gets the same cheap RRT-Connect prior the ``tube`` arm uses, so the two
arms differ only in how they exploit it.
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
from bitstar import BITStar                                # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SCENES = ("sparse_a", "sparse_b", "cluttered_a", "cluttered_b", "wall_a", "wall_b")
MAX_STEP = 0.8
REWIRE = 1.5
TUBE = 1.2
ITERS = 4000
BUDGET_S = 5.0
BATCH = 100
K_NN = 20
MAX_EDGE = 1.5


def run_cell(args):
    scene, seed, budget_s = args
    prob = Arm7Problem(scene)
    try:
        random.seed(seed)
        np.random.seed(seed)
        t0 = time.perf_counter()
        prior, _, _ = RRTConnect(prob, max_iter=1500, max_step=MAX_STEP).plan()
        prior_ms = (time.perf_counter() - t0) * 1000.0
        if prior is None:
            return {"scenario": scene, "seed": seed, "prior": False}

        # ---- BIT* under the time budget -------------------------------
        remaining = max(0.5, budget_s - prior_ms / 1000.0)
        random.seed(seed)
        np.random.seed(seed)
        t0 = time.perf_counter()
        bs = BITStar(prob, batch=BATCH, k_nn=K_NN, max_checks=10 ** 7,
                     max_batches=10 ** 6, deadline_s=remaining,
                     seed_path=prior, max_edge=MAX_EDGE, rng_seed=seed)
        path, cost = bs.plan()
        bit_ms = (time.perf_counter() - t0) * 1000.0
        bit_short = shortcut_path(prob, path, tries=150) if path else None

        # ---- tube arm, same prior, same total wall clock --------------
        random.seed(seed)
        np.random.seed(seed)
        t0 = time.perf_counter()
        pl = RRTStar(prob, max_iter=ITERS, max_step=MAX_STEP,
                     rewire_radius=REWIRE, seed_path=prior, tube=TUBE)
        tpath, _, _ = pl.plan()
        tube_ms = (time.perf_counter() - t0) * 1000.0
        tube_short = shortcut_path(prob, tpath, tries=150) if tpath else None

        return {
            "scenario": scene, "seed": seed, "prior": True,
            "prior_cost": prob.path_cost(prior), "prior_ms": prior_ms,
            "bitstar": {"success": bool(path), "cost": prob.path_cost(bit_short) if bit_short else None,
                        "raw_cost": cost if np.isfinite(cost) else None,
                        "ms": bit_ms, "checks": bs.checks,
                        "samples": bs.samples, "batches": bs.batches},
            "tube": {"success": bool(tpath),
                     "cost": prob.path_cost(tube_short) if tube_short else None,
                     "ms": tube_ms},
        }
    finally:
        prob.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--budget", type=float, default=BUDGET_S)
    args = ap.parse_args()

    cells = [(s, seed, args.budget) for s in SCENES for seed in range(args.runs)]
    rows, t0 = [], time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(run_cell, c): c for c in cells}
        for i, f in enumerate(as_completed(futs), 1):
            rows.append(f.result())
            if i % 20 == 0 or i == len(cells):
                print(f"  {i}/{len(cells)}  {time.time()-t0:.0f}s", flush=True)

    out = os.path.join(HERE, "results7d", "bitstar_baseline.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump({"budget_s": args.budget, "runs": rows}, fh)
    print(f"\nwritten -> {out}\n")

    ok = [r for r in rows if r.get("prior")]
    for arm in ("bitstar", "tube"):
        cells_ = [r[arm] for r in ok]
        rs = [c for c in cells_ if c["success"] and c.get("cost")]
        times = [c["ms"] for c in cells_ if c.get("ms")]
        print(f"{arm:8s} success={len(rs)/len(cells_):5.0%}  "
              f"cost={np.mean([c['cost'] for c in rs]):6.2f}  "
              f"time={np.mean(times)/1000:5.2f}s")
    paired = [(r["bitstar"]["cost"], r["tube"]["cost"]) for r in ok
              if r["bitstar"]["success"] and r["tube"]["success"]]
    if paired:
        b = np.array([a for a, _ in paired]); t = np.array([x for _, x in paired])
        print(f"paired n={len(paired)}  bitstar={b.mean():.2f}  tube={t.mean():.2f}  "
              f"delta={(b.mean()-t.mean())/t.mean()*100:+.1f}%")


if __name__ == "__main__":
    main()
