"""V-SIL-RRT*: self-imitation with a validation-selected stopping round.

§4.12 shows the plain loop is unstable: the best round differs per map and the
spread between the best and the worst round is larger than the gain over uniform
sampling.  A single run therefore looks good or bad by luck.

The fix a practitioner would actually apply is boring: **do not pick the round on
the data you report.**  Hold out a validation query, watch time-to-first-solution
on it after every round, keep the best round and stop once it stops improving.
That costs a handful of extra planning runs and removes the lottery.

This script runs that protocol and reports the three things needed to judge it:

  * the validation curve (what the selector sees);
  * the test curve  (what we actually report -- never used for selection);
  * the regret of the selected round against the best possible test round.

Arms
----
  uniform        round 0
  fixed-1        the usual "train once" choice
  oracle         best round on the TEST queries -- selection bias, shown only to
                 bound how much a selector could win
  v-sil          the round chosen by the validation curve (this method)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import sil_rrt_star as S                                     # noqa: E402

FAMILIES = S.FAMILIES
VAL_SEED = 7000
TEST_SEED = 999
PATIENCE = 3


def eval_cell(args):
    kind, stage, weights, seed, split = args
    occ, start, goal = S.query(kind, np.random.default_rng(
        (VAL_SEED if split == "val" else TEST_SEED) + FAMILIES.index(kind)))
    heat = None if weights is None else S.predict_cells(weights, occ, start, goal)
    res = S.plan_once(occ, start, goal, heat, 5000 + seed)
    return {"map": kind, "stage": stage, "seed": seed, "split": split,
            "success": bool(res["success"]),
            "first_iter": res.get("first_iter"), "cost": res.get("cost")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--val-seeds", type=int, default=5)
    ap.add_argument("--test-seeds", type=int, default=20)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    rng = np.random.default_rng(0)
    models = [None]
    stats = []

    for it in range(args.rounds + 1):
        data, n_paths = S.collect(models[-1], rng, seed_base=1000 * it)
        if data is None:
            break
        X, Y = data
        models.append(S.fit_mlp(X, Y, seed=it))
        stats.append({"iteration": it, "paths": n_paths})
        print(f"iter {it}: {n_paths} paths", flush=True)

    # ---- evaluate every stage on validation and test ---------------------
    cells = []
    for si, m in enumerate(models):
        w = None if si == 0 else json.loads(json.dumps(m))
        for kind in FAMILIES:
            for seed in range(args.val_seeds):
                cells.append((kind, si, w, seed, "val"))
            for seed in range(args.test_seeds):
                cells.append((kind, si, w, seed, "test"))
    print(f"\n{len(cells)} runs on {args.workers} workers", flush=True)

    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(eval_cell, c): c for c in cells}
        for i, f in enumerate(as_completed(futs), 1):
            rows.append(f.result())
            if i % 100 == 0 or i == len(cells):
                print(f"  {i}/{len(cells)}", flush=True)

    def agg(kind, stage, split):
        sub = [r for r in rows if r["map"] == kind and r["stage"] == stage
               and r["split"] == split and r["success"]]
        return (float(np.mean([r["first_iter"] for r in sub])) if sub else None,
                float(np.mean([r["cost"] for r in sub])) if sub else None)

    out = {"rounds": args.rounds, "patience": PATIENCE, "train": stats, "per_map": {}}
    for kind in FAMILIES:
        n_stages = len(models)
        val = [agg(kind, s, "val")[0] for s in range(n_stages)]
        test = [agg(kind, s, "test")[0] for s in range(n_stages)]

        # ---- V-SIL: best validation round, early stop after PATIENCE -----
        best_s, best_v, since = 0, val[0], 0
        for s in range(1, n_stages):
            if val[s] is not None and (best_v is None or val[s] < best_v - 1e-9):
                best_s, best_v, since = s, val[s], 0
            else:
                since += 1
                if since >= PATIENCE:
                    break
        test_best = min(range(n_stages), key=lambda s: test[s])

        out["per_map"][kind] = {
            "val": val, "test": test,
            "vsil_stage": best_s, "vsil_test": test[best_s],
            "fixed1_test": test[1] if n_stages > 1 else None,
            "uniform_test": test[0],
            "oracle_stage": test_best, "oracle_test": test[test_best],
            "regret": (test[best_s] - test[test_best]) if test[best_s] is not None else None,
        }

    path = os.path.join(HERE, "results", "sil_vsil.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print(f"\n{'map':16s} {'uniform':>8s} {'fixed-1':>8s} {'v-sil':>8s} "
          f"{'oracle':>8s} {'regret':>8s}  stage")
    for kind in FAMILIES:
        d = out["per_map"][kind]
        print(f"{kind:16s} {d['uniform_test']:8.0f} {d['fixed1_test']:8.0f} "
              f"{d['vsil_test']:8.0f} {d['oracle_test']:8.0f} "
              f"{d['regret']:8.0f}  {d['vsil_stage']} (oracle {d['oracle_stage']})")
    print(f"\nwritten -> {path}")


if __name__ == "__main__":
    main()
