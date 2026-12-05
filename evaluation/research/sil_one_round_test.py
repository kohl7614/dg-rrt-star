"""Test the "one round" recommendation properly.

§4.10 recommends running exactly one self-imitation round, but the comparison in
the paper picks the best round on the same queries it reports. This runs the
narrow version of that claim with per-seed records and a paired test:

  stage 0   uniform Informed RRT*
  stage 1   RRT* guided by the round-1 model (trained on 6 paths, no peeking)

on two query sets: the one used before, and a fresh one that was never involved
in any earlier analysis. A recommendation that only holds on the first set is
not a recommendation.
"""

from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
from scipy.stats import wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import sil_rrt_star as S                                     # noqa: E402

FAMILIES = S.FAMILIES
SEEDS = 20
QUERY_SETS = {"original": 999, "fresh": 90210}


def cell(args):
    kind, stage, weights, seed, qseed = args
    occ, start, goal = S.query(kind, np.random.default_rng(qseed + FAMILIES.index(kind)))
    heat = None if stage == 0 else S.predict_cells(weights, occ, start, goal)
    res = S.plan_once(occ, start, goal, heat, 5000 + seed)
    return {"map": kind, "stage": stage, "seed": seed, "qset": qseed,
            "success": bool(res["success"]), "first": res.get("first_iter")}


def main():
    rng = np.random.default_rng(0)
    data, n_paths = S.collect(None, rng, seed_base=0)
    model = S.fit_mlp(*data, seed=0)
    print(f"round-1 model trained on {n_paths} paths", flush=True)
    w = json.loads(json.dumps(model))

    cells = [(k, st, w if st else None, seed, qs)
             for qs in QUERY_SETS.values()
             for k in FAMILIES for st in (0, 1) for seed in range(SEEDS)]
    rows = []
    with ProcessPoolExecutor(max_workers=8) as pool:
        futs = [pool.submit(cell, c) for c in cells]
        for i, f in enumerate(as_completed(futs), 1):
            rows.append(f.result())
            if i % 30 == 0:
                print(f"  {i}/{len(cells)}", flush=True)

    out = {"rows": rows, "query_sets": QUERY_SETS, "seeds": SEEDS}
    with open(os.path.join(HERE, "results", "sil_one_round.json"), "w",
              encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)

    print(f"\n{'query set':10s} {'map':16s} {'uniform':>8s} {'round 1':>8s} "
          f"{'delta':>7s} {'p':>7s}")
    for name, qs in QUERY_SETS.items():
        for kind in FAMILIES:
            a = {r["seed"]: r for r in rows if r["map"] == kind and r["stage"] == 0
                 and r["qset"] == qs and r["success"]}
            b = {r["seed"]: r for r in rows if r["map"] == kind and r["stage"] == 1
                 and r["qset"] == qs and r["success"]}
            ks = sorted(set(a) & set(b))
            if len(ks) < 5:
                print(f"{name:10s} {kind:16s}  (only {len(ks)} paired)")
                continue
            x = np.array([a[k]["first"] for k in ks], float)
            y = np.array([b[k]["first"] for k in ks], float)
            p = wilcoxon(x, y).pvalue if len(ks) >= 6 else float("nan")
            print(f"{name:10s} {kind:16s} {x.mean():8.0f} {y.mean():8.0f} "
                  f"{(y.mean()-x.mean())/x.mean()*100:+6.0f}% {p:7.3f}")
    print("\nwritten -> research/results/sil_one_round.json")


if __name__ == "__main__":
    main()
