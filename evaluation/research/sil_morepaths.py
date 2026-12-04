"""Does the instability come from too little data per round?

``sil_rrt_star.py`` trains each round on 6 paths (2 queries x 3 families), which
is very little: the predictor is noisy, so the next round's sampling changes for
reasons that have nothing to do with the map.  That would explain everything we
saw -- the round-to-round swing, the failure of validation selection, and the
failure of averaging.

This script tests that explanation directly: same loop, same everything, but
6 queries per family (18 paths per round).  If the shape of the round-to-round
curve becomes monotone, the instability is a data-volume artifact rather than a
property of self-imitation.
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
TEST_SEED = 999


def eval_cell(args):
    kind, stage, weights, seed = args
    occ, start, goal = S.query(kind, np.random.default_rng(
        TEST_SEED + FAMILIES.index(kind)))
    heat = None if weights is None else S.predict_cells(weights, occ, start, goal)
    res = S.plan_once(occ, start, goal, heat, 5000 + seed)
    return {"map": kind, "stage": stage, "seed": seed,
            "success": bool(res["success"]),
            "first_iter": res.get("first_iter"), "cost": res.get("cost")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--queries", type=int, default=6,
                    help="training queries per family per round")
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default="sil_morepaths.json")
    args = ap.parse_args()

    S.TRAIN_QUERIES = args.queries          # the knob under test
    rng = np.random.default_rng(0)
    models = [None]
    for it in range(args.rounds + 1):
        data, n_paths = S.collect(models[-1], rng, seed_base=1000 * it)
        if data is None:
            break
        X, Y = data
        models.append(S.fit_mlp(X, Y, seed=it))
        print(f"round {it}: {n_paths} paths, {len(Y)} cells", flush=True)

    cells = []
    for si, m in enumerate(models):
        w = None if si == 0 else json.loads(json.dumps(m))
        for kind in FAMILIES:
            for seed in range(args.seeds):
                cells.append((kind, si, w, seed))
    print(f"\n{len(cells)} runs", flush=True)

    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(eval_cell, c): c for c in cells}
        for i, f in enumerate(as_completed(futs), 1):
            rows.append(f.result())
            if i % 60 == 0 or i == len(cells):
                print(f"  {i}/{len(cells)}", flush=True)

    per_map, summary = {}, {}
    print(f"\n{'map':16s}" + "".join(f"{s:>7d}" for s in range(len(models))))
    for kind in FAMILIES:
        f = {}
        for si in range(len(models)):
            sub = [r for r in rows if r["map"] == kind and r["stage"] == si
                   and r["success"]]
            f[si] = float(np.mean([r["first_iter"] for r in sub])) if sub else None
        per_map[kind] = f
        print(f"{kind:16s}" + "".join(
            f"{(f[s] if f[s] is not None else float('nan')):7.0f}"
            for s in range(len(models))))
        vals = [f[s] for s in f if f[s] is not None]
        summary[kind] = {"best": min(vals), "worst": max(vals),
                         "spread": max(vals) - min(vals), "uniform": f[0]}

    print()
    for kind, s in summary.items():
        print(f"{kind:16s} uniform={s['uniform']:.0f} best={s['best']:.0f} "
              f"worst={s['worst']:.0f} spread={s['spread']:.0f}")

    path = os.path.join(HERE, "results", args.out)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({"queries": args.queries, "rounds": args.rounds,
                   "per_map": per_map, "summary": summary}, fh, indent=2)
    print(f"\nwritten -> {path}")


if __name__ == "__main__":
    main()
