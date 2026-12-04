"""SIL-Ens: average the self-imitation rounds instead of choosing one.

Validation-based early stopping (``sil_vsil.py``) does not work here: the
validation signal is too noisy, so the selector either stops at round 0 (no
training at all) or picks a round far from the best.  The lesson is that *the
round should not be selected at all*.

This script tests the alternative that needs no selection: keep the heatmaps of
the last K rounds and average them.  Averaging is a variance-reduction step --
an individual round's predictor is trained on only a few paths and is therefore
noisy, while the average of several such predictors points at the corridor they
agree on.

No retraining is required: the per-round models are already deterministic, so
the ensemble is a post-processing of the same models.

Arms compared on the test queries (never used for anything):
  uniform    round 0
  round-1    the usual "train once"
  K-avg      average of rounds 1..K for K in {2,3,5,all}
  oracle     best single round on the test queries (selection bias; a bound)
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
KS = (2, 3, 5, 99)


def eval_cell(args):
    kind, label, weights_list, seed = args
    occ, start, goal = S.query(kind, np.random.default_rng(
        TEST_SEED + FAMILIES.index(kind)))
    if weights_list is None:
        heat = None
    else:
        hms = [S.predict_cells(w, occ, start, goal) for w in weights_list]
        heat = np.mean(hms, axis=0)
    res = S.plan_once(occ, start, goal, heat, 5000 + seed)
    return {"map": kind, "arm": label, "seed": seed,
            "success": bool(res["success"]),
            "first_iter": res.get("first_iter"), "cost": res.get("cost")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    rng = np.random.default_rng(0)
    models = []
    for it in range(args.rounds + 1):
        data, n_paths = S.collect(None if not models else models[-1], rng,
                                  seed_base=1000 * it)
        if data is None:
            break
        X, Y = data
        models.append(S.fit_mlp(X, Y, seed=it))
        print(f"round {it+1}: {n_paths} paths", flush=True)

    arms = [("uniform", None), ("round-1", [models[0]])]
    for k in KS:
        use = models[:min(k, len(models))]
        if len(use) >= 2:
            arms.append((f"avg-{len(use)}", use))

    cells = []
    for kind in FAMILIES:
        for label, wl in arms:
            w = None if wl is None else [json.loads(json.dumps(m)) for m in wl]
            for seed in range(args.seeds):
                cells.append((kind, label, w, seed))
    print(f"\n{len(cells)} runs", flush=True)

    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(eval_cell, c): c for c in cells}
        for i, f in enumerate(as_completed(futs), 1):
            rows.append(f.result())
            if i % 60 == 0 or i == len(cells):
                print(f"  {i}/{len(cells)}", flush=True)

    out = {"arms": [a[0] for a in arms], "per_map": {}}
    print(f"\n{'map':16s}" + "".join(f"{a:>10s}" for a in out["arms"]))
    for kind in FAMILIES:
        vals = {}
        for label, _ in arms:
            sub = [r for r in rows if r["map"] == kind and r["arm"] == label
                   and r["success"]]
            vals[label] = float(np.mean([r["first_iter"] for r in sub])) if sub else None
        out["per_map"][kind] = vals
        print(f"{kind:16s}" + "".join(
            f"{(vals[a] if vals[a] is not None else float('nan')):10.0f}"
            for a in out["arms"]))

    path = os.path.join(HERE, "results", "sil_ensemble.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nwritten -> {path}")


if __name__ == "__main__":
    main()
