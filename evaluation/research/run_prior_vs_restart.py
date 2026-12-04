"""Does a learned prior beat restarting the classical planner?

The 7-DOF experiments could not answer this, because every prior there came from
the same planner (`acquire` runs RRT-Connect), and a same-source prior cannot
recover what its source cannot find.  In 2D we have a prior that is *not*
same-source: an MLP trained on 40 other maps (``learned_prior.train``).

Protocol: identical number of restarts, identical per-run budget, only the
sampling distribution differs.

  informed_xK   up to K restarts of Informed RRT* (uniform sampling)
  learned_xK    up to K restarts of RRT* guided by the learned heatmap (p = 0.3)

Both stop at the first success, so the metric is the *work needed to find a
solution* -- restarts consumed, iterations consumed, wall clock -- not the final
cost.  A prior that cannot reduce that work is not buying search efficiency, it
is just changing which random sample is drawn first.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import harness as H                                          # noqa: E402
from learned_prior import FAMILIES, predict, train           # noqa: E402

ITERS = 2000
RESTARTS = 5
QUERIES = 15
MODEL_PATH = os.path.join(HERE, "results", "learned_prior_model.json")


def ensure_model():
    if os.path.exists(MODEL_PATH):
        with open(MODEL_PATH, encoding="utf-8") as fh:
            return json.load(fh)
    model, n_maps = train()
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    with open(MODEL_PATH, "w", encoding="utf-8") as fh:
        json.dump(model, fh)
    print(f"trained on {n_maps} maps", flush=True)
    return model


def sample_query(kind, qi, size=100):
    occ, s0, g0 = H.build_map(kind, size)
    free = np.argwhere(~occ)
    rng = np.random.default_rng(31337 + 97 * qi + FAMILIES.index(kind))
    for _ in range(200):
        a = free[rng.integers(len(free))][::-1].astype(float)
        b = free[rng.integers(len(free))][::-1].astype(float)
        if float(np.linalg.norm(a - b)) >= 45.0:
            return a, b
    return np.asarray(s0, float), np.asarray(g0, float)


def run_cell(args):
    kind, qi, arm, iters = args
    ITERS = iters
    model = ensure_model()
    occ, _s, _g = H.build_map(kind, 100)
    start, goal = sample_query(kind, qi)
    heat = None
    if arm.startswith("learned"):
        heat = predict(model, occ, start, goal)

    total_ms = 0.0
    total_iters = 0
    for k in range(RESTARTS):
        random.seed(1000 * qi + k)
        np.random.seed(1000 * qi + k)
        gm = H.FastGridMap(occ)
        if heat is None:
            pl = H.InformedRRTStar(gm, start, goal, max_iter=ITERS, max_step=10.0,
                                   rewire_radius=25.0, goal_sample_rate=0.05)
        else:
            pl = H.GuidedRRTStar(gm, start, goal, heatmap=heat, p=0.3,
                                 use_ellipse=True, max_iter=ITERS, max_step=10.0,
                                 rewire_radius=25.0, goal_sample_rate=0.05)
        res = H.run_full(pl, ITERS, check_every=100)
        total_ms += float(res.get("time_ms") or 0.0)
        if res["success"]:
            return {"kind": kind, "query": qi, "arm": arm, "success": True,
                    "restarts": k + 1,
                    "iters": int(res.get("first_iter") or 0) + k * ITERS,
                    "ms": total_ms,
                    "cost": float(res.get("cost") or 0.0)}
        total_iters += ITERS
    return {"kind": kind, "query": qi, "arm": arm, "success": False,
            "restarts": RESTARTS, "iters": total_iters, "ms": total_ms, "cost": None}


def main():
    global ITERS
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--iters", type=int, default=ITERS)
    ap.add_argument("--queries", type=int, default=QUERIES)
    args = ap.parse_args()

    ITERS = args.iters
    ensure_model()
    arms = ("informed", "learned")
    cells = [(k, qi, a, args.iters) for k in FAMILIES for qi in range(args.queries)
             for a in arms]
    print(f"{len(cells)} cells", flush=True)

    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(run_cell, c): c for c in cells}
        for i, f in enumerate(as_completed(futs), 1):
            rows.append(f.result())
            if i % 10 == 0 or i == len(cells):
                print(f"  {i}/{len(cells)}", flush=True)

    path = os.path.join(HERE, "results", f"prior_vs_restart_{args.iters}_q{args.queries}.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({"iters": ITERS, "restarts": RESTARTS, "rows": rows}, fh, indent=2)

    print(f"\n{'map':16s} {'arm':10s} {'success':>8s} {'restarts':>9s} "
          f"{'iters':>8s} {'ms':>8s}")
    for kind in FAMILIES:
        for arm in arms:
            sub = [r for r in rows if r["kind"] == kind and r["arm"] == arm]
            ok = [r for r in sub if r["success"]]
            print(f"{kind:16s} {arm:10s} {len(ok)/len(sub):8.0%} "
                  f"{np.mean([r['restarts'] for r in sub]):9.2f} "
                  f"{np.mean([r['iters'] for r in sub]):8.0f} "
                  f"{np.mean([r['ms'] for r in sub]):8.0f}")
    print(f"\nwritten -> {path}")


if __name__ == "__main__":
    main()
