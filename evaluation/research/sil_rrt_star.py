"""SIL-RRT*: self-imitation learning of a sampling distribution.

Dang & Edelkamp (2024) obtain a sampling prior *without an external expert*: the
planner plans with its current distribution, imitates its own successful paths,
and repeats.  Neither the paper nor any repository ships code, so this is a
reimplementation of the loop, with a small MLP standing in for their network.

The interesting question turned out not to be "does it help" (it does, on hard
maps) but **"for how long"**: pushed past a few rounds the distribution drifts
and the planner gets slower again.  This script therefore runs many rounds,
evaluates *every* stage on the same held-out queries, and records a collapse
diagnostic (the entropy of the predicted heatmap) alongside the planner metrics.

Usage
-----
    python sil_rrt_star.py --rounds 10 --eval-seeds 20 --workers 8
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import harness as H                                          # noqa: E402
from learned_prior import _labels, features, predict as predict_cells  # noqa: E402

SIZE = 100
FAMILIES = ("narrow_passage", "maze", "extreme_narrow")
TRAIN_QUERIES = 2
EVAL_SEEDS = 10
ITERS = 2000
MAX_STEP = 10.0
REWIRE = 25.0
GUIDED_P = 0.3


# --------------------------------------------------------------------- model
def fit_mlp(X: np.ndarray, Y: np.ndarray, hidden: int = 32, epochs: int = 40,
            seed: int = 0) -> dict:
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = (X - mu) / sd
    Yf = Y[:, None]
    rng = np.random.default_rng(seed)
    d_in = Z.shape[1]
    W1 = rng.normal(0, math.sqrt(2.0 / d_in), (d_in, hidden))
    b1 = np.zeros(hidden)
    W2 = rng.normal(0, math.sqrt(1.0 / hidden), (hidden, 1))
    b2 = np.zeros(1)
    params = [W1, b1, W2, b2]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    lr, beta1, beta2, eps = 3e-3, 0.9, 0.999, 1e-8
    bs, step = 4096, 0
    for _ in range(epochs):
        order = rng.permutation(len(Z))
        for i in range(0, len(order), bs):
            idx = order[i:i + bs]
            xb, yb = Z[idx], Yf[idx]
            h = np.maximum(0, xb @ W1 + b1)
            p = 1.0 / (1.0 + np.exp(-(h @ W2 + b2)))
            g = (p - yb) / len(idx)
            gW2 = h.T @ g
            gb2 = g.sum(0)
            gh = (g @ W2.T) * (h > 0)
            gW1 = xb.T @ gh
            gb1 = gh.sum(0)
            step += 1
            for k, gk in enumerate((gW1, gb1, gW2, gb2)):
                m[k] = beta1 * m[k] + (1 - beta1) * gk
                v[k] = beta2 * v[k] + (1 - beta2) * gk ** 2
                mh = m[k] / (1 - beta1 ** step)
                vh = v[k] / (1 - beta2 ** step)
                params[k] -= lr * mh / (np.sqrt(vh) + eps)
    return {"mu": mu.tolist(), "sd": sd.tolist(), "W1": W1.tolist(),
            "b1": b1.tolist(), "W2": W2.tolist(), "b2": b2.tolist()}


def heatmap_entropy(hm: np.ndarray) -> float:
    p = np.asarray(hm, dtype=float).ravel()
    p = p[p > 0]
    if p.size == 0:
        return 0.0
    p = p / p.sum()
    return float(-(p * np.log(p)).sum())


# ------------------------------------------------------------------ planning
def plan_once(occ, start, goal, heat, seed):
    gm = H.FastGridMap(occ)
    random.seed(seed)
    np.random.seed(seed)
    if heat is None:
        pl = H.InformedRRTStar(gm, start, goal, max_iter=ITERS, max_step=MAX_STEP,
                               rewire_radius=REWIRE, goal_sample_rate=0.05)
    else:
        pl = H.GuidedRRTStar(gm, start, goal, heatmap=heat, p=GUIDED_P,
                             use_ellipse=True, max_iter=ITERS,
                             max_step=MAX_STEP, rewire_radius=REWIRE,
                             goal_sample_rate=0.05)
    return H.run_full(pl, ITERS, check_every=100)


def query(kind, rng):
    occ, s0, g0 = H.build_map(kind, SIZE)
    free = np.argwhere(~occ)
    for _ in range(50):
        a = free[rng.integers(len(free))][::-1].astype(float)
        b = free[rng.integers(len(free))][::-1].astype(float)
        if math.dist(a, b) >= 45:
            return occ, tuple(a), tuple(b)
    return occ, s0, g0


# --------------------------------------------------------------- evaluation
def eval_cell(args):
    kind, stage, weights, seed = args
    # deterministic per-map query: hash() is randomised per process, which would
    # give every worker a different "held-out" query
    q_rng = np.random.default_rng(999 + FAMILIES.index(kind))
    occ, start, goal = query(kind, q_rng)
    heat = None if weights is None else predict_cells(weights, occ, start, goal)
    res = plan_once(occ, start, goal, heat, 5000 + seed)
    return {"map": kind, "stage": stage, "seed": seed,
            "success": bool(res["success"]),
            "first_iter": res.get("first_iter"),
            "cost": res.get("cost")}


# ---------------------------------------------------------------- the loop
def collect(model, rng, seed_base):
    X, Y, n_paths = [], [], 0
    for kind in FAMILIES:
        for q in range(TRAIN_QUERIES):
            occ, start, goal = query(kind, rng)
            heat = None if model is None else predict_cells(model, occ, start, goal)
            res = plan_once(occ, start, goal, heat, seed_base + 17 * q)
            if not res["success"] or not res.get("path"):
                continue
            F = features(occ, start, goal)
            lab = _labels(occ, res["path"])
            m = (~occ).ravel()
            X.append(F.reshape(F.shape[0], -1)[:, m].T)
            Y.append(lab.ravel()[m])
            n_paths += 1
    if not X:
        return None, 0
    return (np.concatenate(X), np.concatenate(Y)), n_paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--eval-seeds", type=int, default=EVAL_SEEDS)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default="sil_rrt_star_long.json")
    args = ap.parse_args()

    rng = np.random.default_rng(0)
    models = [None]
    stats = []
    t0 = time.time()

    for it in range(args.rounds + 1):
        data, n_paths = collect(models[-1], rng, seed_base=1000 * it)
        if data is None:
            print(f"iter {it}: no successful paths, stopping")
            break
        X, Y = data
        model = fit_mlp(X, Y, seed=it)
        models.append(model)

        hm_ent = None
        try:
            q_rng = np.random.default_rng(999)
            occ, start, goal = query(FAMILIES[0], q_rng)
            hm_ent = heatmap_entropy(predict_cells(model, occ, start, goal))
        except Exception:
            pass
        stats.append({"iteration": it, "paths": n_paths, "cells": int(len(Y)),
                      "heatmap_entropy": hm_ent})
        print(f"iter {it}: {n_paths} paths, {len(Y)} cells, "
              f"entropy={hm_ent if hm_ent is None else round(hm_ent, 2)} "
              f"({time.time()-t0:.0f}s)", flush=True)

    # ---- evaluate every stage on the same held-out queries --------------
    cells = []
    for si, model in enumerate(models):
        w = None if si == 0 else json.loads(json.dumps(model))
        for kind in FAMILIES:
            for seed in range(args.eval_seeds):
                cells.append((kind, si, w, seed))
    print(f"\nevaluating {len(cells)} runs with {args.workers} workers", flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(eval_cell, c): c for c in cells}
        for i, f in enumerate(as_completed(futs), 1):
            rows.append(f.result())
            if i % 40 == 0 or i == len(cells):
                print(f"  {i}/{len(cells)}", flush=True)

    evals = []
    for kind in FAMILIES:
        for si in range(len(models)):
            sub = [r for r in rows if r["map"] == kind and r["stage"] == si]
            ok = [r for r in sub if r["success"]]
            evals.append({
                "map": kind, "stage": si,
                "success": len(ok) / len(sub) if sub else 0.0,
                "first_iter": float(np.mean([r["first_iter"] for r in ok])) if ok else None,
                "first_median": float(np.median([r["first_iter"] for r in ok])) if ok else None,
                "cost": float(np.mean([r["cost"] for r in ok])) if ok else None,
            })

    out = os.path.join(HERE, "results", args.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"train": stats, "eval": evals,
                   "rounds": args.rounds, "eval_seeds": args.eval_seeds}, f, indent=2)
    print(f"\nwritten -> {out}\n")

    hdr = f"{'map':16s}" + "".join(f"{s:>8d}" for s in range(len(models)))
    print(hdr)
    for kind in FAMILIES:
        line = f"{kind:16s}"
        for si in range(len(models)):
            e = next(x for x in evals if x["map"] == kind and x["stage"] == si)
            line += f"{e['first_iter'] or float('nan'):8.0f}"
        print(line)
    print(f"\ntotal {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
