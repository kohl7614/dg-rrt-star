"""SIL-RRT*: self-imitation learning of a sampling distribution.

Dang & Edelkamp (2024) obtain a sampling prior *without an external expert*: the
planner plans with its current distribution, imitates its own successful paths,
and repeats.  Neither the paper nor any repository ships code, so this is a
reimplementation of the loop, with a small MLP standing in for their network.

Loop
----
    iteration 0   uniform Informed RRT*          -> paths
    forever       train a per-cell predictor on the paths collected so far
                  plan with the predicted heatmap (guided sampling, p = 0.3)
                  collect the new paths and retrain

The comparison of interest is exactly the paper's: does self-imitation reduce
the iterations needed to find a first solution, and at what cost in path length?

Kept honest
-----------
* training and evaluation use *different* queries and different random pairs;
* the model never sees the optimal path, only what the planner found;
* every iteration is evaluated on the same held-out queries.
"""

from __future__ import annotations

import json
import math
import os
import random
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import harness as H                                          # noqa: E402
from learned_prior import _labels, features, predict as predict_cells  # noqa: E402

SIZE = 100
FAMILIES = ("narrow_passage", "maze", "extreme_narrow")
TRAIN_QUERIES = 2          # per family per iteration
N_ITER = 3                 # self-imitation rounds after the uniform warm-up
EVAL_SEEDS = 10
ITERS = 2000
MAX_STEP = 10.0
REWIRE = 25.0
GUIDED_P = 0.3


# --------------------------------------------------------------------- model
def fit_mlp(X: np.ndarray, Y: np.ndarray, hidden: int = 32, epochs: int = 40,
            seed: int = 0) -> dict:
    """Two-layer MLP on per-cell features; same optimiser as learned_prior."""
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


def heatmap(model, occ, start, goal):
    return predict_cells(model, occ, start, goal)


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
    res = H.run_full(pl, ITERS, check_every=100)
    return res


def query(kind, rng):
    occ, s0, g0 = H.build_map(kind, SIZE)
    free = np.argwhere(~occ)
    for _ in range(50):
        a = free[rng.integers(len(free))][::-1].astype(float)
        b = free[rng.integers(len(free))][::-1].astype(float)
        if math.dist(a, b) >= 45:
            return occ, tuple(a), tuple(b)
    return occ, s0, g0


# ------------------------------------------------------------------ the loop
def collect(model, rng, seed_base):
    """Run the planner with the current distribution; return training rows."""
    X, Y, n_paths = [], [], 0
    for kind in FAMILIES:
        for q in range(TRAIN_QUERIES):
            occ, start, goal = query(kind, rng)
            heat = None if model is None else heatmap(model, occ, start, goal)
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
    rng = np.random.default_rng(0)
    models = [None]
    stats = []
    t0 = time.time()

    for it in range(N_ITER + 1):
        data, n_paths = collect(models[-1], rng, seed_base=1000 * it)
        if data is None:
            print(f"iter {it}: no successful paths, stopping")
            break
        X, Y = data
        model = fit_mlp(X, Y, seed=it)
        models.append(model)
        stats.append({"iteration": it, "paths": n_paths, "cells": int(len(Y))})
        print(f"iter {it}: {n_paths} paths, {len(Y)} cells, "
              f"trained in {time.time()-t0:.0f}s", flush=True)

    # ---- evaluate every model on the same held-out queries --------------
    evals = []
    for kind in FAMILIES:
        q_rng = np.random.default_rng(999)
        occ, start, goal = query(kind, q_rng)
        for k, model in enumerate(models):
            heat = None if k == 0 else heatmap(model, occ, start, goal)
            firsts, costs, ok = [], [], 0
            for s in range(EVAL_SEEDS):
                res = plan_once(occ, start, goal, heat, 5000 + s)
                if res["success"]:
                    ok += 1
                    firsts.append(res["first_iter"] or 0)
                    costs.append(res["cost"])
            evals.append({"map": kind, "stage": k, "success": ok / EVAL_SEEDS,
                          "first_iter": float(np.mean(firsts)) if firsts else None,
                          "cost": float(np.mean(costs)) if costs else None})
    print(f"\ntotal {time.time()-t0:.0f}s")
    print(f"{'map':16s} {'stage':>5s} {'succ':>6s} {'first':>8s} {'cost':>8s}")
    for e in evals:
        print(f"{e['map']:16s} {e['stage']:5d} {e['success']:6.0%} "
              f"{(e['first_iter'] or float('nan')):8.0f} {(e['cost'] or float('nan')):8.2f}")

    out = os.path.join(HERE, "results", "sil_rrt_star.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"train": stats, "eval": evals}, f, indent=2)
    print(f"\nwritten -> {out}")


if __name__ == "__main__":
    main()
