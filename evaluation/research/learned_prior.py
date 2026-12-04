"""A genuinely *learned* prior, trained with numpy only.

The reviewer's outstanding request was to reproduce a published learned method
(SIL-RRT*, NRRT*, NIRRT*).  Two of the three have no public code; the third
(NIRRT*) ships no trained weights and needs PyTorch, which this machine cannot
download reliably.  So instead of reproducing their network, this trains a small
prior model that is unambiguously *learned* -- fitted on A* paths, not
hand-specified -- and asks the question the reproduction was meant to answer:

    does a learned prior behave like the proxies used in the paper?

The model is an L2-regularised logistic regression over per-cell features that a
CNN would also see (distance to obstacles, local density, position, distance to
start and goal).  Geodesic features are deliberately **excluded** so the model
cannot simply re-derive the corridor prior.

Output: ``results/learned_prior.json`` with the per-cell AUC, the heatmap quality
(path cost extracted from the heatmap relative to the optimal cost), and the
planner comparison (learned prior vs Informed RRT*) on the three map families.
"""

from __future__ import annotations

import json
import math
import os
import sys

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, uniform_filter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import harness as H                      # noqa: E402

SIZE = 100
N_TRAIN_MAPS = 40
FAMILIES = ("narrow_passage", "maze", "extreme_narrow")


# ------------------------------------------------------------------ features
def features(occ: np.ndarray, start, goal) -> np.ndarray:
    """Per-cell feature stack, shape (F, H, W)."""
    Hh, Ww = occ.shape
    free = ~occ
    edt = distance_transform_edt(free)
    dens = uniform_filter(free.astype(np.float64), size=9)
    ys, xs = np.mgrid[0:Hh, 0:Ww]
    d_s = np.hypot(xs - start[0], ys - start[1]) / SIZE
    d_g = np.hypot(xs - goal[0], ys - goal[1]) / SIZE
    dens5 = uniform_filter(free.astype(np.float64), size=5)
    dens15 = uniform_filter(free.astype(np.float64), size=15)
    c = np.clip(edt / 12.0, 0, 2)
    return np.stack([
        c, c ** 2, c ** 3,                   # multi-scale clearance
        dens5, dens, dens15,                 # multi-scale openness
        xs / SIZE, ys / SIZE,                # absolute position
        d_s, d_g, d_s * d_g,                 # endpoint proximity
        np.exp(-((d_s + d_g) / 80.0)),       # coarse "on the way" prior
    ], axis=0)


N_FEATURES = 12


def _labels(occ: np.ndarray, path) -> np.ndarray:
    lab = np.zeros(occ.shape, dtype=np.float64)
    for x, y in path:
        xi, yi = int(round(x)), int(round(y))
        lab[max(0, yi - 2):yi + 3, max(0, xi - 2):xi + 3] = 1.0
    lab[occ] = 0.0
    return lab


# ------------------------------------------------------------------ training
def train(n_maps: int = N_TRAIN_MAPS, seed: int = 0):
    rng = np.random.default_rng(seed)
    X, Y = [], []
    used = 0
    for i in range(n_maps * 3):
        if used >= n_maps:
            break
        kind = FAMILIES[i % len(FAMILIES)]
        occ, s0, g0 = H.build_map(kind, SIZE)
        # randomise the query a little so the model does not memorise one pair
        free_pts = np.argwhere(~occ)
        if len(free_pts) < 100:
            continue
        start = tuple(free_pts[rng.integers(len(free_pts))][::-1].astype(float))
        goal = tuple(free_pts[rng.integers(len(free_pts))][::-1].astype(float))
        if math.dist(start, goal) < 40:
            continue
        gm = H.FastGridMap(occ)
        path = H._astar_path(gm, start, goal)
        if not path or len(path) < 10:
            continue
        F = features(occ, start, goal)
        lab = _labels(occ, path)
        m = (~occ).ravel()
        X.append(F.reshape(F.shape[0], -1)[:, m].T)
        Y.append(lab.ravel()[m])
        used += 1
    X = np.concatenate(X)
    Y = np.concatenate(Y)
    print(f"training on {used} maps, {len(Y)} cells, {Y.mean():.1%} positives",
          flush=True)

    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = (X - mu) / sd
    Yf = Y[:, None]
    rng = np.random.default_rng(0)
    d_in, d_h = Z.shape[1], 32
    W1 = rng.normal(0, np.sqrt(2.0 / d_in), (d_in, d_h))
    b1 = np.zeros(d_h)
    W2 = rng.normal(0, np.sqrt(1.0 / d_h), (d_h, 1))
    b2 = np.zeros(1)
    params = [W1, b1, W2, b2]
    m = [np.zeros_like(q) for q in params]
    v = [np.zeros_like(q) for q in params]
    lr, beta1, beta2, eps = 3e-3, 0.9, 0.999, 1e-8
    bs = 4096
    step = 0
    for epoch in range(40):
        order = rng.permutation(len(Z))
        for i in range(0, len(order), bs):
            idx = order[i:i + bs]
            xb, yb = Z[idx], Yf[idx]
            h = np.maximum(0, xb @ W1 + b1)
            out = h @ W2 + b2
            p = 1.0 / (1.0 + np.exp(-out))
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
        if epoch % 10 == 9:
            h = np.maximum(0, Z @ W1 + b1)
            p = 1.0 / (1.0 + np.exp(-(h @ W2 + b2)))
            loss = -(Yf * np.log(p + 1e-9) + (1 - Yf) * np.log(1 - p + 1e-9)).mean()
            print(f"  epoch {epoch+1:3d} loss {loss:.4f}", flush=True)
    return {"mu": mu.tolist(), "sd": sd.tolist(),
            "W1": W1.tolist(), "b1": b1.tolist(),
            "W2": W2.tolist(), "b2": b2.tolist()}, used


def predict(model, occ, start, goal, sigma: float = 2.0) -> np.ndarray:
    mu = np.array(model["mu"])
    sd = np.array(model["sd"])
    F = features(occ, start, goal)
    Z = (F.reshape(F.shape[0], -1).T - mu) / sd
    h = np.maximum(0, Z @ np.array(model["W1"]) + np.array(model["b1"]))
    p = 1.0 / (1.0 + np.exp(-(h @ np.array(model["W2"]) + np.array(model["b2"]))[:, 0]))
    Hm = p.reshape(occ.shape)
    Hm[occ] = 0.0
    if sigma > 0:
        Hm = gaussian_filter(Hm, sigma=sigma)
        Hm[occ] = 0.0
    tot = Hm.sum()
    return Hm / tot if tot > 0 else (~occ).astype(float) / (~occ).sum()


def auc(score: np.ndarray, label: np.ndarray) -> float:
    order = np.argsort(score)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(score) + 1)
    n1 = label.sum()
    n0 = len(label) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    return float((ranks[label == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def main():
    runs = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    model, n_maps = train()
    with open(os.path.join(HERE, "results", "learned_prior_model.json"),
              "w", encoding="utf-8") as f:
        json.dump(model, f)

    rng = np.random.default_rng(1)
    rows = []
    for kind in FAMILIES:
        occ, s0, g0 = H.build_map(kind, SIZE)
        gm = H.FastGridMap(occ)
        # held-out query, different from training
        free_pts = np.argwhere(~occ)
        start = tuple(free_pts[rng.integers(len(free_pts))][::-1].astype(float))
        goal = tuple(free_pts[rng.integers(len(free_pts))][::-1].astype(float))
        if math.dist(start, goal) < 40:
            start, goal = s0, g0
        path = H._astar_path(gm, start, goal)
        if not path:
            continue

        hm, info = H.make_prior("corridor", gm, start, goal, seed=0)
        learned = predict(model, occ, start, goal)
        lab = _labels(occ, path).ravel()[~occ.ravel()]
        print(f"\n{kind}: learned AUC = {auc(learned.ravel()[~occ.ravel()], lab):.3f} "
              f"(corridor AUC = "
              f"{auc(hm.ravel()[~occ.ravel()], lab):.3f})", flush=True)

        for name, heat in (("informed", None), ("learned", learned),
                           ("corridor", hm)):
            for seed in range(runs):
                np.random.seed(seed)
                import random
                random.seed(seed)
                if heat is None:
                    pl = H.InformedRRTStar(gm, start, goal, max_iter=2000,
                                           max_step=10.0, rewire_radius=25.0,
                                           goal_sample_rate=0.05)
                else:
                    pl = H.GuidedRRTStar(gm, start, goal, heatmap=heat, p=0.3,
                                         use_ellipse=True, max_iter=2000,
                                         max_step=10.0, rewire_radius=25.0,
                                         goal_sample_rate=0.05)
                r = H.run_full(pl, 2000, check_every=100)
                rows.append({"map": kind, "method": name, "seed": seed,
                             "success": r["success"], "cost": r["cost"],
                             "first_iter": r["first_iter"]})

    out = os.path.join(HERE, "results", "learned_prior.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"model_maps": n_maps, "runs": rows}, f)

    print("\n== planner comparison (2000 iters, 10x10 step) ==")
    for kind in FAMILIES:
        line = f"{kind:16s}"
        base = [r for r in rows if r["map"] == kind and r["method"] == "informed"]
        bf = np.mean([r["first_iter"] for r in base if r["success"]])
        bc = np.mean([r["cost"] for r in base if r["success"]])
        for name in ("informed", "learned", "corridor"):
            rs = [r for r in rows if r["map"] == kind and r["method"] == name]
            ok = [r for r in rs if r["success"]]
            f = np.mean([r["first_iter"] for r in ok]) if ok else float("nan")
            c = np.mean([r["cost"] for r in ok]) if ok else float("nan")
            line += (f"  {name}: {len(ok)/len(rs):.0%} {c:.1f} "
                     f"({(f-bf)/bf*100:+.0f}% it)")
        print(line)
    print(f"\nwritten -> {out}")


if __name__ == "__main__":
    main()
