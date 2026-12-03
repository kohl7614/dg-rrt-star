"""Does the conclusion depend on how we measure a path?

Every result in this project scores a path by its Euclidean length in joint
space after shortcutting.  A reviewer's objection: shortcutting compresses that
metric, so if a different metric were used the ranking could flip.

This script re-runs the four 7-DOF arms and scores each final path four ways:

  length      sum of Euclidean segments (the metric used everywhere else)
  smooth      mean squared joint-space acceleration along an arclength-resampled
              path -- low values are easier to execute
  duration    time-optimal duration under per-joint velocity limits, i.e.
              sum over segments of max_j |dq_j| / v_max,j
  clearance   minimum distance from the arm to the environment along the path
              (larger is safer; capped at CLEAR_CAP)

If the arms rank differently under these metrics, the paper's conclusion is
metric-dependent and must say so.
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
import pybullet as p

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from problem import Arm7Problem                            # noqa: E402
from planners7d import RRTConnect, RRTStar, InformedRRTStar, shortcut_path  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SCENES = ("sparse_a", "sparse_b", "cluttered_a", "cluttered_b", "wall_a", "wall_b")
ARMS = ("classical_light", "classical_heavy", "informed", "tube")
MAX_STEP = 0.8
REWIRE = 1.5
TUBE = 1.2
ITERS = 4000
CLEAR_CAP = 0.30
N_CLEAR_SAMPLES = 10
N_SMOOTH = 60


def resample(Q: np.ndarray, n: int) -> np.ndarray:
    seg = np.linalg.norm(np.diff(Q, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    if s[-1] <= 1e-9:
        return np.repeat(Q[:1], n, axis=0)
    t = np.linspace(0, s[-1], n)
    out = np.empty((n, Q.shape[1]))
    for d in range(Q.shape[1]):
        out[:, d] = np.interp(t, s, Q[:, d])
    return out


def path_metrics(prob, path) -> dict:
    Q = np.asarray(path, float)
    if len(Q) < 2:
        return {}
    seg = np.linalg.norm(np.diff(Q, axis=0), axis=1)
    length = float(seg.sum())

    R = resample(Q, N_SMOOTH)
    acc = np.diff(R, n=2, axis=0)
    smooth = float(np.mean(np.sum(acc ** 2, axis=1)))

    vmax = prob.vmax
    dq = np.abs(np.diff(Q, axis=0))
    per_seg = np.max(dq / vmax[None, :], axis=1)
    duration = float((seg.sum() and per_seg.sum()))

    idx = np.unique(np.linspace(0, len(Q) - 1, N_CLEAR_SAMPLES).astype(int))
    clear = CLEAR_CAP
    for k in idx:
        for j in range(prob.dim):
            p.resetJointState(prob.robot, j, float(Q[k, j]))
        p.performCollisionDetection()
        for obs in prob.obstacles:
            for c in p.getClosestPoints(prob.robot, obs, distance=CLEAR_CAP):
                clear = min(clear, c[8])
    return {"length": length, "smooth": smooth, "duration": duration,
            "clearance": float(clear)}


def run_one(args):
    scene, arm, seed = args
    prob = Arm7Problem(scene)
    try:
        random.seed(seed)
        np.random.seed(seed)
        if arm == "classical_light":
            random.seed(seed)
            np.random.seed(seed)
            path, _, _ = RRTConnect(prob, max_iter=1500, max_step=MAX_STEP).plan()
            short = shortcut_path(prob, path, tries=150) if path else None
        elif arm == "classical_heavy":
            best, bc = None, float("inf")
            for k in range(5):
                random.seed(seed * 100 + k)
                np.random.seed(seed * 100 + k)
                q, _, _ = RRTConnect(prob, max_iter=1500, max_step=MAX_STEP).plan()
                if q and prob.path_cost(q) < bc:
                    best, bc = q, prob.path_cost(q)
            short = shortcut_path(prob, best, tries=400) if best else None
        elif arm == "informed":
            pl = InformedRRTStar(prob, max_iter=ITERS, max_step=MAX_STEP,
                                 rewire_radius=REWIRE)
            path, _, _ = pl.plan()
            short = shortcut_path(prob, path, tries=150) if path else None
        else:
            random.seed(seed)
            np.random.seed(seed)
            prior, _, _ = RRTConnect(prob, max_iter=1500, max_step=MAX_STEP).plan()
            if prior is None:
                return None
            pl = RRTStar(prob, max_iter=ITERS, max_step=MAX_STEP,
                         rewire_radius=REWIRE, seed_path=prior, tube=TUBE)
            path, _, _ = pl.plan()
            short = shortcut_path(prob, path, tries=150) if path else None
        if short is None:
            return {"scene": scene, "arm": arm, "seed": seed, "success": False}
        m = path_metrics(prob, short)
        m.update({"scene": scene, "arm": arm, "seed": seed, "success": True})
        return m
    finally:
        prob.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    cells = [(s, a, seed) for s in SCENES for a in ARMS
             for seed in range(args.seeds)]
    rows, t0 = [], time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(run_one, c): c for c in cells}
        for i, f in enumerate(as_completed(futs), 1):
            r = f.result()
            if r is not None:
                rows.append(r)
            if i % 40 == 0 or i == len(cells):
                print(f"  {i}/{len(cells)}  {time.time()-t0:.0f}s", flush=True)

    out = os.path.join(HERE, "results7d", "path_metrics.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(rows, f)
    print(f"\nwritten -> {out}\n")

    print(f"{'arm':18s} {'succ':>5s} {'length':>8s} {'smooth':>9s} "
          f"{'duration':>9s} {'clear':>7s}")
    for arm in ARMS:
        rs = [r for r in rows if r["arm"] == arm and r["success"]]
        if not rs:
            continue
        print(f"{arm:18s} {len(rs)/max(1,sum(1 for r in rows if r['arm']==arm)):5.0%} "
              f"{np.mean([r['length'] for r in rs]):8.2f} "
              f"{np.mean([r['smooth'] for r in rs]):9.4f} "
              f"{np.mean([r['duration'] for r in rs]):9.2f} "
              f"{np.mean([r['clearance'] for r in rs]):7.3f}")


if __name__ == "__main__":
    main()
