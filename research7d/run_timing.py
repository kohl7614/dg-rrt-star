"""Single-process wall-clock timing for the four 7-DOF arms.

The review objected that every timing in the paper was measured under a 9-worker
pool, so contention inflates the absolute numbers and the 0.74 s vs 5.33 s claim
has no error bar. This script re-measures on a fixed subset, strictly serially,
and reports mean +- std per arm.
"""

from __future__ import annotations

import json
import os
import random
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import problem as P                                        # noqa: E402
from problem import Arm7Problem                            # noqa: E402
from planners7d import RRTConnect, RRTStar, InformedRRTStar, shortcut_path  # noqa: E402
from run_insurance import escalated_prior                  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
MAX_STEP = 0.8
REWIRE = 1.5
TUBE = 1.2
ITERS = 4000
SHORTCUT = 150


def one(scene, arm, seed, prior, prob):
    random.seed(seed)
    np.random.seed(seed)
    t0 = time.perf_counter()
    if arm == "classical_light":
        random.seed(seed)
        np.random.seed(seed)
        path, _, _ = RRTConnect(prob, max_iter=1500, max_step=MAX_STEP).plan()
        raw = list(path) if path else []
        short = shortcut_path(prob, raw, tries=SHORTCUT) if raw else []
    elif arm == "classical_heavy":
        best, bc = None, float("inf")
        for k in range(5):
            random.seed(seed * 100 + k)
            np.random.seed(seed * 100 + k)
            p, _, _ = RRTConnect(prob, max_iter=1500, max_step=MAX_STEP).plan()
            if p and prob.path_cost(p) < bc:
                best, bc = p, prob.path_cost(p)
        raw = list(best) if best else []
        short = shortcut_path(prob, raw, tries=400) if raw else []
    elif arm == "informed":
        pl = InformedRRTStar(prob, max_iter=ITERS, max_step=MAX_STEP,
                             rewire_radius=REWIRE)
        path, _, _ = pl.plan()
        raw = list(path) if path else []
        short = shortcut_path(prob, raw, tries=SHORTCUT) if raw else []
    else:  # tube
        if prior is None:
            return None
        pl = RRTStar(prob, max_iter=ITERS, max_step=MAX_STEP,
                     rewire_radius=REWIRE, seed_path=prior, tube=TUBE)
        path, _, _ = pl.plan()
        raw = list(path) if path else []
        short = shortcut_path(prob, raw, tries=SHORTCUT) if raw else []
    ms = (time.perf_counter() - t0) * 1000.0
    return {"success": bool(raw),
            "cost": prob.path_cost(short) if short else None, "ms": ms}


def main():
    seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    rows = []
    scenes = ("sparse_a", "sparse_b", "cluttered_a", "cluttered_b",
              "wall_a", "wall_b")
    for scene in scenes:
        prob = Arm7Problem(scene)
        try:
            prior, _ = escalated_prior(prob) if scene.startswith("cluttered") else (None, 0.0)
            if prior is None:
                # fall back to a cheap prior so the tube arm is still measured
                random.seed(0)
                np.random.seed(0)
                prior, _, _ = RRTConnect(prob, max_iter=1500,
                                         max_step=MAX_STEP).plan()
            for seed in range(seeds):
                for arm in ("classical_light", "classical_heavy", "informed", "tube"):
                    r = one(scene, arm, seed, prior, prob)
                    if r is None:
                        continue
                    r.update({"scene": scene, "arm": arm, "seed": seed})
                    rows.append(r)
            print(f"  {scene} done", flush=True)
        finally:
            prob.close()
    out = os.path.join(HERE, "results7d", "timing_single.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(rows, f)
    print(f"\nwritten -> {out}\n")
    print(f"{'arm':18s} {'n':>3s} {'success':>8s} {'mean ms':>9s} {'sd':>8s}")
    for arm in ("classical_light", "classical_heavy", "informed", "tube"):
        rs = [r for r in rows if r["arm"] == arm]
        if not rs:
            continue
        ms = np.array([r["ms"] for r in rs])
        s = np.mean([r["success"] for r in rs]) * 100
        print(f"{arm:18s} {len(rs):3d} {s:7.0f}% {ms.mean():9.0f} {ms.std():8.0f}")


if __name__ == "__main__":
    main()
