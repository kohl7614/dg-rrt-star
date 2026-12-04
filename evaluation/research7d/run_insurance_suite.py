"""Insurance experiment on the screened hard-scene suite (parallel version).

Arms (same seeds per scene):
  classical          RRT-Connect x5 + shortcut
  cheap_prior+tube   single cheap RRT-Connect prior + tube 4k
  exp_prior+tube     prior from an escalated search, built once per scene

The escalated prior is the insurance premium: bought once offline, reused across
seeds.  Its build time is reported and also amortised over the replans.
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import problem as P                                        # noqa: E402
from problem import Arm7Problem                            # noqa: E402
from planners7d import RRTConnect, RRTStar, shortcut_path  # noqa: E402

HARD = ("cluttered_b", "cluttered_e", "cluttered_g",
        "cluttered_q", "cluttered_u", "cluttered_v")
MAX_STEP = 0.8
REWIRE = 1.5
TUBE_RADIUS = 1.2
ITERS = 4000
SHORTCUT = 150


def escalated_prior(prob):
    t0 = time.perf_counter()
    best, bc = None, float("inf")
    for budget in (1500, 6000, 20000):
        for seed in range(8):
            random.seed(seed)
            np.random.seed(seed)
            path, _, _ = RRTConnect(prob, max_iter=budget, max_step=MAX_STEP).plan()
            if not path:
                continue
            short = shortcut_path(prob, path, tries=400)
            c = prob.path_cost(short)
            if c < bc:
                best, bc = short, c
            break
        if best is not None:
            break
    if best is None:
        for seed in range(3):
            random.seed(100 + seed)
            np.random.seed(100 + seed)
            pl = RRTStar(prob, max_iter=12000, max_step=MAX_STEP,
                         rewire_radius=REWIRE)
            path, _, _ = pl.plan()
            if not path:
                continue
            short = shortcut_path(prob, path, tries=400)
            c = prob.path_cost(short)
            if c < bc:
                best, bc = short, c
            break
    return best, (time.perf_counter() - t0) * 1000.0


def build_prior(scene):
    prob = Arm7Problem(scene)
    try:
        prior, ms = escalated_prior(prob)
        return scene, {
            "path": [q.tolist() for q in prior] if prior else None,
            "cost": prob.path_cost(prior) if prior else None,
            "build_ms": ms,
        }
    finally:
        prob.close()


def run_cell(args):
    scene, seed, prior = args
    prob = Arm7Problem(scene)
    try:
        out = {"scenario": scene, "seed": seed}

        t0 = time.perf_counter()
        best, bc = None, float("inf")
        for k in range(5):
            random.seed(seed * 100 + k)
            np.random.seed(seed * 100 + k)
            path, _, _ = RRTConnect(prob, max_iter=1500, max_step=MAX_STEP).plan()
            if not path:
                continue
            c = prob.path_cost(path)
            if c < bc:
                best, bc = path, c
        if best is not None:
            short = shortcut_path(prob, best, tries=SHORTCUT)
            out["classical"] = {"success": True, "cost": prob.path_cost(short),
                                "ms": (time.perf_counter() - t0) * 1000.0}
        else:
            out["classical"] = {"success": False, "cost": None,
                                "ms": (time.perf_counter() - t0) * 1000.0}

        random.seed(seed)
        np.random.seed(seed)
        cp, _, _ = RRTConnect(prob, max_iter=1500, max_step=MAX_STEP).plan()
        t0 = time.perf_counter()
        res = None
        if cp is not None:
            random.seed(seed)
            np.random.seed(seed)
            pl = RRTStar(prob, max_iter=ITERS, max_step=MAX_STEP,
                         rewire_radius=REWIRE, seed_path=cp, tube=TUBE_RADIUS)
            path, _, _ = pl.plan()
            if path:
                res = shortcut_path(prob, path, tries=SHORTCUT)
        out["cheap"] = {"success": res is not None,
                        "cost": prob.path_cost(res) if res else None,
                        "ms": (time.perf_counter() - t0) * 1000.0,
                        "prior_exists": cp is not None}

        t0 = time.perf_counter()
        res = None
        if prior is not None:
            ep = [np.asarray(q, float) for q in prior]
            random.seed(seed)
            np.random.seed(seed)
            pl = RRTStar(prob, max_iter=ITERS, max_step=MAX_STEP,
                         rewire_radius=REWIRE, seed_path=ep, tube=TUBE_RADIUS)
            path, _, _ = pl.plan()
            if path:
                res = shortcut_path(prob, path, tries=SHORTCUT)
        out["exp"] = {"success": res is not None,
                      "cost": prob.path_cost(res) if res else None,
                      "ms": (time.perf_counter() - t0) * 1000.0,
                      "prior_exists": prior is not None}
        return out
    finally:
        prob.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=30)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--scenes", default=",".join(HARD))
    args = ap.parse_args()
    scenes = [s.strip() for s in args.scenes.split(",") if s.strip()]

    print("building escalated priors ...", flush=True)
    priors, t0 = {}, time.time()
    with ProcessPoolExecutor(max_workers=min(6, len(scenes))) as pool:
        for scene, info in pool.map(build_prior, scenes):
            priors[scene] = info
            print(f"  {scene:14s} {'ok' if info['path'] else 'NO PRIOR'} "
                  f"cost={(info['cost'] or float('nan')):.2f} "
                  f"build={info['build_ms']/1000:.1f}s", flush=True)
    print(f"priors in {time.time()-t0:.0f}s", flush=True)

    cells = [(s, seed, priors[s]["path"]) for s in scenes for seed in range(args.runs)]
    rows, t0 = [], time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(run_cell, c): c for c in cells}
        for i, f in enumerate(as_completed(futs), 1):
            rows.append(f.result())
            if i % 20 == 0 or i == len(cells):
                print(f"  {i}/{len(cells)}  {time.time()-t0:.0f}s", flush=True)

    out_path = os.path.join(HERE := os.path.dirname(os.path.abspath(__file__)),
                            "results7d", "insurance_suite.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"priors": priors, "runs": rows}, f)
    print(f"\nwritten -> {out_path}")

    for sc in scenes:
        sub = [r for r in rows if r["scenario"] == sc]
        line = [f"{sc:14s}"]
        for arm in ("classical", "cheap", "exp"):
            ok = [r[arm] for r in sub if r[arm]["success"]]
            c = np.mean([r["cost"] for r in ok]) if ok else float("nan")
            line.append(f"{arm}={len(ok)/len(sub):5.0%}/{c:6.2f}")
        print("  ".join(line))


if __name__ == "__main__":
    main()
