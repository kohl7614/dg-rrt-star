"""Forward validation of the boundary condition registered in PREREGISTRATION.md.

Eight fresh cluttered scenes (generator seeds 23-30, never used in the induction
set) are evaluated with two arms and the registered predictions are checked
mechanically:

  P1a  p_c <= 0.20  =>  delta >= +50 pp
  P1b  p_c >= 0.80  =>  delta <= +10 pp
  P2   cost change on common successes >= -5%   (prior not better than classical)
  P3   hard scenes have median build >= 20 s, and unsolvable scenes only appear there
  P4   Spearman(delta, p_c) < 0

Nothing is dropped silently: scenes whose prior cannot be built in 60 s are
reported separately and counted against the prediction they belong to.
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
from problem import Arm7Problem                            # noqa: E402
from planners7d import RRTConnect, RRTStar, shortcut_path  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SCENES = tuple(f"cluttered_x{i}" for i in range(1, 9))
MAX_STEP = 0.8
REWIRE = 1.5
TUBE = 1.2
ITERS = 4000
SHORTCUT = 150
BUILD_CAP_S = 60.0


def classical(prob, seed):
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
    return shortcut_path(prob, best, tries=SHORTCUT) if best is not None else None


def build_prior(prob, cap_s=BUILD_CAP_S):
    t0 = time.perf_counter()
    best, bc = None, float("inf")
    for budget in (1500, 6000, 20000):
        for seed in range(8):
            if time.perf_counter() - t0 > cap_s:
                break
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
    return best, (time.perf_counter() - t0)


def run_cell(args):
    scene, seed, prior = args
    prob = Arm7Problem(scene)
    try:
        c = classical(prob, seed)
        pth = None
        if prior is not None:
            ep = [np.asarray(q, float) for q in prior]
            random.seed(seed)
            np.random.seed(seed)
            pl = RRTStar(prob, max_iter=ITERS, max_step=MAX_STEP,
                         rewire_radius=REWIRE, seed_path=ep, tube=TUBE)
            path, _, _ = pl.plan()
            if path:
                pth = shortcut_path(prob, path, tries=SHORTCUT)
        return {"scene": scene, "seed": seed,
                "classical": {"success": c is not None,
                              "cost": prob.path_cost(c) if c else None},
                "prior": {"success": pth is not None,
                          "cost": prob.path_cost(pth) if pth else None}}
    finally:
        prob.close()


def build_one(scene):
    prob = Arm7Problem(scene)
    try:
        prior, secs = build_prior(prob)
        return scene, {"path": [q.tolist() for q in prior] if prior else None,
                       "cost": prob.path_cost(prior) if prior else None,
                       "build_s": secs}
    finally:
        prob.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=30)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    print("building escalated priors (cap 60 s each) ...", flush=True)
    priors, t0 = {}, time.time()
    with ProcessPoolExecutor(max_workers=4) as pool:
        for scene, info in pool.map(build_one, SCENES):
            priors[scene] = info
            print(f"  {scene:14s} {'built' if info['path'] else 'NO PRIOR'} "
                  f"cost={(info['cost'] or float('nan')):.2f} "
                  f"{info['build_s']:.1f}s", flush=True)
    print(f"priors in {time.time()-t0:.0f}s", flush=True)

    cells = [(s, seed, priors[s]["path"]) for s in SCENES
             for seed in range(args.runs)]
    rows, t0 = [], time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(run_cell, c): c for c in cells}
        for i, f in enumerate(as_completed(futs), 1):
            rows.append(f.result())
            if i % 40 == 0 or i == len(cells):
                print(f"  {i}/{len(cells)}  {time.time()-t0:.0f}s", flush=True)

    out = os.path.join(HERE, "results7d", "forward_validation.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"priors": priors, "runs": rows}, f)
    print(f"\nwritten -> {out}\n")

    # ---------------- registered analysis -----------------------------
    from scipy.stats import spearmanr
    per = []
    for s in SCENES:
        sub = [r for r in rows if r["scene"] == s]
        pc = np.mean([r["classical"]["success"] for r in sub])
        pp = np.mean([r["prior"]["success"] for r in sub])
        common = [(r["classical"]["cost"], r["prior"]["cost"]) for r in sub
                  if r["classical"]["success"] and r["prior"]["success"]
                  and r["classical"]["cost"] and r["prior"]["cost"]]
        dcost = (np.mean([a for _, a in common]) /
                 np.mean([b for b, _ in common]) - 1) * 100 if common else float("nan")
        per.append({"scene": s, "pc": pc, "pp": pp, "delta": (pp - pc) * 100,
                    "dcost": dcost, "n_common": len(common),
                    "build_s": priors[s]["build_s"],
                    "prior_ok": priors[s]["path"] is not None})
    print(f"{'scene':14s} {'p_c':>6s} {'p_prior':>8s} {'delta':>8s} "
          f"{'dcost':>8s} {'build':>7s}")
    for p in per:
        print(f"{p['scene']:14s} {p['pc']:6.0%} {p['pp']:8.0%} "
              f"{p['delta']:+7.0f}pp {p['dcost']:+7.1f}% {p['build_s']:6.1f}s")

    hard = [p for p in per if p["pc"] <= 0.20]
    easy = [p for p in per if p["pc"] >= 0.80]
    checks = []
    checks.append(("P1a", len(hard) > 0 and all(p["delta"] >= 50 for p in hard),
                   f"{len(hard)} hard scenes, deltas " +
                   ", ".join(f"{p['delta']:+.0f}" for p in hard)))
    checks.append(("P1b", len(easy) > 0 and all(p["delta"] <= 10 for p in easy),
                   f"{len(easy)} easy scenes, deltas " +
                   ", ".join(f"{p['delta']:+.0f}" for p in easy)))
    allc = [p["dcost"] for p in per if np.isfinite(p["dcost"])]
    checks.append(("P2", len(allc) > 0 and min(allc) >= -5,
                   f"min dcost {min(allc):+.1f}%" if allc else "no common successes"))
    hard_build = [p["build_s"] for p in hard]
    unsolved = [p["scene"] for p in per if not p["prior_ok"]]
    checks.append(("P3", (np.median(hard_build) >= 20 if hard_build else False)
                   and all(not p["prior_ok"] for p in hard),
                   f"median hard build {np.median(hard_build) if hard_build else float('nan'):.1f}s, "
                   f"unsolvable: {unsolved}"))
    rho, pval = spearmanr([p["pc"] for p in per], [p["delta"] for p in per])
    checks.append(("P4", rho < 0, f"spearman rho={rho:+.2f} (p={pval:.3f})"))

    print("\nregistered predictions:")
    for name, ok, note in checks:
        print(f"  {name}: {'PASS' if ok else 'FAIL'}   {note}")


if __name__ == "__main__":
    main()
