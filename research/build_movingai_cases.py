"""Build a MovingAI test set: crop 100x100 windows from public maze maps and keep
only the *solvable* ones.

MovingAI's 512x512 mazes are far harder than the hand-made maps used earlier:
with a 2000-iteration budget the tree barely grows, and even at 8000 iterations
only a minority of random start/goal pairs are solvable.  Screening first is the
same discipline applied to the 7-DOF hard-scene suite: a case that no planner can
solve carries no signal, and a case that is trivially solvable carries no
difficulty either.

Parameters are chosen from the corridor width (max_step roughly one corridor,
rewire radius ~2.5x that), because the whole point of the benchmark is that the
geometry differs from our own maps.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from movingai import load_cases          # noqa: E402
import harness as H                       # noqa: E402

DATA = os.path.join(os.path.dirname(HERE), "data", "movingai")
OUT = os.path.join(HERE, "results", "movingai_cases.json")

# width -> (max_step, rewire_radius, iterations)
WIDTH_PARAMS = {
    4: (6.0, 15.0, 8000),
    8: (10.0, 20.0, 6000),
}


def screen(case, max_step, rewire, iters, seed=0):
    gm = H.FastGridMap(case["grid"])
    random.seed(seed)
    np.random.seed(seed)
    t0 = time.perf_counter()
    r = H.run_full(H.InformedRRTStar(gm, case["start"], case["goal"],
                                     max_iter=iters, max_step=max_step,
                                     rewire_radius=rewire,
                                     goal_sample_rate=0.05), iters,
                   check_every=iters)
    return r["success"], r["cost"], time.perf_counter() - t0, r["first_iter"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--widths", default="8")
    ap.add_argument("--maps-per-width", type=int, default=3)
    ap.add_argument("--target", type=int, default=8)
    args = ap.parse_args()

    kept = []
    for w in [int(x) for x in args.widths.split(",")]:
        max_step, rewire, iters = WIDTH_PARAMS[w]
        for m in range(args.maps_per_width):
            mp = os.path.join(DATA, "maze", f"maze512-{w}-{m}.map")
            sp = os.path.join(DATA, "maze_scen", f"maze512-{w}-{m}.map.scen")
            if not (os.path.exists(mp) and os.path.exists(sp)):
                continue
            cases = load_cases(mp, sp, n=12, size=100, seed=m)
            print(f"\nmaze512-{w}-{m}: {len(cases)} candidate crops", flush=True)
            for c in cases:
                ok, cost, dt, first = screen(c, max_step, rewire, iters)
                print(f"  {c['name']:24s} solvable={ok!s:5s} "
                      f"cost={cost if cost else float('nan'):7.1f} "
                      f"first={first} {dt:5.2f}s", flush=True)
                if ok and cost is not None:
                    c.update({"max_step": max_step, "rewire": rewire,
                              "iters": iters, "width": w,
                              "screen_cost": cost})
                    kept.append(c)
                    if len(kept) >= args.target:
                        break
            if len(kept) >= args.target:
                break
        if len(kept) >= args.target:
            break

    for c in kept:
        c["grid"] = c["grid"].astype(np.uint8).tolist()   # JSON-friendly
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(kept, f)
    print(f"\nkept {len(kept)} solvable cases -> {OUT}")


if __name__ == "__main__":
    main()
