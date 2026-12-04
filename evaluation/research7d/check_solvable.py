"""Is cluttered_e solvable at all?  (An unsolvable hard scene is useless:
the "prior as insurance" story needs a prior that can actually be built.)

Escalating search: RRT-Connect over growing budgets and seeds, then a long RRT*.
Reports the first success, its cost, and how much compute it took -- that compute
is exactly the "insurance premium" the later experiment has to account for.
"""

from __future__ import annotations

import os
import random
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import problem as P                                    # noqa: E402
from problem import Arm7Problem                        # noqa: E402
from planners7d import RRTConnect, RRTStar, shortcut_path  # noqa: E402

MAX_STEP = 0.8
REWIRE = 1.5


def main(scen="cluttered_e"):
    prob = Arm7Problem(scen)
    print(f"scenario={scen}  |q_s - q_g| = {prob.distance(prob.start, prob.goal):.2f} rad")

    t_all = time.perf_counter()
    found = []
    for budget in (1500, 6000, 20000):
        for seed in range(8):
            random.seed(seed)
            np.random.seed(seed)
            t0 = time.perf_counter()
            path, _, _ = RRTConnect(prob, max_iter=budget, max_step=MAX_STEP).plan()
            dt = time.perf_counter() - t0
            if path:
                short = shortcut_path(prob, path, tries=150)
                found.append(("connect", budget, seed, prob.path_cost(short), dt))
                print(f"  RRT-Connect budget={budget:6d} seed={seed}: "
                      f"SUCCESS cost={found[-1][3]:.2f} t={dt:.1f}s")
                break
            print(f"  RRT-Connect budget={budget:6d} seed={seed}: fail  ({dt:.1f}s)")
        if found:
            break

    if not found:
        for seed in range(3):
            random.seed(100 + seed)
            np.random.seed(100 + seed)
            t0 = time.perf_counter()
            pl = RRTStar(prob, max_iter=12000, max_step=MAX_STEP, rewire_radius=REWIRE)
            path, _, _ = pl.plan()
            dt = time.perf_counter() - t0
            if path:
                short = shortcut_path(prob, path, tries=150)
                found.append(("rrt_star", 12000, seed, prob.path_cost(short), dt))
                print(f"  RRT* 12000 seed={seed}: SUCCESS cost={found[-1][3]:.2f} t={dt:.1f}s")
                break
            print(f"  RRT* 12000 seed={seed}: fail ({dt:.1f}s)")

    print(f"\ntotal search time: {time.perf_counter()-t_all:.0f}s")
    print("VERDICT:", "solvable" if found else "UNSOLVABLE within budget")
    if found:
        kind, budget, seed, cost, dt = found[0]
        print(f"  cheapest known recipe: {kind} budget={budget} seed={seed} "
              f"cost={cost:.2f} time={dt:.1f}s")
    prob.close()


if __name__ == "__main__":
    main()
