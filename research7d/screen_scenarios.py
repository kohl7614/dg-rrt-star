"""Screen every scenario with the cheap classical pipeline (5 restarts + shortcut).

Serial on purpose: the PyBullet DIRECT client does not survive a naive Windows
spawn, and 9 scenarios x 12 seeds is only a minute of work.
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
from planners7d import RRTConnect, shortcut_path           # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
MAX_STEP = 0.8
SHORTCUT_TRIES = 150


def screen(scen: str, seed: int):
    prob = Arm7Problem(scen)
    try:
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
        if best is None:
            return scen, seed, False, None
        short = shortcut_path(prob, best, tries=SHORTCUT_TRIES)
        return scen, seed, True, prob.path_cost(short)
    finally:
        prob.close()


def main():
    scens = list(P.SCENARIOS)
    res = {}
    t0 = time.time()
    for s in scens:
        rows = [screen(s, seed) for seed in range(12)]
        ok = [r for r in rows if r[2]]
        costs = [r[3] for r in ok]
        res[s] = {"success": len(ok) / len(rows),
                  "cost": float(np.mean(costs)) if costs else None}
        print(f"{s:16s} cheap-classical success={len(ok)/len(rows):5.0%}  "
              f"cost={res[s]['cost'] if res[s]['cost'] else float('nan'):6.2f}",
              flush=True)
    print(f"\nscreened in {time.time()-t0:.0f}s")
    out = os.path.join(HERE, "results7d", "scenario_screen.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"written -> {out}")


if __name__ == "__main__":
    main()
