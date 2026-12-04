"""Screen a *subset* of scenarios with the cheap classical pipeline.

Adding scenarios is cheap; screening all of them is not (a hard scene costs ~25 s
because every restart burns its full budget).  This screens only the names given
on the command line and merges the result into ``scenario_screen.json``.
"""

from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import problem as P                                        # noqa: E402
from problem import Arm7Problem                            # noqa: E402
from screen_scenarios import screen                        # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results7d", "scenario_screen.json")


def main(names):
    with open(OUT, encoding="utf-8") as f:
        data = json.load(f)
    t0 = time.time()
    for name in names:
        rows = [screen(name, seed) for seed in range(12)]
        ok = [r for r in rows if r[2]]
        costs = [r[3] for r in ok]
        data[name] = {"success": len(ok) / len(rows),
                      "cost": float(np.mean(costs)) if costs else None}
        print(f"{name:16s} success={data[name]['success']:5.0%}  "
              f"cost={(data[name]['cost'] or float('nan')):6.2f}", flush=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    print(f"\nscreened {len(names)} in {time.time()-t0:.0f}s -> {OUT}")


if __name__ == "__main__":
    main(sys.argv[1:])
