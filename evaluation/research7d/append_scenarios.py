"""Append start/goal pairs for scenarios that are declared in ``problem.SCENARIOS``
but missing from ``scenarios.json``.

Regenerating the whole file is slow and would rewrite pairs that every existing
result depends on, so only the missing keys are added.
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import problem as P                       # noqa: E402
from make_scenarios import pick           # noqa: E402
from problem import Arm7Problem           # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
PATH = os.path.join(HERE, "scenarios.json")


def main():
    with open(PATH, encoding="utf-8") as f:
        data = json.load(f)
    missing = [s for s in P.SCENARIOS if s not in data]
    print("missing:", missing)
    for name in missing:
        prob = Arm7Problem(name)
        try:
            res = pick(prob, name, seed=0)
            if res is None:
                print(f"  {name}: NO feasible pair")
                continue
            dee, qa, qb, ea, eb = res
            data[name] = {"start": qa.tolist(), "goal": qb.tolist(),
                          "ee_start": ea.tolist(), "ee_goal": eb.tolist(),
                          "straight_free": False}
            print(f"  {name}: |dEE|={dee:.3f}")
        finally:
            prob.close()
    with open(PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    print("scenarios.json now has:", sorted(data))


if __name__ == "__main__":
    main()
