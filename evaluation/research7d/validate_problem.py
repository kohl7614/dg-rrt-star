"""Sanity-check the 7-DOF problem before any planning happens.

Checks, for every scenario:
  * start and goal are collision free;
  * the straight line between them is *not* collision free (i.e. the problem is
    not trivial);
  * obstacle inflation does not swallow the start/goal configurations;
  * how long a state check takes, and what budget a planner run needs.
"""

import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from problem import Arm7Problem  # noqa: E402


def main():
    for name in ("sparse", "cluttered", "wall"):
        prob = Arm7Problem(name)
        ok_s = prob.is_valid(prob.start)
        ok_g = prob.is_valid(prob.goal)
        straight = prob.is_valid_edge(prob.start, prob.goal)
        cmin = prob.distance(prob.start, prob.goal)
        ees = prob.end_effector(prob.start)
        eeg = prob.end_effector(prob.goal)

        # timing
        t0 = time.perf_counter()
        n = 200
        for _ in range(n):
            prob.is_valid(prob.start)
        dt = (time.perf_counter() - t0) / n

        print(f"\n== {name}")
        print(f"  start valid = {ok_s}   goal valid = {ok_g}")
        print(f"  straight line free = {straight}  (must be False for a real task)")
        print(f"  |q_start - q_goal| = {cmin:.3f} rad")
        print(f"  EE start = {np.round(ees, 3)}   EE goal = {np.round(eeg, 3)}"
              f"   |dEE| = {np.linalg.norm(eeg - ees):.3f} m")
        print(f"  state check = {dt*1e6:.0f} us")
        cnt = prob.state_checks
        t0 = time.perf_counter()
        for _ in range(20):
            prob.is_valid_edge(prob.start, prob.goal)
        dt_edge = (time.perf_counter() - t0) / 20
        print(f"  edge check (start->goal) = {dt_edge*1e3:.2f} ms "
              f"({(prob.state_checks - cnt)//20} states/edge)")
        prob.close()


if __name__ == "__main__":
    main()
