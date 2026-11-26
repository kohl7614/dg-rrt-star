"""Calibrate the planning budget: one trial per planner per scenario."""

import os
import random
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from problem import Arm7Problem                       # noqa: E402
from planners7d import RRTConnect, RRTStar, InformedRRTStar  # noqa: E402


def main():
    for scen in ("sparse", "cluttered", "wall"):
        prob = Arm7Problem(scen)
        print(f"\n=== {scen}  |q_s-q_g| = {prob.distance(prob.start, prob.goal):.2f}")
        for name, cls, kw in (
            ("RRT-Connect", RRTConnect, dict(max_iter=800, max_step=0.6)),
            ("RRT*", RRTStar, dict(max_iter=1500, max_step=0.6, rewire_radius=1.2)),
            ("Informed RRT*", InformedRRTStar, dict(max_iter=1500, max_step=0.6,
                                                    rewire_radius=1.2)),
        ):
            random.seed(0)
            np.random.seed(0)
            prob.state_checks = 0
            planner = cls(prob, **kw)
            t0 = time.perf_counter()
            path, _, stats = planner.plan()
            dt = time.perf_counter() - t0
            cost = prob.path_cost(path) if path else float("nan")
            print(f"  {name:15s} success={path is not None!s:5s} "
                  f"cost={cost:7.2f} time={dt*1000:7.0f} ms "
                  f"states={prob.state_checks:6d} edges={stats.edge_checks:6d} "
                  f"nodes={stats.nodes:5d}")
        prob.close()


if __name__ == "__main__":
    main()
