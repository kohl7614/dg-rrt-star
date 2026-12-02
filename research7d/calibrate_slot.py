"""Find a *feasible but hard* bin/slot geometry.

Why the first four designs failed
---------------------------------
The iiwa's last link is 0.126 m, so the end effector can only reach ~0.10 m
below the lid.  The earlier designs asked the wrist to reach the *floor* of a
0.24 m deep box, which is geometrically impossible for this arm -- that is why
every opening size gave exactly zero reachable "inside" configurations.

This sweep therefore
  * varies the box depth and the opening size,
  * puts the target region *just below the lid* (lid_z - 0.05 +- 0.05),
  * and reports, for each combination, how many valid configurations land there.

The deepest/hardest combination that still has a usable number of target
configurations is the one worth turning into a scenario.
"""

from __future__ import annotations

import itertools
import os
import sys

import numpy as np
import pybullet as p
import pybullet_data

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import problem as P  # noqa: E402

N_SAMPLES = 3000
CX = 0.72


def build_world(height: float, opening: float):
    cid = p.connect(p.DIRECT)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0, 0, -9.81)
    p.loadURDF("plane.urdf")
    robot = p.loadURDF("kuka_iiwa/model.urdf", [0, 0, 0], useFixedBase=True,
                       flags=p.URDF_USE_SELF_COLLISION)
    cz = 0.40
    half, wall = 0.17, 0.02
    zl = cz + height / 2
    boxes = [
        ([CX + half, 0.0, cz], [wall, half, height / 2]),
        ([CX - half, 0.0, cz], [wall, half, height / 2]),
        ([CX, half, cz], [half, wall, height / 2]),
        ([CX, -half, cz], [half, wall, height / 2]),
        ([CX, 0.0, cz - height / 2], [half, half, wall]),
    ]
    g = opening / 2.0
    boxes += [
        ([CX + (g + half) / 2, 0.0, zl], [(half - g) / 2, half, 0.012]),
        ([CX - (g + half) / 2, 0.0, zl], [(half - g) / 2, half, 0.012]),
        ([CX, (g + half) / 2, zl], [g, (half - g) / 2, 0.012]),
        ([CX, -(g + half) / 2, zl], [g, (half - g) / 2, 0.012]),
    ]
    obs = []
    for pos, hf in boxes:
        col = p.createCollisionShape(p.GEOM_BOX,
                                     halfExtents=[h + P.MARGIN for h in hf])
        obs.append(p.createMultiBody(0, col, basePosition=pos))
    return cid, robot, zl, obs


def count_reachable(robot, zl, n=N_SAMPLES, seed=0):
    rng = np.random.default_rng(seed)
    lo = np.array([p.getJointInfo(robot, j)[8] for j in range(7)])
    hi = np.array([p.getJointInfo(robot, j)[9] for j in range(7)])
    valid = target = above = 0
    for _ in range(n):
        q = lo + (hi - lo) * rng.random(7)
        for j in range(7):
            p.resetJointState(robot, j, float(q[j]))
        p.performCollisionDetection()
        if p.getContactPoints(bodyA=robot):
            continue
        valid += 1
        e = np.asarray(p.getLinkStates(robot, [6])[0][0])
        if abs(e[0] - CX) < 0.09 and abs(e[1]) < 0.09 and abs(e[2] - (zl - 0.05)) < 0.05:
            target += 1
        if e[2] > zl + 0.15 and abs(e[0] - CX) < 0.20:
            above += 1
    return valid / n, target, above


def main():
    print(f"{'height':>7s} {'opening':>8s} {'valid%':>7s} {'target':>7s} {'above':>6s}")
    best = None
    for height, opening in itertools.product((0.10, 0.14, 0.18, 0.22),
                                             (0.16, 0.20, 0.26, 0.32)):
        cid, robot, zl, _ = build_world(height, opening)
        vf, tgt, abv = count_reachable(robot, zl)
        flag = ""
        if tgt >= 5 and abv >= 5:
            flag = "  <-- usable"
            if best is None or height > best[0]:
                best = (height, opening, tgt, abv)
        print(f"{height:7.2f} {opening:8.2f} {vf:6.1%} {tgt:7d} {abv:6d}{flag}")
        p.disconnect(cid)
    if best:
        print(f"\nhardest usable: height={best[0]} opening={best[1]} "
              f"target_configs={best[2]} above_configs={best[3]}")
    else:
        print("\nno usable combination found")


if __name__ == "__main__":
    main()
