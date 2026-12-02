"""Generate a start/goal pair for the narrow-bin scenario, then probe difficulty.

Design (after four failed attempts)
-----------------------------------
* the bin sits beside the robot (x = 0.72); a bin over the base is infeasible
  because its floor intersects the arm's lower links;
* depth 0.14 m and opening 0.20 m, because the iiwa's last link is only 0.126 m
  -- asking the wrist to reach a 0.24 m floor is geometrically impossible;
* the target region is *just inside* the lid, and is searched with a targeted
  rejection loop rather than random pairing (the region is ~0.2% of valid
  configurations, so random pairs never hit it).
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import pybullet as p
import pybullet_data

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import problem as P  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SCEN = "slot_a"
CX, CZ, HEIGHT, OPENING = 0.72, 0.42, 0.14, 0.22
ZL = CZ + HEIGHT / 2


def build_world():
    cid = p.connect(p.DIRECT)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0, 0, -9.81)
    p.loadURDF("plane.urdf")
    robot = p.loadURDF("kuka_iiwa/model.urdf", [0, 0, 0], useFixedBase=True,
                       flags=p.URDF_USE_SELF_COLLISION)
    half, wall = 0.17, 0.02
    boxes = [
        ([CX + half, 0.0, CZ], [wall, half, HEIGHT / 2]),
        ([CX - half, 0.0, CZ], [wall, half, HEIGHT / 2]),
        ([CX, half, CZ], [half, wall, HEIGHT / 2]),
        ([CX, -half, CZ], [half, wall, HEIGHT / 2]),
        ([CX, 0.0, CZ - HEIGHT / 2], [half, half, wall]),
    ]
    g = OPENING / 2.0
    boxes += [
        ([CX + (g + half) / 2, 0.0, ZL], [(half - g) / 2, half, 0.012]),
        ([CX - (g + half) / 2, 0.0, ZL], [(half - g) / 2, half, 0.012]),
        ([CX, (g + half) / 2, ZL], [g, (half - g) / 2, 0.012]),
        ([CX, -(g + half) / 2, ZL], [g, (half - g) / 2, 0.012]),
    ]
    for pos, hf in boxes:
        col = p.createCollisionShape(p.GEOM_BOX,
                                     halfExtents=[h + P.MARGIN for h in hf])
        p.createMultiBody(0, col, basePosition=pos)
    return cid, robot


def in_target(e):
    return (abs(e[0] - CX) < 0.10 and abs(e[1]) < 0.11
            and CZ - HEIGHT / 2 < e[2] < ZL - 0.02)


def above(e):
    return e[2] > ZL + 0.15 and abs(e[0] - CX) < 0.28


def main():
    cid, robot = build_world()
    lo = np.array([p.getJointInfo(robot, j)[8] for j in range(7)])
    hi = np.array([p.getJointInfo(robot, j)[9] for j in range(7)])
    rng = np.random.default_rng(0)

    targets, starts = [], []
    tried = 0
    while len(targets) < 40 and tried < 120_000:
        tried += 1
        q = lo + (hi - lo) * rng.random(7)
        for j in range(7):
            p.resetJointState(robot, j, float(q[j]))
        p.performCollisionDetection()
        if p.getContactPoints(bodyA=robot):
            continue
        e = np.asarray(p.getLinkStates(robot, [6])[0][0])
        if in_target(e) and len(targets) < 40:
            targets.append((q.copy(), e.copy()))
        elif above(e) and len(starts) < 40:
            starts.append((q.copy(), e.copy()))
    print(f"tried={tried}  inside={len(targets)}  above={len(starts)}")
    if not targets or not starts:
        print("FAILED to sample both sides")
        p.disconnect(cid)
        return

    # pick the pair with the largest end-effector travel that is not trivially
    # connected by a straight line
    best = None
    for qa, ea in starts:
        for qb, eb in targets:
            ok = True
            d = np.max(np.abs(qb - qa))
            n = max(2, int(np.ceil(d / 0.10)) + 1)
            for t in np.linspace(0, 1, n):
                q = qa + (qb - qa) * t
                for j in range(7):
                    p.resetJointState(robot, j, float(q[j]))
                p.performCollisionDetection()
                if p.getContactPoints(bodyA=robot):
                    ok = False
                    break
            if ok:
                continue                       # straight line is free -> trivial
            dee = float(np.linalg.norm(eb - ea))
            if best is None or dee > best[0]:
                best = (dee, qa, qb, ea, eb)
    if best is None:
        print("no non-trivial pair")
        p.disconnect(cid)
        return

    dee, qa, qb, ea, eb = best
    print(f"|dEE| = {dee:.3f}  EE start={np.round(ea,3)}  EE goal={np.round(eb,3)}")
    p.disconnect(cid)

    path = os.path.join(HERE, "scenarios.json")
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    data[SCEN] = {"start": qa.tolist(), "goal": qb.tolist(),
                  "ee_start": ea.tolist(), "ee_goal": eb.tolist(),
                  "straight_free": False,
                  "bin": {"cx": CX, "cz": CZ, "height": HEIGHT,
                          "opening": OPENING}}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    print("scenarios.json updated")


if __name__ == "__main__":
    main()
