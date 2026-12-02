"""Choose a *feasible* hard geometry: vertical slot vs shallow bin.

The horizontal-lid bin is fundamentally wrong for this arm: to put the end
effector below the lid the wrist must pass through it, but the iiwa's last link
is 0.126 m, so the wrist body ends up exactly in the lid plane and every
reaching configuration is in collision (9/9 measured).

A vertical slot lets the wrist pass *sideways*, which matches the wrist's
geometry.  This script compares the two families and reports, for each
candidate, how many collision-free configurations put the end effector in the
target region.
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

N = 4000


def make_world(kind: str, **kw):
    cid = p.connect(p.DIRECT)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0, 0, -9.81)
    p.loadURDF("plane.urdf")
    robot = p.loadURDF("kuka_iiwa/model.urdf", [0, 0, 0], useFixedBase=True,
                       flags=p.URDF_USE_SELF_COLLISION)
    boxes = []
    if kind == "slot":
        gap = kw["gap"]
        zc = kw["zc"]
        x = kw["x"]
        # two plates leaving a horizontal gap [zc-gap/2, zc+gap/2]
        boxes.append(([x, 0.0, zc + gap / 2 + 0.30], [0.02, 0.45, 0.30]))
        boxes.append(([x, 0.0, zc - gap / 2 - 0.30], [0.02, 0.45, 0.30]))
    for pos, hf in boxes:
        col = p.createCollisionShape(p.GEOM_BOX,
                                     halfExtents=[h + P.MARGIN for h in hf])
        p.createMultiBody(0, col, basePosition=pos)
    return cid, robot


def count(robot, kind, kw, n=N, seed=0):
    rng = np.random.default_rng(seed)
    lo = np.array([p.getJointInfo(robot, j)[8] for j in range(7)])
    hi = np.array([p.getJointInfo(robot, j)[9] for j in range(7)])
    free_hits = 0
    for _ in range(n):
        q = lo + (hi - lo) * rng.random(7)
        for j in range(7):
            p.resetJointState(robot, j, float(q[j]))
        p.performCollisionDetection()
        if p.getContactPoints(bodyA=robot):
            continue
        e = np.asarray(p.getLinkStates(robot, [6])[0][0])
        if kind == "slot":
            target = (e[0] > kw["x"] + 0.10 and abs(e[1]) < 0.18
                      and abs(e[2] - kw["zc"]) < 0.06)
        else:
            target = False
        if target:
            free_hits += 1
    return free_hits


def main():
    print("vertical slot: can the wrist pass through a horizontal gap?")
    print(f"{'gap':>5s} {'zc':>5s} {'x':>5s} {'free hits':>10s}")
    best = None
    for gap, zc, x in itertools.product((0.14, 0.18, 0.22), (0.62, 0.72), (0.55,)):
        cid, robot = make_world("slot", gap=gap, zc=zc, x=x)
        hits = count(robot, "slot", {"gap": gap, "zc": zc, "x": x})
        print(f"{gap:5.2f} {zc:5.2f} {x:5.2f} {hits:10d}"
              + ("   <-- usable" if hits >= 5 else ""))
        if hits >= 5 and (best is None or gap < best[0]):
            best = (gap, zc, x, hits)
        p.disconnect(cid)
    if best:
        print(f"\nbest (narrowest usable): gap={best[0]} zc={best[1]} x={best[2]} "
              f"-> {best[3]} free configurations")
    else:
        print("\nno usable slot geometry")


if __name__ == "__main__":
    main()
