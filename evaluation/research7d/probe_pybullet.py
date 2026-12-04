"""Probe PyBullet: joint structure, collision API, and per-check cost."""

import time

import pybullet as p
import pybullet_data


def main():
    cid = p.connect(p.DIRECT)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0, 0, -9.81)
    plane = p.loadURDF("plane.urdf")
    robot = p.loadURDF("kuka_iiwa/model.urdf", [0, 0, 0], useFixedBase=True)

    n = p.getNumJoints(robot)
    print("num joints:", n)
    for i in range(n):
        info = p.getJointInfo(robot, i)
        print(f"  {i}: {info[1].decode():18s} type={info[2]} "
              f"limits=({info[8]:.3f},{info[9]:.3f}) axis={info[13]}")

    # end effector
    ee = n - 1
    for i in range(n):
        if p.getJointInfo(robot, i)[2] == 3:      # JOINT_FIXED
            continue
    ls = p.getLinkState(robot, ee, computeForwardKinematics=True)
    print("EE link state position:", [round(v, 3) for v in ls[4]])

    # obstacle
    col = p.createCollisionShape(p.GEOM_SPHERE, radius=0.15)
    obs = p.createMultiBody(0, col, basePosition=[0.5, 0.0, 0.6])

    # --- timing: reset joints + collision query
    q = [0.0, 0.3, 0.0, -0.8, 0.0, 0.6, 0.0]
    t0 = time.perf_counter()
    n_rep = 300
    for _ in range(n_rep):
        for j in range(7):
            p.resetJointState(robot, j, q[j])
        p.performCollisionDetection()
        c = p.getContactPoints(bodyA=robot)
    dt = (time.perf_counter() - t0) / n_rep
    print(f"\nper state check: {dt*1e6:.0f} us   contacts={len(c)}")

    # self-collision query on the same body
    p.performCollisionDetection()
    sc = p.getContactPoints(bodyA=robot, bodyB=robot)
    print("self contacts:", len(sc))

    # closest distance API
    d = p.getClosestPoints(bodyA=robot, bodyB=obs, distance=0.2)
    print("closest points to obstacle:", len(d),
          "min dist:", min((x[8] for x in d), default=None))

    p.disconnect()


if __name__ == "__main__":
    main()
