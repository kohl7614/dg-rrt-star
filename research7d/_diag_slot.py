import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath("problem.py")))
import numpy as np, pybullet as p, pybullet_data
import problem as P

def world(opening, z0=0.62):
    cid = p.connect(p.DIRECT); p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0,0,-9.81); p.loadURDF("plane.urdf")
    robot = p.loadURDF("kuka_iiwa/model.urdf",[0,0,0],useFixedBase=True, flags=p.URDF_USE_SELF_COLLISION)
    spec = P._scenario_slot(0, opening=opening, z0=z0)
    obs=[]
    for pos,half in spec["boxes"]:
        col=p.createCollisionShape(p.GEOM_BOX, halfExtents=[h+P.MARGIN for h in half])
        obs.append(p.createMultiBody(0,col,basePosition=pos))
    return cid, robot, obs

rng=np.random.default_rng(0)
for opening in (0.20, 0.26, 0.32, 0.40):
    cid, robot, obs = world(opening)
    n=0; above=0; inside=0; ok=0
    for _ in range(4000):
        q = np.array([p.getJointInfo(robot,j)[8] for j in range(7)]) + \
            (np.array([p.getJointInfo(robot,j)[9] for j in range(7)]) -
             np.array([p.getJointInfo(robot,j)[8] for j in range(7)]))*rng.random(7)
        for j in range(7): p.resetJointState(robot,j,float(q[j]))
        p.performCollisionDetection()
        cs=p.getContactPoints(bodyA=robot)
        if cs: continue
        ok+=1
        st=p.getLinkStates(robot,list(range(7)))
        e=np.asarray(st[6][0])
        if e[2]>1.02: above+=1
        if 0.66<e[2]<0.80 and abs(e[0])<0.09 and abs(e[1])<0.09: inside+=1
    print(f"opening={opening:.2f}: valid={ok/4000:.1%}  above={above:4d}  inside={inside:4d}")
    p.disconnect(cid)
