import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath("problem.py")))
import numpy as np, pybullet as p, pybullet_data
import problem as P
for opening in (0.14, 0.18, 0.24):
    cid=p.connect(p.DIRECT); p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0,0,-9.81); p.loadURDF("plane.urdf")
    robot=p.loadURDF("kuka_iiwa/model.urdf",[0,0,0],useFixedBase=True,flags=p.URDF_USE_SELF_COLLISION)
    spec=P._scenario_slot(0, opening=opening)
    for pos,half in spec["boxes"]:
        col=p.createCollisionShape(p.GEOM_BOX, halfExtents=[h+P.MARGIN for h in half])
        p.createMultiBody(0,col,basePosition=pos)
    rng=np.random.default_rng(0); ok=above=inside=0
    lo=np.array([p.getJointInfo(robot,j)[8] for j in range(7)])
    hi=np.array([p.getJointInfo(robot,j)[9] for j in range(7)])
    for _ in range(4000):
        q=lo+(hi-lo)*rng.random(7)
        for j in range(7): p.resetJointState(robot,j,float(q[j]))
        p.performCollisionDetection()
        if p.getContactPoints(bodyA=robot): continue
        ok+=1
        e=np.asarray(p.getLinkStates(robot,[6])[0][0])
        if e[2]>0.78 and abs(e[0]-0.72)<0.22: above+=1
        if 0.33<e[2]<0.47 and abs(e[0]-0.72)<0.08 and abs(e[1])<0.08: inside+=1
    print(f"opening={opening:.2f}: valid={ok/4000:.1%} above={above:4d} inside={inside:4d}")
    p.disconnect(cid)
