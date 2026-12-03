import os, sys, time, random
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath("bitstar.py")))
from problem import Arm7Problem
from bitstar import BITStar
from planners7d import InformedRRTStar, shortcut_path

for scen in ("sparse_a","wall_a"):
    prob = Arm7Problem(scen)
    print(f"== {scen}")
    for checks in (15000, 40000):
        random.seed(0); np.random.seed(0)
        prob.state_checks=0; t0=time.perf_counter()
        bs = BITStar(prob, batch=100, k_nn=12, max_checks=checks)
        path, cost = bs.plan()
        dt=time.perf_counter()-t0
        print(f"   BIT* checks={checks:6d} batches={bs.batches:3d} "
              f"succ={bool(path)} cost={cost if np.isfinite(cost) else float('nan'):6.2f} "
              f"t={dt:5.1f}s actual_checks={prob.state_checks}")
    random.seed(0); np.random.seed(0); prob.state_checks=0
    t0=time.perf_counter()
    pl=InformedRRTStar(prob, max_iter=4000, max_step=0.8, rewire_radius=1.5)
    p,_,st=pl.plan(); dt=time.perf_counter()-t0
    print(f"   Informed  4000 iters  succ={bool(p)} cost={prob.path_cost(p) if p else float('nan'):6.2f} t={dt:5.1f}s checks={prob.state_checks}")
    prob.close()
