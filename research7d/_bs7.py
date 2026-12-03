import os, sys, time, random
sys.path.insert(0, os.path.dirname(os.path.abspath("bitstar.py")))
import numpy as np
from problem import Arm7Problem
from bitstar import BITStar
from planners7d import shortcut_path
prob = Arm7Problem("sparse_a")
for k,b,checks in ((25,100,20000),(40,100,20000),(40,100,40000)):
    random.seed(0); np.random.seed(0)
    t0=time.perf_counter()
    bs = BITStar(prob, batch=b, k_nn=k, max_checks=checks)
    path, cost = bs.plan(); dt=time.perf_counter()-t0
    c2 = prob.path_cost(shortcut_path(prob,path,tries=150)) if path else float("nan")
    print(f"k={k:2d} b={b:3d} <{checks:5d}: batches={bs.batches:3d} conn={len(bs._connected):4d} "
          f"succ={bool(path)} raw={cost if np.isfinite(cost) else float('nan'):5.2f} "
          f"short={c2:5.2f} t={dt:4.1f}s", flush=True)
prob.close()
