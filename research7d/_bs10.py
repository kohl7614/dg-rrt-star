import os, sys, time, random
sys.path.insert(0, os.path.dirname(os.path.abspath("bitstar.py")))
import numpy as np
from problem import Arm7Problem
from bitstar import BITStar
from planners7d import shortcut_path
for scen in ("sparse_a","cluttered_a","wall_a"):
    prob = Arm7Problem(scen)
    for seed in (0,1):
        random.seed(seed); np.random.seed(seed)
        t0=time.perf_counter()
        path, cost = BITStar(prob, batch=100, k_nn=25, max_checks=20000).plan()
        dt=time.perf_counter()-t0
        c2 = prob.path_cost(shortcut_path(prob,path,tries=150)) if path else float("nan")
        print(f"{scen:14s} seed{seed} succ={bool(path)} raw={cost if np.isfinite(cost) else float('nan'):5.2f} "
              f"short={c2:5.2f} t={dt:4.1f}s", flush=True)
    prob.close()
