import os, sys, time, random
sys.path.insert(0, os.path.dirname(os.path.abspath("bitstar.py")))
import numpy as np
from problem import Arm7Problem
from bitstar import BITStar
prob = Arm7Problem("sparse_a")
for checks in (3000, 10000, 25000):
    random.seed(0); np.random.seed(0)
    t0=time.perf_counter()
    bs = BITStar(prob, batch=60, k_nn=10, max_checks=checks)
    path, cost = bs.plan(); dt=time.perf_counter()-t0
    print(f"BIT* <{checks:6d} batches={bs.batches:3d} verts={bs._n_vertices:5d} "
          f"conn={len(bs._connected):5d} succ={bool(path)} "
          f"cost={cost if np.isfinite(cost) else float('nan'):6.2f} t={dt:5.1f}s", flush=True)
prob.close()
