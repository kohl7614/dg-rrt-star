import os, sys, time, random
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath("bitstar.py")))
from problem import Arm7Problem
from bitstar import BITStar
prob = Arm7Problem("sparse_a")
for checks in (6000, 15000):
    random.seed(0); np.random.seed(0)
    t0=time.perf_counter()
    bs = BITStar(prob, batch=60, k_nn=10, max_checks=checks)
    path, cost = bs.plan()
    dt=time.perf_counter()-t0
    print(f"BIT* checks<{checks:6d} batches={bs.batches:3d} verts={bs._n_vertices:5d} "
          f"succ={bool(path)} cost={cost if np.isfinite(cost) else float('nan'):6.2f} "
          f"t={dt:5.1f}s actual={bs.checks}")
prob.close()
