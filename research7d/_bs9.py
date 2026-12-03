import os, sys, time, random
sys.path.insert(0, os.path.dirname(os.path.abspath("bitstar.py")))
import numpy as np
from problem import Arm7Problem
from bitstar import BITStar
from planners7d import shortcut_path
for scen in ("sparse_a","wall_a"):
    prob = Arm7Problem(scen)
    random.seed(0); np.random.seed(0)
    t0=time.perf_counter()
    bs = BITStar(prob, batch=100, k_nn=25, max_checks=80000, trace_every=25)
    path, cost = bs.plan(); dt=time.perf_counter()-t0
    c2 = prob.path_cost(shortcut_path(prob,path,tries=150)) if path else float("nan")
    tr = [(b, round(c,2)) for b,c in bs.trace if np.isfinite(c)]
    print(f"{scen}: batches={bs.batches} conn={len(bs._connected)} raw={cost:.2f} short={c2:.2f} t={dt:.1f}s")
    print(f"   trace: {tr[::4][:14]}")
    prob.close()
