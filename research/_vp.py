import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath("methods.py")))
import harness as H, methods as M
for kind in ("narrow_passage","maze","extreme_narrow"):
    arr,s,g = H.build_map(kind)
    gm = H.FastGridMap(arr)
    c0 = M.polyline_cost(M.via_proposal(gm,s,g,1.0))
    line=[]
    for r in (1.0,1.10,1.25,1.45):
        p = M.via_proposal(gm,s,g,r,seed=0)
        line.append(f"r={r:g}->{M.polyline_cost(p)/c0:.3f}" if p else f"r={r:g}->NONE")
    print(f"{kind:16s} c0={c0:7.2f}  " + "  ".join(line))
