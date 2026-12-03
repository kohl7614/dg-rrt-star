import json, numpy as np
from collections import defaultdict
rows=json.load(open("results/movingai_runs.json",encoding="utf-8"))
g=defaultdict(list)
for r in rows: g[r["method"]].append(r)
print(f"{'method':10s} {'succ':>6s} {'cost':>8s} {'first':>7s} {'states':>8s}")
for m in ("rrt","informed","oracle","corridor","random"):
    rs=g[m]; ok=[r for r in rs if r["success"]]
    c=[r["cost"] for r in ok]; f=[r["first_iter"] for r in ok if r["first_iter"]]
    print(f"{m:10s} {len(ok)/len(rs):6.0%} {np.mean(c) if c else float('nan'):8.2f} "
          f"{np.mean(f) if f else float('nan'):7.0f} {np.mean([r['edge_checks'] for r in rs]):8.0f}")
print()
# paired vs informed (same case+seed, both success)
def paired(a,b,key="cost"):
    ka={(r['case'],r['seed']):r[key] for r in a if r['success'] and r.get(key) is not None}
    kb={(r['case'],r['seed']):r[key] for r in b if r['success'] and r.get(key) is not None}
    ks=sorted(ka.keys()&kb.keys())
    if len(ks)<8: return None,len(ks)
    from scipy.stats import wilcoxon
    try:
        _,p=wilcoxon([ka[k] for k in ks],[kb[k] for k in ks]); return p,len(ks)
    except ValueError: return 1.0,len(ks)
base=g["informed"]
for m in ("rrt","oracle","corridor","random"):
    rs=g[m]
    okb=[r for r in base if r["success"]]; okm=[r for r in rs if r["success"]]
    cb=np.mean([r["cost"] for r in okb]); cm=np.mean([r["cost"] for r in okm]) if okm else float("nan")
    p,n=paired(rs,base,"cost")
    pf,nf=paired(rs,base,"first_iter")
    print(f"{m:10s} Δcost={(cm-cb)/cb*100:+6.1f}%  p={('%.3f'%p) if p is not None else 'n=%d'%n}   "
          f"Δfirst={((np.mean([r['first_iter'] for r in okm])-np.mean([r['first_iter'] for r in okb]))/np.mean([r['first_iter'] for r in okb])*100) if okm and okb else float('nan'):+6.1f}%  "
          f"p={('%.3f'%pf) if pf is not None else 'n=%d'%nf}")
