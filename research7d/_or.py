import json, numpy as np
from collections import defaultdict
d=json.load(open("results7d/oracle_prior.json",encoding="utf-8"))
refs=d["reference"]; rows=d["runs"]
abl=json.load(open("results7d/prior_ablation.json",encoding="utf-8"))
def summ(rs):
    ok=[r for r in rs if r["success"]]
    c=[r["cost_short"] for r in ok if r.get("cost_short") is not None]
    return len(ok)/len(rs), (np.mean(c) if c else float("nan"))
print("reference priors (best of long RRT*):")
for s,r in refs.items(): print(f"  {s:14s} cost={r['cost']:.2f} build={r['build_ms'] or 0:.0f}ms")
print()
print(f"{'scenario':14s} {'variant':22s} succ   cost")
own={(r['scenario']):[] for r in rows}
for sc in sorted({r["scenario"] for r in rows}):
    o=[r for r in abl if r["variant"]=="tube_own" and r["scenario"]==sc]
    t=[r for r in rows if r["scenario"]==sc]
    i=[r for r in abl if r["variant"]=="informed" and r["scenario"]==sc]
    for name,rs in (("informed",i),("tube/cheap prior",o),("tube/oracle prior",t)):
        su,co=summ(rs); print(f"{sc:14s} {name:22s} {su:4.0%} {co:7.2f}")
    print(f"{'':14s} prior cost: cheap={np.median([r['prior_cost'] for r in o if r['prior_cost']]):.2f} "
          f"oracle={refs[sc]['cost']:.2f}")
    print()
allor=summ(rows); allo=summ([r for r in abl if r["variant"]=="tube_own"])
alli=summ([r for r in abl if r["variant"]=="informed"])
print(f"POOLED: informed {alli[0]:.0%}/{alli[1]:.2f}  cheap-prior {allo[0]:.0%}/{allo[1]:.2f}  oracle-prior {allor[0]:.0%}/{allor[1]:.2f}")
