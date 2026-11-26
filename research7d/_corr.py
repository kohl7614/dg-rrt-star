import json, numpy as np
from collections import defaultdict
rows=json.load(open("results7d/prior_ablation.json",encoding="utf-8"))
own=[r for r in rows if r["variant"]=="tube_own" and r["success"] and r["prior_cost"]]
pc=np.array([r["prior_cost"] for r in own]); fc=np.array([r["cost_short"] for r in own])
print(f"n={len(own)}")
print(f"prior cost:  mean={pc.mean():.2f} std={pc.std():.2f} range=[{pc.min():.2f},{pc.max():.2f}]")
print(f"final cost:  mean={fc.mean():.2f} std={fc.std():.2f}")
from scipy.stats import pearsonr, spearmanr
print(f"Pearson(prior, final) = {pearsonr(pc,fc)[0]:+.3f} (p={pearsonr(pc,fc)[1]:.3f})")
print(f"Spearman             = {spearmanr(pc,fc)[0]:+.3f} (p={spearmanr(pc,fc)[1]:.3f})")
# split by prior quality quartile
q=np.quantile(pc,[0.25,0.5,0.75])
for lo,hi,label in ((0,q[0],"best 25% priors"),(q[0],q[1],"2nd"),(q[1],q[2],"3rd"),(q[2],1e9,"worst 25%")):
    m=(pc>=lo)&(pc<hi)
    print(f"  {label:16s} n={m.sum():3d}  prior={pc[m].mean():6.2f}  final={fc[m].mean():6.2f}")
# correlation within each scenario
print()
for sc in sorted({r["scenario"] for r in own}):
    a=[r for r in own if r["scenario"]==sc]
    if len(a)<10: continue
    x=np.array([r["prior_cost"] for r in a]); y=np.array([r["cost_short"] for r in a])
    print(f"  {sc:14s} n={len(a):2d}  r={pearsonr(x,y)[0]:+.2f}  prior_mean={x.mean():.2f} final_mean={y.mean():.2f}")
