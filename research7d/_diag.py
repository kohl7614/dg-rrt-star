import json, numpy as np
from collections import defaultdict
rows=json.load(open("results7d/prior_ablation.json",encoding="utf-8"))
d=defaultdict(dict)
for r in rows: d[r["variant"]][(r["scenario"],r["seed"])]=r
own=d["tube_own"]; oth=d["tube_other"]; weak=d["tube_weak"]; st=d["tube_straight"]
keys=sorted(own)
same_o=sum(1 for k in keys if own[k]["prior_cost"] and oth[k]["prior_cost"] and abs(own[k]["prior_cost"]-oth[k]["prior_cost"])<1e-9)
same_w=sum(1 for k in keys if own[k]["prior_cost"] and weak[k]["prior_cost"] and abs(own[k]["prior_cost"]-weak[k]["prior_cost"])<1e-9)
same_s=sum(1 for k in keys if own[k]["prior_cost"] and st[k]["prior_cost"] and abs(own[k]["prior_cost"]-st[k]["prior_cost"])<1e-9)
n=sum(1 for k in keys if own[k]["prior_cost"])
print(f"runs with prior: {n}")
print(f"|other - own| < 1e-9 : {same_o}/{n}   <- should be small")
print(f"|weak  - own| < 1e-9 : {same_w}/{n}")
print(f"|straight-own|< 1e-9 : {same_s}/{n}   <- expected == n (fallback)")
pc_o=[own[k]["prior_cost"] for k in keys if own[k]["prior_cost"]]
pc_t=[oth[k]["prior_cost"] for k in keys if oth[k]["prior_cost"]]
pc_w=[weak[k]["prior_cost"] for k in keys if weak[k]["prior_cost"]]
print(f"prior cost median: own={np.median(pc_o):.2f} other={np.median(pc_t):.2f} weak={np.median(pc_w):.2f}")
cs_o=[own[k]["cost_short"] for k in keys if own[k]["cost_short"]]
cs_t=[oth[k]["cost_short"] for k in keys if oth[k]["cost_short"]]
same_cs=sum(1 for k in keys if own[k]["cost_short"] and oth[k]["cost_short"] and abs(own[k]["cost_short"]-oth[k]["cost_short"])<1e-6)
print(f"|cost_short other-own| < 1e-6 : {same_cs}/{len(cs_o)}")
print("sample:", [(k, round(own[k]["prior_cost"],2), round(oth[k]["prior_cost"],2)) for k in keys[:4] if own[k]["prior_cost"]])
