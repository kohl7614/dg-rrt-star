import json, numpy as np
rows=json.load(open("results7d/equal_time.json",encoding="utf-8"))
g=[r for r in rows if r["arm"]=="ref+4k" and r["success"]]
print(f"ref+4k successful runs: {len(g)}")
bad=[r for r in g if r["prior_cost"] and r["cost_short"] and r["cost_short"] > r["prior_cost"]+1e-6]
print(f"runs where final > prior (seeding suspect): {len(bad)}")
for r in bad[:6]:
    print(f"  {r['scenario']:14s} prior={r['prior_cost']:.2f} final={r['cost_short']:.2f}")
refs=json.load(open("results7d/equal_time_refs.json",encoding="utf-8"))
print("\nreference costs:")
for s,v in refs.items(): print(f"  {s:14s} {v['cost']:.2f}  path_pts={len(v['path']) if v['path'] else 0}")
# compare prior_cost recorded vs ref cost
by=defaultdict(list) if False else {}
import collections
d=collections.defaultdict(list)
for r in g: d[r["scenario"]].append(r["prior_cost"])
print("\nprior_cost recorded per scenario (should equal ref cost):")
for s,v in d.items(): print(f"  {s:14s} {np.mean(v):.2f}")
