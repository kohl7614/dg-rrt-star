import json, numpy as np
from collections import defaultdict
rows = json.load(open("results/study_f.json", encoding="utf-8"))
g = defaultdict(list)
for r in rows: g[(r["label"], r["map"])].append(r)
def s(rs):
    ok=[r for r in rs if r["success"]]
    c=[r["cost"] for r in ok]
    f=[r["first_iter"] for r in ok if r["first_iter"] is not None]
    pc=[r["proposal_cost"] for r in rs if r["proposal_cost"]]
    ca=[r["c_astar"] for r in rs if r["c_astar"]]
    return (len(ok)/len(rs), np.mean(c) if c else float("nan"),
            np.median(f) if f else float("nan"),
            np.mean(pc) if pc else float("nan"), ca[0] if ca else float("nan"))
labels=list(dict.fromkeys(r["label"] for r in rows))
for m in ["narrow_passage","maze","extreme_narrow"]:
    print(f"== {m}")
    print(f"{'method':14s} succ  finalCost  firstIt  propCost  astar")
    for l in labels:
        su,co,fi,pc,ca = s(g[(l,m)])
        print(f"{l:14s} {su:4.0%} {co:9.2f} {fi:8.0f} {pc:9.2f} {ca:6.1f}")
