import json, numpy as np
from collections import defaultdict
rows=json.load(open("results7d/amort_results.json",encoding="utf-8"))
print(f"queries: {len(rows)}")
def summ(key_s, key_c):
    ok=[r for r in rows if r[key_s]]
    c=[r[key_c] for r in ok if r[key_c] is not None]
    return len(ok)/len(rows), (np.mean(c) if c else float('nan'))
for tag in ("cheap","retr"):
    su,co=summ(f"tube_{tag}_success", f"tube_{tag}_cost")
    print(f"tube from {tag:6s} prior: success={su:.0%}  cost={co:.2f}")
pc=[r["cheap_cost"] for r in rows if r["cheap_cost"]]
rc=[r["retr_cost"] for r in rows if r["retr_cost"]]
print(f"prior cost  cheap median={np.median(pc):.2f}   retrieved median={np.median(rc):.2f} (n={len(rc)})")
print(f"retrieval failures: {sum(1 for r in rows if not r['retr_cost'])}/{len(rows)}")
for m in ("sparse_a","cluttered_a","wall_a"):
    sub=[r for r in rows if r["scenario"]==m]
    def s(tag):
        ok=[r for r in sub if r[f"tube_{tag}_success"]]
        c=[r[f"tube_{tag}_cost"] for r in ok if r[f"tube_{tag}_cost"]]
        return len(ok)/len(sub), (np.mean(c) if c else float('nan'))
    a=s("cheap"); b=s("retr")
    print(f"  {m:14s} cheap {a[0]:4.0%}/{a[1]:6.2f}   retr {b[0]:4.0%}/{b[1]:6.2f}")
print()
print(f"retrieval query time: median={np.median([r['retr_ms'] for r in rows]):.0f} ms")
print(f"cheap prior time:     median={np.median([r['cheap_ms'] for r in rows]):.0f} ms")
print(f"library build amortised per query: median={np.median([r['build_ms_amortised'] for r in rows])/1000:.1f} s")
