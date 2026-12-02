import json, numpy as np
d=json.load(open("results7d/insurance_suite.json",encoding="utf-8"))
pri=d["priors"]; rows=d["runs"]
print(f"{'scene':14s} {'prior_cost':>10s} {'build_s':>8s} {'amort/30':>9s} {'classical':>10s} {'cheap':>7s} {'exp':>6s}")
tot=0; n=0
for sc in pri:
    sub=[r for r in rows if r["scenario"]==sc]
    def s(arm):
        ok=[r[arm] for r in sub if r[arm]["success"]]
        return len(ok)/len(sub)
    b=pri[sc]["build_ms"]/1000
    tot+=b; n+=1
    print(f"{sc:14s} {pri[sc]['cost']:10.2f} {b:8.1f} {b/30:9.2f} {s('classical'):10.0%} {s('cheap'):7.0%} {s('exp'):6.0%}")
print(f"\nmean premium = {tot/n:.1f}s per scene; amortised over 30 replans = {tot/n/30:.2f}s/query")
allc=[r for r in rows if r["classical"]["success"]]; allexp=[r for r in rows if r["exp"]["success"]]
print(f"pooled success: classical {len(allc)/len(rows):.0%}, exp {len(allexp)/len(rows):.0%}")
print(f"pooled cost:    classical {np.mean([r['classical']['cost'] for r in allc]):.2f}, exp {np.mean([r['exp']['cost'] for r in allexp]):.2f}")
