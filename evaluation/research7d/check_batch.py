import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath("run_insurance.py")))
import problem as P
from problem import Arm7Problem
from run_insurance import escalated_prior
OUT=os.path.join("results7d","solvability.json")
data=json.load(open(OUT,encoding="utf-8")) if os.path.exists(OUT) else {}
names=sys.argv[1:]
for name in names:
    prob=Arm7Problem(name)
    try:
        t0=time.perf_counter()
        prior,build_ms=escalated_prior(prob)
        c=prob.path_cost(prior) if prior else None
        data[name]={"solvable": prior is not None, "cost": c, "build_s": build_ms/1000}
        print(f"{name:14s} solvable={prior is not None!s:5s} cost={c if c else float('nan'):6.2f} "
              f"build={build_ms/1000:5.1f}s", flush=True)
    finally:
        prob.close()
json.dump(data, open(OUT,"w",encoding="utf-8"), indent=2)
print("saved ->", OUT)
