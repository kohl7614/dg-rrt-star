import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath("append_scenarios.py")))
import problem as P
from problem import Arm7Problem
from make_scenarios import pick
PATH="scenarios.json"
data=json.load(open(PATH,encoding="utf-8"))
missing=[s for s in P.SCENARIOS if s not in data]
print("missing:", len(missing))
for name in missing:
    prob=Arm7Problem(name)
    try:
        res=pick(prob, name, seed=0)
        if res is None:
            print(f"  {name}: NO pair"); continue
        dee,qa,qb,ea,eb=res
        data[name]={"start":qa.tolist(),"goal":qb.tolist(),"ee_start":ea.tolist(),
                    "ee_goal":eb.tolist(),"straight_free":False}
        print(f"  {name}: |dEE|={dee:.3f}")
    finally:
        prob.close()
json.dump(data, open(PATH,"w",encoding="utf-8"), indent=2)
print("total scenarios in json:", len(data))
