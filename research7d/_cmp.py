import json, numpy as np
d=json.load(open("scenarios.json",encoding="utf-8"))
starts={k:np.array(v["start"]) for k,v in d.items()}
keys=[k for k in starts if k.startswith("cluttered")]
base=starts[keys[0]]
print("start/goal identical across cluttered_* ?")
for k in keys:
    print(f"  {k}: |start-start_a|={np.linalg.norm(starts[k]-base):.4f}  "
          f"|goal-goal_a|={np.linalg.norm(np.array(d[k]['goal'])-np.array(d[keys[0]]['goal'])):.4f}")
