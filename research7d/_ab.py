p="analyze_budget.py"
s=open(p,encoding="utf-8").read()
s=s.replace('out = ["# 先验影响的是"收敛速度"还是"收敛值"？\\n",','out = ["# 先验影响的是【收敛速度】还是【收敛值】？\\n",')
open(p,"w",encoding="utf-8").write(s)
print("patched")
