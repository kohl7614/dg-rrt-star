p="problem.py"
s=open(p,encoding="utf-8").read()
extra = "".join([f'    "cluttered_{chr(ord("l")+i)}": lambda: _scenario_cluttered({11+i}),\n' for i in range(12)])
s=s.replace('    "cluttered_k": lambda: _scenario_cluttered(10),\n',
            '    "cluttered_k": lambda: _scenario_cluttered(10),\n' + extra)
open(p,"w",encoding="utf-8").write(s)
print("added 12 more cluttered variants")
