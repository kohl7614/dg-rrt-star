p="problem.py"
s=open(p,encoding="utf-8").read()
s=s.replace('''    "cluttered_e": lambda: _scenario_cluttered(4),''','''    "cluttered_e": lambda: _scenario_cluttered(4),
    "cluttered_f": lambda: _scenario_cluttered(5),
    "cluttered_g": lambda: _scenario_cluttered(6),
    "cluttered_h": lambda: _scenario_cluttered(7),
    "cluttered_i": lambda: _scenario_cluttered(8),
    "cluttered_j": lambda: _scenario_cluttered(9),
    "cluttered_k": lambda: _scenario_cluttered(10),''')
open(p,"w",encoding="utf-8").write(s)
print("cluttered_f..k added")
