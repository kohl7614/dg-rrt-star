p="run_amortized_prior.py"
s=open(p,encoding="utf-8").read()
s=s.replace('''    for k in order[:5]:
        e = lib[k]
        path = [np.asarray(q, float) for q in e["path"]]
        if not path:
            continue''','''    for k in order[:8]:
        e = lib[k]
        if not e.get("path"):
            continue
        path = [np.asarray(q, float) for q in e["path"]]''')
open(p,"w",encoding="utf-8").write(s)
print("patched retrieve()")
