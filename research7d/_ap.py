p="run_amortized_prior.py"
s=open(p,encoding="utf-8").read()
s=s.replace("def gen_pairs(scen: str, n: int, seed: int):","def gen_pairs(scen: str, n: int, seed: int, use_side: bool = True):")
s=s.replace('        side = P.SIDE_CONSTRAINTS.get(scen)','        side = P.SIDE_CONSTRAINTS.get(scen) if use_side else None')
s=s.replace('                cand = candidate_pairs(prob, n_samples=max(120, n * 6), rng=rng)',
            '                cand = candidate_pairs(prob, n_samples=max(160, n * 10), rng=rng)')
s=s.replace('cand = candidate_pairs(prob, n_samples=max(120, n * 6), rng=rng)',
            'cand = candidate_pairs(prob, n_samples=max(160, n * 10), rng=rng)')
s=s.replace('pairs = {m: {"lib": gen_pairs(m, N_LIB, seed=1),\n                     "query": gen_pairs(m, N_QUERY, seed=2)} for m in MAPS}',
            'pairs = {m: {"lib": gen_pairs(m, N_LIB, seed=1, use_side=False),\n                     "query": gen_pairs(m, N_QUERY, seed=2)} for m in MAPS}')
open(p,"w",encoding="utf-8").write(s)
print("patched")
