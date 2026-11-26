p="run_oracle_prior.py"
s=open(p,encoding="utf-8").read()
s=s.replace("REF_SEEDS = 3","REF_SEEDS = 6")
s=s.replace('''            print(f"  {r['scenario']:14s} cost={r['cost']:.2f} "
                  f"build={r['build_ms']:.0f} ms", flush=True)''',
'''            bm = r["build_ms"]
            print(f"  {r['scenario']:14s} cost={r['cost']:.2f} "
                  f"build={'n/a' if bm is None else f'{bm:.0f} ms'}", flush=True)''')
s=s.replace('''        best, best_cost, best_ms = None, float("inf"), None''',
'''        best, best_cost, best_ms = None, float("inf"), None
        from planners7d import RRTConnect''')
s=s.replace('''        return {"scenario": scen, "path": best, "cost": best_cost,
                "build_ms": best_ms}''',
'''        if best is None:                       # fall back to RRT-Connect
            random.seed(10_000)
            np.random.seed(10_000)
            pc = RRTConnect(prob, max_iter=3000, max_step=MAX_STEP)
            t0 = time.perf_counter()
            path, _, _ = pc.plan()
            if path:
                short = shortcut_path(prob, path, tries=400)
                best = [q.tolist() for q in short]
                best_cost = prob.path_cost(short)
                best_ms = (time.perf_counter() - t0) * 1000.0
        return {"scenario": scen, "path": best, "cost": best_cost,
                "build_ms": best_ms}''')
open(p,"w",encoding="utf-8").write(s)
print("patched")
