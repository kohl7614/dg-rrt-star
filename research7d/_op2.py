p="run_oracle_prior.py"
s=open(p,encoding="utf-8").read()
start=s.index("def build_reference(")
end=s.index("def run_one(")
new='''def build_reference(scen: str):
    """Best path from a long RRT* run, escalated; RRT-Connect as a fallback."""
    from planners7d import RRTConnect

    prob = Arm7Problem(scen)
    try:
        best, best_cost, best_ms = None, float("inf"), None
        for seed in range(REF_SEEDS):
            random.seed(10_000 + seed)
            np.random.seed(10_000 + seed)
            pl = RRTStar(prob, max_iter=REF_ITERS, max_step=MAX_STEP,
                         rewire_radius=REWIRE)
            t0 = time.perf_counter()
            path, _, _ = pl.plan()
            if not path:
                continue
            short = shortcut_path(prob, path, tries=400)
            c = prob.path_cost(short)
            if c < best_cost:
                best, best_cost = [q.tolist() for q in short], c
                best_ms = (time.perf_counter() - t0) * 1000.0

        if best is None:                    # RRT* never connected: use RRT-Connect
            for seed in range(6):
                for budget in (600, 1500, 3000, 6000):
                    random.seed(20_000 + seed)
                    np.random.seed(20_000 + seed)
                    pc = RRTConnect(prob, max_iter=budget, max_step=MAX_STEP)
                    t0 = time.perf_counter()
                    path, _, _ = pc.plan()
                    if path:
                        short = shortcut_path(prob, path, tries=400)
                        c = prob.path_cost(short)
                        if c < best_cost:
                            best, best_cost = [q.tolist() for q in short], c
                            best_ms = (time.perf_counter() - t0) * 1000.0
                        break
                if best is not None:
                    break
        return {"scenario": scen, "path": best, "cost": best_cost,
                "build_ms": best_ms}
    finally:
        prob.close()


'''
s=s[:start]+new+s[end:]
s=s.replace('''    cells = [(s, refs[s]["cost"], refs[s]["path"], seed)
             for s in SCENARIOS for seed in range(args.runs)]''',
'''    usable = [s for s in SCENARIOS if refs[s]["path"] is not None]
    missing = [s for s in SCENARIOS if refs[s]["path"] is None]
    if missing:
        print(f"WARNING: no reference path for {missing}; skipped", flush=True)
    cells = [(s, refs[s]["cost"], refs[s]["path"], seed)
             for s in usable for seed in range(args.runs)]''')
open(p,"w",encoding="utf-8").write(s)
print("rewritten build_reference")
