p="run_equal_time.py"
s=open(p,encoding="utf-8").read()

s=s.replace('''def build_ref(scen: str):
    prob = Arm7Problem(scen)
    try:
        best, best_cost, total_ms = None, float("inf"), 0.0
        for k in range(REF_SEEDS):
            random.seed(31_000 + k)
            np.random.seed(31_000 + k)
            pl = RRTStar(prob, max_iter=REF_ITERS, max_step=MAX_STEP,
                         rewire_radius=REWIRE)
            t0 = time.perf_counter()
            path, _, _ = pl.plan()
            total_ms += (time.perf_counter() - t0) * 1000.0
            if not path:
                continue
            short = shortcut_path(prob, path, tries=400)
            c = prob.path_cost(short)
            if c < best_cost:
                best, best_cost = [q.tolist() for q in short], c
        return scen, {"path": best, "cost": best_cost, "build_ms": total_ms}
    finally:
        prob.close()''',
'''def build_ref(scen: str):
    """Best prior for this scenario, escalated until something feasible exists.

    A long RRT* alone is not reliable enough (it fails outright on the two
    hardest scenarios), so the search escalates over seeds and finally falls
    back to RRT-Connect.  A prior arm that silently has no prior on 2 of 6
    scenarios would make the whole comparison meaningless.
    """
    from planners7d import RRTConnect

    prob = Arm7Problem(scen)
    try:
        best, best_cost, total_ms = None, float("inf"), 0.0

        for k in range(REF_SEEDS):
            random.seed(31_000 + k)
            np.random.seed(31_000 + k)
            pl = RRTStar(prob, max_iter=REF_ITERS, max_step=MAX_STEP,
                         rewire_radius=REWIRE)
            t0 = time.perf_counter()
            path, _, _ = pl.plan()
            total_ms += (time.perf_counter() - t0) * 1000.0
            if not path:
                continue
            short = shortcut_path(prob, path, tries=400)
            c = prob.path_cost(short)
            if c < best_cost:
                best, best_cost = [q.tolist() for q in short], c

        if best is None:                    # escalate with RRT-Connect
            for k in range(8):
                for budget in (600, 1500, 3000, 6000):
                    random.seed(41_000 + k)
                    np.random.seed(41_000 + k)
                    pc = RRTConnect(prob, max_iter=budget, max_step=MAX_STEP)
                    t0 = time.perf_counter()
                    path, _, _ = pc.plan()
                    total_ms += (time.perf_counter() - t0) * 1000.0
                    if path:
                        short = shortcut_path(prob, path, tries=400)
                        c = prob.path_cost(short)
                        if c < best_cost:
                            best, best_cost = [q.tolist() for q in short], c
                        break
                if best is not None:
                    break

        return scen, {"path": best, "cost": best_cost, "build_ms": total_ms}
    finally:
        prob.close()''')

s=s.replace('''    ap.add_argument("--workers", type=int, default=9)''',
'''    ap.add_argument("--workers", type=int, default=9)
    ap.add_argument("--arms", default="all",
                    help="comma separated subset of arms, or 'all'")
    ap.add_argument("--merge", action="store_true",
                    help="merge with the existing equal_time.json instead of overwriting")''')

s=s.replace('''    cells = [(s, a, seed, refs) for s in P.SCENARIOS for a in ARMS
             for seed in range(args.runs)]''',
'''    arm_list = list(ARMS) if args.arms == "all" else args.arms.split(",")
    cells = [(s, a, seed, refs) for s in P.SCENARIOS for a in arm_list
             for seed in range(args.runs)]''')

s=s.replace('''    done, t0 = [], time.time()''',
'''    done, t0 = [], time.time()
    if args.merge and os.path.exists(out_path):
        with open(out_path, encoding="utf-8") as fh:
            done = [r for r in json.load(fh) if r["arm"] not in arm_list]
        print(f"merged: keeping {len(done)} rows from other arms", flush=True)''')
open(p,"w",encoding="utf-8").write(s)
print("patched")
