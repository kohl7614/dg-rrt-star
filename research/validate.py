"""Validate the harness: maps solvable? costs plausible? runtime affordable?"""

import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness as H


def main():
    maps = ["narrow_passage", "maze", "extreme_narrow"]
    out = {}
    t_all = time.time()
    for k in maps:
        arr, s, g = H.build_map(k)
        gm = H.FastGridMap(arr)
        free = int((~arr).sum())
        # oracle prior sanity
        hm, info = H.make_prior("oracle", gm, s, g, sigma=3.0)
        dm, _ = H.make_prior("distance", gm, s, g, lam=20.0)
        row = {"free": free, "astar_len": info.get("path_len"),
               "hm_on_path_top": float(np.sort(hm.ravel())[-100:].sum())}
        for variant in ("rrt", "informed"):
            costs, iters, times, ok = [], [], [], 0
            for seed in range(8):
                import random
                random.seed(seed)
                np.random.seed(seed)
                pl = H.make_planner(variant, gm, s, g, None, 0.3, True,
                                   10.0, 25.0, 0.05, 2000)
                r = H.run_full(pl, 2000, check_every=2000)
                times.append(r["time_ms"])
                if r["success"]:
                    ok += 1
                    costs.append(r["cost"])
                    iters.append(r["first_iter"])
            row[variant] = {
                "success": ok / 8,
                "cost_mean": float(np.mean(costs)) if costs else None,
                "cost_std": float(np.std(costs)) if costs else None,
                "first_mean": float(np.mean(iters)) if iters else None,
                "time_mean_ms": float(np.mean(times)),
            }
        out[k] = row
        print(f"{k:16s} free={free:5d} astar={row['astar_len']}")
        for v in ("rrt", "informed"):
            r = row[v]
            print(f"   {v:9s} succ={r['success']:.0%} "
                  f"cost={r['cost_mean']} iters={r['first_mean']} "
                  f"t={r['time_mean_ms']:.0f}ms")
    print(f"\ntotal {time.time()-t_all:.1f}s")


if __name__ == "__main__":
    main()
