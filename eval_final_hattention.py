"""Final evaluation: attention UNet + obstacle loss + adaptive sampling (p=0.1→0.5)."""

from __future__ import annotations

import json, math, os, random, sys, time
from typing import Any, Dict, List, Tuple

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.collision import is_collision_free_edge, is_collision_free_point
from utils.geometry import euclidean_distance, steer
from utils.grid_map import GridMap
from planners.rrt_star_base import Node, RRTStarBase
from planners.diffusion_guided_rrt_star import DiffusionGuidedRRTStar

Point = Tuple[float, float]


class InformedRRTStar(RRTStarBase):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.c_best = float("inf")
        self._c_min = euclidean_distance(self.start, self.goal)
        self._xc = ((self.start[0]+self.goal[0])/2, (self.start[1]+self.goal[1])/2)
        self._th = math.atan2(self.goal[1]-self.start[1], self.goal[0]-self.start[0])

    def _random_sample(self):
        if self.c_best < float("inf") and random.random() < 0.5:
            pt = self._sample_ellipse()
            if pt is not None: return pt
        return super()._random_sample()

    def _sample_ellipse(self):
        a1 = self.c_best/2; a2 = math.sqrt(max(a1*a1-(self._c_min/2)**2, 1e-12))
        for _ in range(100):
            r = math.sqrt(random.random()); angle = random.random()*2*math.pi
            ux, uy = r*math.cos(angle)*a1, r*math.sin(angle)*a2
            c, s = math.cos(self._th), math.sin(self._th)
            x, y = ux*c-uy*s+self._xc[0], ux*s+uy*c+self._xc[1]
            if is_collision_free_point(x, y, self.grid_map): return (x, y)
        return None


def plan_adaptive(planner, max_iter, p_start=0.1, p_end=0.5, check_every=100):
    """Run RRT* with adaptive p_guidance + ellipse constraint + convergence tracking."""
    planner.nodes = [Node(planner.start[0], planner.start[1], parent=None, cost=0.0)]
    gm = planner.grid_map
    convergence = []; best_cost = float("inf"); best_goal = None
    first_path_iter = None

    if isinstance(planner, DiffusionGuidedRRTStar):
        planner.guidance_samples_used = 0; planner.cache_refreshes = 0
        planner.path_improvements = 0
        planner.current_p_guidance = p_start
        planner.c_best = float("inf")  # ellipse constraint on but infinite = no-op
        planner.best_cost_this_run = float("inf")
        planner.cache.clear(); planner.cache_condition_hash = -1

    for i in range(max_iter):
        sample = planner._random_sample()
        nearest = planner._nearest(planner.nodes, sample)
        new_pt = steer(nearest.pt, sample, planner.max_step)
        if new_pt == nearest.pt:
            if (i+1) % check_every == 0:
                convergence.append((i+1, best_cost if best_cost < float("inf") else None))
            continue
        if not is_collision_free_edge(nearest.pt, new_pt, gm):
            if (i+1) % check_every == 0:
                convergence.append((i+1, best_cost if best_cost < float("inf") else None))
            continue

        nn = Node(new_pt[0], new_pt[1], parent=nearest,
                  cost=nearest.cost+euclidean_distance(nearest.pt, new_pt))
        nr = planner._near_nodes(nn); planner._choose_parent(nn, nr)
        planner.nodes.append(nn); planner._rewire(nn, nr)
        dg = euclidean_distance(nn.pt, planner.goal)
        if dg < planner.max_step and is_collision_free_edge(nn.pt, planner.goal, gm):
            c = nn.cost + dg
            if c < best_cost:
                best_cost = c; best_goal = Node(planner.goal[0], planner.goal[1], parent=nn, cost=c)
                if first_path_iter is None:
                    first_path_iter = i + 1
                if isinstance(planner, DiffusionGuidedRRTStar):
                    planner.best_cost_this_run = best_cost; planner.c_best = best_cost
                    planner.path_improvements += 1

        # Adaptive p: 0.1 → 0.5 after first path found
        if isinstance(planner, DiffusionGuidedRRTStar) and first_path_iter is not None:
            progress = min(1.0, (i - first_path_iter) / max(1, max_iter - first_path_iter))
            planner.current_p_guidance = p_start + (p_end - p_start) * progress

        if isinstance(planner, InformedRRTStar) and best_cost < float("inf"):
            planner.c_best = best_cost
        if (i+1) % check_every == 0:
            convergence.append((i+1, best_cost if best_cost < float("inf") else None))

    path = []
    if best_goal is not None:
        cur = best_goal
        while cur: path.append((cur.x, cur.y)); cur = cur.parent
        path.reverse()
    return {"success": best_cost < float("inf"), "path_length": best_cost if best_cost < float("inf") else None,
            "convergence": convergence, "first_path_iter": first_path_iter}


def run_trials(label, cls, gm, start, goal, model_path, device, runs, max_iter, rrt_kw, ekw, adaptive=False):
    print(f"  {label:35s} ", end="", flush=True)
    costs = []; successes = []; histories = []; times = []; first_iters = []
    for _ in range(runs):
        t0 = time.perf_counter()
        if cls is DiffusionGuidedRRTStar:
            planner = cls(gm, start, goal, model_path=model_path, device=device, **ekw, **rrt_kw)
        else:
            planner = cls(gm, start, goal, **rrt_kw)

        if adaptive and cls is DiffusionGuidedRRTStar:
            r = plan_adaptive(planner, max_iter, p_start=0.1, p_end=0.5)
        else:
            r = plan_adaptive(planner, max_iter, p_start=0.3, p_end=0.3)
        ok = r["success"]; succ = r["path_length"] if ok else float("inf")
        costs.append(succ); successes.append(ok); histories.append(r["convergence"])
        if r["first_path_iter"]: first_iters.append(r["first_path_iter"])
        times.append((time.perf_counter()-t0)*1000)

    pls = [c for c in costs if c < float("inf")]
    fi_avg = np.mean(first_iters) if first_iters else 0
    print(f"succ={sum(successes)}/{runs}  cost={np.mean(pls):.2f}+/-{np.std(pls):.2f}  "
          f"iters={fi_avg:.0f}  time={np.mean(times):.0f}ms")

    n_steps = len(histories[0])
    agg = []
    for si in range(n_steps):
        it = histories[0][si][0]
        fc = [h[si][1] for h in histories if h[si][1] is not None]
        agg.append((it, float(np.mean(fc)) if fc else float("nan"),
                    float(np.std(fc)) if len(fc)>1 else 0.0))
    return {"success_rate": sum(successes)/runs,
            "mean_path_length": float(np.mean(pls)) if pls else float("nan"),
            "std_path_length": float(np.std(pls)) if len(pls)>1 else 0.0,
            "mean_time_ms": float(np.mean(times)),
            "mean_first_iter": fi_avg,
            "convergence": agg}


def _wall_h(m, row, gap_col, gap_width=2):
    m[row, :gap_col] = True; m[row, gap_col+gap_width:] = True


def main():
    repo = os.path.dirname(os.path.abspath(__file__))
    out_dir = os.path.join(repo, "experiments", "hattention_results")
    fig_dir = os.path.join(out_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    model_p = os.path.join(repo, "models", "final_32", "model_hattention.pt")
    device = "cuda"; runs, max_iter = 50, 2000
    random.seed(42); np.random.seed(42); torch.manual_seed(42)

    rrt_kw = dict(max_iter=max_iter, max_step=2.0, rewire_radius=5.0, goal_sample_rate=0.05)
    dg_adapt = dict(p_guidance=0.1, p_guidance_min=0.1, p_guidance_max=0.5,
                    p_guidance_gamma=0.0, ddim_steps=10, cache_size=200)

    maps = {}
    m1 = np.zeros((20,20), dtype=bool)
    _wall_h(m1,5,7,3); _wall_h(m1,10,12,2); _wall_h(m1,15,6,3)
    maps["narrow_passage"] = (m1, (3.0,2.0), (17.0,18.0))
    m2 = np.zeros((20,20), dtype=bool)
    _wall_h(m2,3,14,3); _wall_h(m2,7,3,3); _wall_h(m2,11,14,3); _wall_h(m2,16,5,3)
    maps["maze"] = (m2, (2.0,2.0), (18.0,18.0))
    ch = [3,6,9,12,15,17]
    m3 = np.ones((20,20), dtype=bool)
    for i,c in enumerate(ch):
        if i%2==0:
            for r in range(1,19): m3[r,c]=False
        else:
            for r in range(18,0,-1): m3[r,c]=False
    for c in range(ch[0],ch[-1]+1):
        if c not in ch: m3[1,c]=False; m3[18,c]=False
    maps["extreme_narrow"] = (m3, (float(ch[0]),1.0), (float(ch[-1]),18.0))

    if not os.path.exists(model_p):
        print(f"Model not found: {model_p}, using original model_best.pt")
        model_p = os.path.join(repo, "models", "final_32", "model_best.pt")
        dg_adapt = dict(p_guidance=0.1, p_guidance_min=0.1, p_guidance_max=0.5,
                        p_guidance_gamma=0.0, ddim_steps=10, cache_size=200)

    print(f"Device: {device}")
    print(f"Model: {model_p} (exists={os.path.exists(model_p)})")
    print()

    configs = [
        ("RRT* (baseline)", RRTStarBase, "", {}, False),
        ("Informed RRT*", InformedRRTStar, "", {}, False),
        ("DG-RRT* attention (p=0.1->0.5)", DiffusionGuidedRRTStar, model_p, dg_adapt, True),
    ]

    all_r = {}
    for mname, (arr, s, g) in maps.items():
        gm = GridMap(arr); all_r[mname] = {}
        print(f"[{mname}]")
        for label, cls, mpath, ekw, adapt in configs:
            all_r[mname][label] = run_trials(label, cls, gm, s, g, mpath, device, runs, max_iter, rrt_kw, ekw, adaptive=adapt)

    # Table
    print(f"\n{'='*90}")
    print("## Final Results: Attention UNet + Adaptive Sampling")
    print(f"{'='*90}\n")
    print("| Map | Planner | Succ% | Avg Cost | Avg Iters | Time(ms) | Gap vs Inf |")
    print("|-----|---------|------:|---------:|----------:|---------:|-----------:|")
    for mname in maps:
        ri = all_r[mname]["Informed RRT*"]; bl = ri["mean_path_length"]
        for vi, (label, _, _, _, _) in enumerate(configs):
            r = all_r[mname][label]
            gap = (r["mean_path_length"]-bl)/bl*100 if "Informed" not in label else 0.0
            gs = f"{gap:+.2f}%" if "Informed" not in label else "--"
            print(f"| {mname if vi==0 else '':15s} | {label:35s} | {r['success_rate']*100:.0f}% | "
                  f"{r['mean_path_length']:.2f} | {r['mean_first_iter']:.0f} | "
                  f"{r['mean_time_ms']:.0f} | {gs} |")

    # Iteration improvement analysis
    print(f"\n## Iteration Speedup vs RRT*\n")
    for mname in maps:
        r_base = all_r[mname]["RRT* (baseline)"]
        r_dg = all_r[mname]["DG-RRT* attention (p=0.1->0.5)"]
        iter_improve = (r_base["mean_first_iter"] - r_dg["mean_first_iter"]) / r_base["mean_first_iter"] * 100
        print(f"  {mname:20s}: {r_dg['mean_first_iter']:.0f} vs {r_base['mean_first_iter']:.0f} ({iter_improve:+.1f}%)")

    # Verdict
    print(f"\n## Verdict\n")
    all_iter_ok = True; all_cost_ok = True
    for mname in maps:
        r_base = all_r[mname]["RRT* (baseline)"]
        r_dg = all_r[mname]["DG-RRT* attention (p=0.1->0.5)"]
        ri = all_r[mname]["Informed RRT*"]
        iter_imp = (r_base["mean_first_iter"] - r_dg["mean_first_iter"]) / r_base["mean_first_iter"] * 100
        cost_gap = abs((r_dg["mean_path_length"] - ri["mean_path_length"]) / ri["mean_path_length"] * 100)
        if iter_imp < 15: all_iter_ok = False
        if mname == "extreme_narrow" and cost_gap >= 2.0: all_cost_ok = False
        i_flag = "OK" if iter_imp >= 15 else "FAIL"
        c_flag = "OK" if not (mname == "extreme_narrow" and cost_gap >= 2.0) else "FAIL"
        print(f"  {mname:20s}: iter_improve={iter_imp:+.1f}% [{i_flag}]  cost_gap={cost_gap:.2f}% [{c_flag}]")

    if all_iter_ok and all_cost_ok:
        print("\n  MULTI-DIMENSIONAL TARGET ACHIEVED!")
    else:
        print(f"\n  Targets not fully met. iter_ok={all_iter_ok}, cost_ok={all_cost_ok}")

    # Convergence plots
    colors = {"RRT* (baseline)": "#1f77b4", "Informed RRT*": "#ff7f0e",
              "DG-RRT* attention (p=0.1->0.5)": "#d62728"}
    for mname in maps:
        fig, ax = plt.subplots(figsize=(9, 5.5))
        for label, _, _, _, _ in configs:
            conv = all_r[mname][label]["convergence"]
            xs, ys, ss = zip(*[(c[0], c[1], c[2]) for c in conv if not np.isnan(c[1])])
            c = colors.get(label, "#333")
            ax.plot(xs, ys, color=c, linewidth=1.8, label=label)
            ax.fill_between(xs, [y-s for y,s in zip(ys,ss)], [y+s for y,s in zip(ys,ss)], color=c, alpha=0.1)
        ax.set_xlabel("Iteration"); ax.set_ylabel("Best path length")
        ax.set_title(f"Convergence - {mname} (Attention UNet + Adaptive p)")
        ax.legend(fontsize=8); ax.grid(True, alpha=0.3); fig.tight_layout()
        fig.savefig(os.path.join(fig_dir, f"conv_{mname}.png"), dpi=150); plt.close(fig)

    json.dump({"maps": {m: {l: {k: v for k, v in all_r[m][l].items() if k != "convergence"}
                           for l in all_r[m]} for m in maps}},
              open(os.path.join(out_dir, "results.json"), "w"), indent=2, default=str)
    print(f"\nDone. -> {out_dir}")


if __name__ == "__main__":
    main()
