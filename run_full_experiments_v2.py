"""Step 4: Full reproduction experiments.
RRT*, Informed RRT*, DG-RRT* on 3 standard maps, 50 runs x 2000 iterations.
Uses v2 model (FiLM condition) if available, falls back to v1.
Generates: Table 1, Figure 4 (convergence curves + error bands), Figure 5 (heatmaps).
"""

from __future__ import annotations

import json, math, os, random, sys, time
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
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
REPO = os.path.dirname(os.path.abspath(__file__))

# ============================================================================
# RRT* variants
# ============================================================================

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

# ============================================================================
# Plan with convergence tracking
# ============================================================================

def plan_with_convergence(planner, max_iter, check_every=100):
    planner.nodes = [Node(planner.start[0], planner.start[1], parent=None, cost=0.0)]
    gm = planner.grid_map
    convergence = []; best_cost = float("inf"); best_goal = None

    if isinstance(planner, DiffusionGuidedRRTStar):
        planner.guidance_samples_used = 0; planner.cache_refreshes = 0
        planner.path_improvements = 0
        planner.current_p_guidance = planner.p_guidance_min
        planner.c_best = float("inf")
        planner.best_cost_this_run = float("inf")
        planner.cache.clear(); planner.cache_condition_hash = -1

    for i in range(max_iter):
        sample = planner._random_sample()
        nearest = planner._nearest(planner.nodes, sample)
        new_pt = steer(nearest.pt, sample, planner.max_step)
        if new_pt == nearest.pt:
            if (i+1)%check_every==0:
                convergence.append((i+1, best_cost if best_cost<float("inf") else None))
            continue
        if not is_collision_free_edge(nearest.pt, new_pt, gm):
            if (i+1)%check_every==0:
                convergence.append((i+1, best_cost if best_cost<float("inf") else None))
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
                if isinstance(planner, DiffusionGuidedRRTStar):
                    planner.best_cost_this_run = best_cost; planner.c_best = best_cost
                    planner.current_p_guidance = min(planner.p_guidance_max,
                        planner.current_p_guidance + planner.p_guidance_gamma)
                    planner.path_improvements += 1
        if isinstance(planner, InformedRRTStar) and best_cost<float("inf"):
            planner.c_best = best_cost
        if (i+1)%check_every==0:
            convergence.append((i+1, best_cost if best_cost<float("inf") else None))

    path = []
    if best_goal is not None:
        cur = best_goal
        while cur: path.append((cur.x, cur.y)); cur = cur.parent
        path.reverse()
    return {"success": best_cost<float("inf"), "path_length": best_cost if best_cost<float("inf") else None,
            "convergence": convergence}

def run_trials(label, cls, gm, start, goal, model_path, device, runs, max_iter, rrt_kw, ekw):
    print(f"  {label:28s} ", end="", flush=True)
    costs = []; histories = []; times = []; first_sol_iters = []
    for run_idx in range(runs):
        t0 = time.perf_counter()
        if cls is DiffusionGuidedRRTStar:
            planner = cls(gm, start, goal, model_path=model_path, device=device, **ekw, **rrt_kw)
        else:
            planner = cls(gm, start, goal, **rrt_kw)
        r = plan_with_convergence(planner, max_iter, check_every=100)
        ok = r["success"]; succ = r["path_length"] if ok else float("inf")
        costs.append(succ); histories.append(r["convergence"])
        times.append((time.perf_counter()-t0)*1000)

        # First solution iteration
        for it, cost in r["convergence"]:
            if cost is not None and cost < float("inf"):
                first_sol_iters.append(it)
                break

    pls = [c for c in costs if c < float("inf")]
    mean_fsi = np.mean(first_sol_iters) if first_sol_iters else float("inf")
    print(f"succ={sum(1 for c in costs if c<float('inf'))}/{runs}  "
          f"len={np.mean(pls):.2f}+/-{np.std(pls):.2f}  "
          f"first_sol={mean_fsi:.0f}  time={np.mean(times):.0f}ms")

    n_steps = len(histories[0])
    agg = []
    for si in range(n_steps):
        it = histories[0][si][0]
        fc = [h[si][1] for h in histories if h[si][1] is not None]
        agg.append((it, float(np.mean(fc)) if fc else float("nan"),
                    float(np.std(fc)) if len(fc)>1 else 0.0))
    return {
        "success_rate": sum(1 for c in costs if c<float("inf"))/runs,
        "mean_path_length": float(np.mean(pls)) if pls else float("nan"),
        "std_path_length": float(np.std(pls)) if len(pls)>1 else 0.0,
        "mean_time_ms": float(np.mean(times)),
        "mean_first_sol_iter": float(mean_fsi) if first_sol_iters else float("nan"),
        "convergence": agg,
    }

# ============================================================================
# Map definitions
# ============================================================================

def _wall_h(m, row, gap_col, gap_width=2):
    m[row, :gap_col] = True; m[row, gap_col+gap_width:] = True

def build_maps():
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
    return maps

# ============================================================================
# Main
# ============================================================================

def main():
    out_dir = os.path.join(REPO, "experiments", "reproduction_v2")
    fig_dir = os.path.join(out_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    # Auto-select best model
    model_v2 = os.path.join(REPO, "models", "final_32_v2", "model_best.pt")
    model_v1 = os.path.join(REPO, "models", "final_32", "model_best.pt")
    if os.path.exists(model_v2):
        model_p = model_v2
        print(f"Using v2 model (FiLM): {model_p}")
    else:
        model_p = model_v1
        print(f"Using v1 model (no FiLM): {model_p}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    runs, max_iter = 50, 2000
    seed = 42
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)

    rrt_kw = dict(max_iter=max_iter, max_step=2.0, rewire_radius=5.0, goal_sample_rate=0.05)
    dg_kw = dict(p_guidance=0.3, p_guidance_min=0.3, p_guidance_max=0.3,
                 p_guidance_gamma=0.0, cache_size=200)

    maps = build_maps()

    configs = [
        ("RRT*", RRTStarBase, "", {}),
        ("Informed RRT*", InformedRRTStar, "", {}),
        ("DG-RRT* (Ours)", DiffusionGuidedRRTStar, model_p, dg_kw),
    ]

    all_r = {}
    for mname, (arr, s, g) in maps.items():
        gm = GridMap(arr); all_r[mname] = {}
        print(f"\n[{mname}]")
        for label, cls, mpath, ekw in configs:
            all_r[mname][label] = run_trials(label, cls, gm, s, g, mpath, device, runs, max_iter, rrt_kw, ekw)

    # ================================================================
    # Table 1
    # ================================================================
    print("\n" + "="*80)
    print("Table 1: Experimental Results (50 runs x 2000 iterations)")
    print("="*80)
    print(f"{'Map':<18} {'Planner':<16} {'Succ':>5} {'Path Cost':>18} {'Time(ms)':>10} {'1st Sol':>10} {'Gap':>8}")
    print("-"*85)
    for mname in maps:
        ri = all_r[mname]["Informed RRT*"]; bl = ri["mean_path_length"]
        for vi, (label, _, _, _) in enumerate(configs):
            r = all_r[mname][label]
            gap = (r["mean_path_length"]-bl)/bl*100 if "Informed" not in label else 0.0
            gs = f"{gap:+.2f}%" if "Informed" not in label else "--"
            mdisplay = mname if vi==0 else ""
            print(f"{mdisplay:<18} {label:<16} {r['success_rate']:4.0%}  "
                  f"{r['mean_path_length']:6.2f}+/-{r['std_path_length']:.2f}  "
                  f"{r['mean_time_ms']:7.0f}  {r.get('mean_first_sol_iter',0):7.0f}  {gs:>8}")

    # ================================================================
    # Figure 4: Convergence Curves
    # ================================================================
    print("\nGenerating Figure 4 (convergence curves)...")
    colors = {"RRT*": "#6B7280", "Informed RRT*": "#1F2937", "DG-RRT* (Ours)": "#2563EB"}
    styles = {"RRT*": "--", "Informed RRT*": ":", "DG-RRT* (Ours)": "-"}

    plt.rcParams.update({
        "font.family": "serif", "font.size": 11, "axes.titlesize": 13,
        "axes.labelsize": 12, "legend.fontsize": 9,
    })

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.patch.set_facecolor("white")
    titles = {"narrow_passage": "Narrow Passage", "maze": "Maze", "extreme_narrow": "Extreme Narrow"}

    x = np.arange(100, 2001, 100)  # check_every=100
    for idx, mname in enumerate(maps):
        ax = axes[idx]
        ax.set_facecolor("white")
        ax.grid(True, color="#E5E7EB", linewidth=0.4, alpha=0.8)
        ax.set_axisbelow(True)

        for label, _, _, _ in configs:
            conv = all_r[mname][label]["convergence"]
            xs, ys, ss = zip(*[(c[0], c[1], c[2]) for c in conv if not np.isnan(c[1])])
            c = colors[label]
            ax.plot(xs, ys, color=c, linestyle=styles[label], linewidth=1.8 if "Ours" in label else 1.2,
                   alpha=0.95, label=label)
            ax.fill_between(xs, [y-s for y,s in zip(ys,ss)], [y+s for y,s in zip(ys,ss)],
                           color=c, alpha=0.1, linewidth=0)

        ax.set_xlabel("Iteration")
        if idx==0: ax.set_ylabel("Path Cost")
        ax.set_title(titles[mname], fontweight="bold")
        ax.set_xlim(0, 2000); ax.legend(frameon=True, edgecolor="#D1D5DB", loc="upper right")

    fig.suptitle("Figure 4: Convergence Curves (50 runs, mean +/- 1 std)", fontweight="bold", y=1.01)
    fig.tight_layout(pad=2.0, rect=[0,0,1,0.96])
    fig.savefig(os.path.join(fig_dir, "figure4_convergence.png"), dpi=200, facecolor="white")
    fig.savefig(os.path.join(fig_dir, "figure4_convergence.pdf"), facecolor="white")
    plt.close(fig)

    # ================================================================
    # Figure 5: Heatmap Comparison (generated via separate script)
    # ================================================================
    print("Figure 4 saved. Run validate_heatmap_final.py for Figure 5.")

    # ================================================================
    # Save results
    # ================================================================
    serial = {"config": {"runs": runs, "max_iter": max_iter, "seed": seed, "model": model_p}, "maps": {}}
    for mname in maps:
        serial["maps"][mname] = {}
        for label, _, _, _ in configs:
            r = all_r[mname][label]
            serial["maps"][mname][label] = {
                "success_rate": r["success_rate"],
                "mean_path_length": r["mean_path_length"],
                "std_path_length": r["std_path_length"],
                "mean_time_ms": r["mean_time_ms"],
                "mean_first_sol_iter": r.get("mean_first_sol_iter", float("nan")),
            }
    with open(os.path.join(out_dir, "results.json"), "w") as f:
        json.dump(serial, f, indent=2, default=str)

    print(f"\nAll results saved to: {out_dir}")

if __name__ == "__main__":
    main()
