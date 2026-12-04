"""Focused comparison on 3 hard maps: p_guidance=0.05 vs p_guidance=0.3.

RRT* | Informed RRT* | DG-RRT* old (p=0.05) | DG-RRT* new (p=0.3)
"""

from __future__ import annotations

import json
import math
import os
import random
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.collision import is_collision_free_edge, is_collision_free_point
from utils.geometry import euclidean_distance, steer
from utils.grid_map import GridMap
from planners.rrt_star_base import Node, RRTStarBase
from planners.diffusion_guided_rrt_star import DiffusionGuidedRRTStar

Point = Tuple[float, float]
Path = List[Point]


def _wall_h(m, row, gap_col, gap_width=2):
    m[row, :gap_col] = True
    m[row, gap_col + gap_width:] = True


class InformedRRTStar(RRTStarBase):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.c_best = float("inf")
        self._c_min = euclidean_distance(self.start, self.goal)
        self._x_center = ((self.start[0] + self.goal[0]) / 2, (self.start[1] + self.goal[1]) / 2)
        self._theta = math.atan2(self.goal[1] - self.start[1], self.goal[0] - self.start[0])

    def _random_sample(self):
        if self.c_best < float("inf") and random.random() < 0.5:
            pt = self._sample_ellipse()
            if pt is not None:
                return pt
        return super()._random_sample()

    def _sample_ellipse(self):
        a1 = self.c_best / 2
        a2 = math.sqrt(max(a1 * a1 - (self._c_min / 2) ** 2, 1e-12))
        for _ in range(100):
            r = math.sqrt(random.random())
            angle = random.random() * 2 * math.pi
            ux, uy = r * math.cos(angle) * a1, r * math.sin(angle) * a2
            c, s = math.cos(self._theta), math.sin(self._theta)
            x, y = ux * c - uy * s + self._x_center[0], ux * s + uy * c + self._x_center[1]
            if is_collision_free_point(x, y, self.grid_map):
                return (x, y)
        return None


def plan_with_convergence(planner, max_iter, check_every=100):
    planner.nodes = [Node(planner.start[0], planner.start[1], parent=None, cost=0.0)]
    gm = planner.grid_map
    convergence = []
    first_path_iter = None
    best_cost = float("inf")
    best_goal_node = None

    if isinstance(planner, DiffusionGuidedRRTStar):
        planner.guidance_samples_used = 0
        planner.cache_refreshes = 0
        planner.path_improvements = 0
        planner.current_p_guidance = planner.p_guidance_min
        planner.cache.clear()
        planner.cache_condition_hash = -1
        planner.best_cost_this_run = float("inf")

    t_start = time.perf_counter()

    for i in range(max_iter):
        sample = planner._random_sample()
        nearest = planner._nearest(planner.nodes, sample)
        new_pt = steer(nearest.pt, sample, planner.max_step)
        if new_pt == nearest.pt:
            if (i + 1) % check_every == 0:
                convergence.append((i + 1, best_cost if best_cost < float("inf") else None))
            continue
        if not is_collision_free_edge(nearest.pt, new_pt, gm):
            if (i + 1) % check_every == 0:
                convergence.append((i + 1, best_cost if best_cost < float("inf") else None))
            continue

        new_node = Node(new_pt[0], new_pt[1], parent=nearest,
                        cost=nearest.cost + euclidean_distance(nearest.pt, new_pt))
        near_nodes = planner._near_nodes(new_node)
        planner._choose_parent(new_node, near_nodes)
        planner.nodes.append(new_node)
        planner._rewire(new_node, near_nodes)

        dg = euclidean_distance(new_node.pt, planner.goal)
        if dg < planner.max_step and is_collision_free_edge(new_node.pt, planner.goal, gm):
            c = new_node.cost + dg
            if c < best_cost:
                best_cost = c
                best_goal_node = Node(planner.goal[0], planner.goal[1], parent=new_node, cost=c)
                if first_path_iter is None:
                    first_path_iter = i + 1
                if isinstance(planner, DiffusionGuidedRRTStar):
                    planner.best_cost_this_run = best_cost
                    planner.current_p_guidance = min(planner.p_guidance_max,
                                                     planner.current_p_guidance + planner.p_guidance_gamma)
                    planner.path_improvements += 1

        if isinstance(planner, InformedRRTStar) and best_cost < float("inf"):
            planner.c_best = best_cost

        if (i + 1) % check_every == 0:
            convergence.append((i + 1, best_cost if best_cost < float("inf") else None))

    elapsed_ms = (time.perf_counter() - t_start) * 1000
    path = []
    if best_goal_node is not None:
        cur = best_goal_node
        while cur is not None:
            path.append((cur.x, cur.y))
            cur = cur.parent
        path.reverse()
    return {"success": best_cost < float("inf"), "path": path,
            "path_length": best_cost if best_cost < float("inf") else None,
            "time_ms": elapsed_ms, "first_path_iter": first_path_iter, "convergence": convergence}


def run_trials(label, variant, gm, start, goal, model_path, device, runs, max_iter, rrt_kw, dg_kw):
    print(f"  {label:24s} ", end="", flush=True)
    results = []
    succ = 0
    for _ in range(runs):
        if variant == "RRT*":
            p = RRTStarBase(gm, start, goal, **rrt_kw)
        elif variant == "Informed":
            p = InformedRRTStar(gm, start, goal, **rrt_kw)
        else:
            p = DiffusionGuidedRRTStar(gm, start, goal, model_path=model_path, device=device, **dg_kw, **rrt_kw)
        r = plan_with_convergence(p, max_iter)
        results.append(r)
        if r["success"]:
            succ += 1

    pls = [r["path_length"] for r in results if r["success"]]
    ts = [r["time_ms"] for r in results]
    fis = [r["first_path_iter"] for r in results if r["first_path_iter"] is not None]

    n_steps = len(results[0]["convergence"])
    agg_conv = []
    for si in range(n_steps):
        it = results[0]["convergence"][si][0]
        costs = [r["convergence"][si][1] for r in results if r["convergence"][si][1] is not None]
        agg_conv.append((it, float(np.mean(costs)) if costs else float("nan"),
                         float(np.std(costs)) if len(costs) > 1 else 0.0))

    print(f"succ={succ/runs:.2f}  len={np.mean(pls):.2f}+/-{np.std(pls):.2f}  "
          f"time={np.mean(ts):.0f}ms  1st={np.mean(fis):.0f}")
    return {"success_rate": succ / runs, "mean_path_length": float(np.mean(pls)) if pls else float("nan"),
            "std_path_length": float(np.std(pls)) if len(pls) > 1 else 0.0,
            "mean_time_ms": float(np.mean(ts)), "mean_first_path_iter": float(np.mean(fis)) if fis else float("nan"),
            "convergence": agg_conv}


def main():
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out_dir = os.path.join(repo, "experiments", "p_guidance_0.3")
    fig_dir = os.path.join(out_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    model_old = os.path.join(repo, "models", "checkpoints", "model_final.pt")
    model_new = os.path.join(repo, "models", "checkpoints_informed", "model_final.pt")
    device = "cuda"

    random.seed(42)
    np.random.seed(42)

    # 3 hard maps
    maps = {}
    m3 = np.zeros((20, 20), dtype=bool)
    _wall_h(m3, row=5, gap_col=7, gap_width=3)
    _wall_h(m3, row=10, gap_col=12, gap_width=2)
    _wall_h(m3, row=15, gap_col=6, gap_width=3)
    maps["narrow_passage"] = (m3, (3.0, 2.0), (17.0, 18.0))

    m4 = np.zeros((20, 20), dtype=bool)
    _wall_h(m4, row=3, gap_col=14, gap_width=3)
    _wall_h(m4, row=7, gap_col=3, gap_width=3)
    _wall_h(m4, row=11, gap_col=14, gap_width=3)
    _wall_h(m4, row=16, gap_col=5, gap_width=3)
    maps["maze"] = (m4, (2.0, 2.0), (18.0, 18.0))

    m5 = np.ones((20, 20), dtype=bool)
    ch_cols = [3, 6, 9, 12, 15, 17]
    for i, c in enumerate(ch_cols):
        if i % 2 == 0:
            for r in range(1, 19):
                m5[r, c] = False
        else:
            for r in range(18, 0, -1):
                m5[r, c] = False
    for c in range(ch_cols[0], ch_cols[-1] + 1):
        if c not in ch_cols:
            m5[1, c] = False
            m5[18, c] = False
    maps["extreme_narrow"] = (m5, (float(ch_cols[0]), 1.0), (float(ch_cols[-1]), 18.0))

    runs, max_iter = 50, 2000
    rrt_kw = dict(max_iter=max_iter, max_step=2.0, rewire_radius=5.0, goal_sample_rate=0.05)

    print(f"Maps: {list(maps.keys())}")
    print(f"Runs: {runs}, max_iter: {max_iter}, device: {device}")
    print(f"Old model (p=0.05): {model_old}")
    print(f"New model (p=0.30): {model_new}\n")

    all_r = {}

    for mname, (arr, s, g) in maps.items():
        gm = GridMap(arr)
        all_r[mname] = {}
        print(f"[{mname}]")

        all_r[mname]["RRT* (baseline)"] = run_trials(
            "RRT* (baseline)", "RRT*", gm, s, g, "", device, runs, max_iter, rrt_kw, {})

        all_r[mname]["Informed RRT*"] = run_trials(
            "Informed RRT*", "Informed", gm, s, g, "", device, runs, max_iter, rrt_kw, {})

        all_r[mname]["DG-RRT* old (p=0.05)"] = run_trials(
            "DG-RRT* old (p=0.05)", "DG", gm, s, g, model_old, device, runs, max_iter, rrt_kw,
            dict(p_guidance=0.05, p_guidance_min=0.05, p_guidance_max=0.05, p_guidance_gamma=0.0,
                 ddim_steps=5, cache_size=200))

        all_r[mname]["DG-RRT* new (p=0.30)"] = run_trials(
            "DG-RRT* new (p=0.30)", "DG", gm, s, g, model_new, device, runs, max_iter, rrt_kw,
            dict(p_guidance=0.3, p_guidance_min=0.3, p_guidance_max=0.3, p_guidance_gamma=0.0,
                 ddim_steps=5, cache_size=200))

    # Table
    algos = list(all_r[mname].keys())
    print("\n## Results Summary\n")
    hdr = "| Map | Algorithm | Succ. Rate | Mean Path Length | Time (ms) | 1st Iter |"
    sep = "|-----|-----------|-----------:|-----------------:|----------:|---------:|"
    print(hdr)
    print(sep)
    for mname in maps:
        for vi, algo in enumerate(algos):
            r = all_r[mname][algo]
            pl = f"{r['mean_path_length']:.2f} +/- {r['std_path_length']:.2f}"
            print(f"| {mname if vi == 0 else '':15s} | {algo:24s} | {r['success_rate']:.2f} | "
                  f"{pl:17s} | {r['mean_time_ms']:.0f} | {r['mean_first_path_iter']:.0f} |")

    # Convergence curves
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"RRT* (baseline)": "#1f77b4", "Informed RRT*": "#ff7f0e",
              "DG-RRT* old (p=0.05)": "#2ca02c", "DG-RRT* new (p=0.30)": "#d62728"}

    for mname in maps:
        fig, ax = plt.subplots(figsize=(9, 5.5))
        for algo in algos:
            conv = all_r[mname][algo]["convergence"]
            xs, ys, ss = zip(*[(c[0], c[1], c[2]) for c in conv if not np.isnan(c[1])])
            c = colors.get(algo, "#333")
            ax.plot(xs, ys, color=c, linewidth=1.8, label=algo)
            ax.fill_between(xs, [y - s for y, s in zip(ys, ss)], [y + s for y, s in zip(ys, ss)],
                            color=c, alpha=0.12)
        ax.set_xlabel("Iteration"); ax.set_ylabel("Best path length")
        ax.set_title(f"Convergence - {mname} (p=0.05 vs p=0.30)")
        ax.legend(fontsize=8); ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(fig_dir, f"conv_{mname}.png"), dpi=150)
        plt.close(fig)

    # JSON
    serial = {"maps": {}, "config": {"runs": runs, "max_iter": max_iter, "seed": 42}}
    for mname in maps:
        serial["maps"][mname] = {}
        for algo in algos:
            r = all_r[mname][algo]
            serial["maps"][mname][algo] = {k: v for k, v in r.items() if k != "convergence"}
            serial["maps"][mname][algo]["convergence"] = [(int(i), float(m), float(s))
                                                          for i, m, s in r["convergence"]]
    jp = os.path.join(out_dir, "results.json")
    with open(jp, "w", encoding="utf-8") as f:
        json.dump(serial, f, indent=2, default=str)

    # Conclusions
    print("\n## Path Length Delta vs Informed RRT*\n")
    for mname in maps:
        ri = all_r[mname]["Informed RRT*"]
        bl = ri["mean_path_length"]
        for algo in algos:
            if algo == "Informed RRT*":
                continue
            ra = all_r[mname][algo]
            d = (ra["mean_path_length"] - bl) / bl * 100
            w = "OK" if abs(d) <= 1.0 else "!!"
            print(f"  {mname:20s} | {algo:24s} | delta={d:+.2f}% [{w}]")

    print(f"\nDone. Figures: {fig_dir}/, Results: {jp}")


if __name__ == "__main__":
    main()
