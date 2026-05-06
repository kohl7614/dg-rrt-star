"""Ablation experiment: RRT* vs Informed RRT* vs DG-RRT* with p=0.3.

Tests on 3 hard maps: narrow_passage, maze, extreme_narrow.
Tracks per-iteration best-cost history for convergence analysis.
"""

from __future__ import annotations

import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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
PathL = List[Point]

# ======================================================================
# Config
# ======================================================================

MAPS = ["narrow_passage", "maze", "extreme_narrow"]
RUNS = 50
ITERATIONS = 2000
DDIM_STEPS = 5
P_GUIDANCE = 0.3
SEED = 42

MODEL_NEW = "models/checkpoints_informed/model_final.pt"
MODEL_OLD = "models/checkpoints/model_final.pt"


# ======================================================================
# Informed RRT* (inline — no separate file)
# ======================================================================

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


# ======================================================================
# Benchmark maps
# ======================================================================

def _wall_h(m, row, gap_col, gap_width=2):
    m[row, :gap_col] = True
    m[row, gap_col + gap_width:] = True


def build_maps() -> Dict[str, Tuple[np.ndarray, Point, Point]]:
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

    ch_cols = [3, 6, 9, 12, 15, 17]
    m5 = np.ones((20, 20), dtype=bool)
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

    return maps


# ======================================================================
# Planning with per-iteration convergence tracking
# ======================================================================

def plan_with_history(planner, max_iter: int) -> Tuple[bool, float, List[float]]:
    """Run the RRT* loop for *max_iter* iterations, recording best cost at each step.

    Returns (success, final_best_cost, best_cost_history).
    best_cost_history[i] = best path cost achieved by iteration i+1 (inf if none yet).
    """
    planner.nodes = [Node(planner.start[0], planner.start[1], parent=None, cost=0.0)]
    gm = planner.grid_map
    best_cost = float("inf")
    best_goal_node = None
    history = []

    if isinstance(planner, DiffusionGuidedRRTStar):
        planner.guidance_samples_used = 0
        planner.cache_refreshes = 0
        planner.path_improvements = 0
        planner.current_p_guidance = planner.p_guidance_min
        planner.best_cost_this_run = float("inf")
        planner.cache.clear()
        planner.cache_condition_hash = -1

    for i in range(max_iter):
        sample = planner._random_sample()
        nearest = planner._nearest(planner.nodes, sample)
        new_pt = steer(nearest.pt, sample, planner.max_step)
        if new_pt == nearest.pt:
            history.append(best_cost if best_cost < float("inf") else float("inf"))
            continue
        if not is_collision_free_edge(nearest.pt, new_pt, gm):
            history.append(best_cost if best_cost < float("inf") else float("inf"))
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
                prev_best = best_cost
                best_cost = c
                best_goal_node = Node(planner.goal[0], planner.goal[1], parent=new_node, cost=c)
                if isinstance(planner, DiffusionGuidedRRTStar) and best_cost < prev_best:
                    planner.best_cost_this_run = best_cost
                    planner.current_p_guidance = min(
                        planner.p_guidance_max,
                        planner.current_p_guidance + planner.p_guidance_gamma)
                    planner.path_improvements += 1

        if isinstance(planner, InformedRRTStar) and best_cost < float("inf"):
            planner.c_best = best_cost

        history.append(best_cost if best_cost < float("inf") else float("inf"))

    return best_cost < float("inf"), best_cost, history


# ======================================================================
# Single-config trial runner
# ======================================================================

def run_config(label, cls, gm, start, goal, model_path, device, rrt_kw, extra_kw) -> Dict[str, Any]:
    """Run *RUNS* trials for one configuration and return aggregate stats."""
    print(f"  {label:28s} ", end="", flush=True)
    costs = []
    successes = []
    histories = []
    times = []

    for _ in range(RUNS):
        t0 = time.perf_counter()
        if cls is DiffusionGuidedRRTStar:
            planner = cls(gm, start, goal, model_path=model_path, device=device, **extra_kw, **rrt_kw)
        else:
            planner = cls(gm, start, goal, **rrt_kw)
        ok, cost, hist = plan_with_history(planner, ITERATIONS)
        elapsed = (time.perf_counter() - t0) * 1000
        times.append(elapsed)

        costs.append(cost if ok else float("inf"))
        successes.append(ok)
        histories.append(hist)

    n_ok = sum(successes)
    pl_vals = [c for c in costs if c < float("inf")]
    print(f"succ={n_ok}/{RUNS}  "
          f"len={np.mean(pl_vals):.2f}+/-{np.std(pl_vals):.2f}  "
          f"time={np.mean(times):.0f}ms")

    return {
        "costs": costs,
        "success": successes,
        "best_cost_histories": histories,
        "success_rate": n_ok / RUNS,
        "mean_path_length": float(np.mean(pl_vals)) if pl_vals else float("nan"),
        "std_path_length": float(np.std(pl_vals)) if len(pl_vals) > 1 else 0.0,
        "mean_time_ms": float(np.mean(times)),
        "std_time_ms": float(np.std(times)) if len(times) > 1 else 0.0,
    }


# ======================================================================
# Main
# ======================================================================

def main():
    repo = os.path.dirname(os.path.abspath(__file__))
    model_new = os.path.join(repo, MODEL_NEW)
    model_old = os.path.join(repo, MODEL_OLD)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    maps = build_maps()
    rrt_kw = dict(max_iter=ITERATIONS, max_step=2.0, rewire_radius=5.0, goal_sample_rate=0.05)
    dg_kw = dict(p_guidance=P_GUIDANCE, p_guidance_min=P_GUIDANCE,
                 p_guidance_max=P_GUIDANCE, p_guidance_gamma=0.0,
                 ddim_steps=DDIM_STEPS, cache_size=200)

    print(f"Device: {device}")
    print(f"Maps: {list(maps.keys())}, RUNS={RUNS}, ITERATIONS={ITERATIONS}")
    print(f"p_guidance={P_GUIDANCE}, ddim_steps={DDIM_STEPS}")
    print(f"New model: {model_new}")
    print(f"Old model: {model_old}  exists={Path(model_old).exists()}\n")

    all_data: Dict[str, Any] = {}

    for mname in MAPS:
        arr, s, g = maps[mname]
        gm = GridMap(arr)
        all_data[mname] = {}
        print(f"[{mname}]")

        # (a) RRT* baseline
        all_data[mname]["RRT*"] = run_config(
            "RRT*", RRTStarBase, gm, s, g, "", device, rrt_kw, {})

        # (b) Informed RRT*
        all_data[mname]["Informed RRT*"] = run_config(
            "Informed RRT*", InformedRRTStar, gm, s, g, "", device, rrt_kw, {})

        # (c) DG-RRT* new model
        all_data[mname]["DG-RRT* (new, p=0.3)"] = run_config(
            "DG-RRT* (new, p=0.3)", DiffusionGuidedRRTStar, gm, s, g, model_new, device, rrt_kw, dg_kw)

        # (d) DG-RRT* old model (if exists)
        if Path(model_old).exists():
            all_data[mname]["DG-RRT* (old, p=0.3)"] = run_config(
                "DG-RRT* (old, p=0.3)", DiffusionGuidedRRTStar, gm, s, g, model_old, device, rrt_kw, dg_kw)

    # Save raw JSON
    json_path = os.path.join(repo, "results_p03.json")

    # Build serialisable dict (truncate histories to save space — keep every 10th)
    serialisable = {"config": {"RUNS": RUNS, "ITERATIONS": ITERATIONS, "DDIM_STEPS": DDIM_STEPS,
                                "P_GUIDANCE": P_GUIDANCE, "SEED": SEED}}
    for mname in MAPS:
        serialisable[mname] = {}
        for algo, d in all_data[mname].items():
            serialisable[mname][algo] = {
                "costs": d["costs"],
                "success": d["success"],
                "success_rate": d["success_rate"],
                "mean_path_length": d["mean_path_length"],
                "std_path_length": d["std_path_length"],
                "mean_time_ms": d["mean_time_ms"],
                "best_cost_histories": d["best_cost_histories"],
            }

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(serialisable, f, indent=2, default=str)
    print(f"\nRaw data saved to {json_path}  ({os.path.getsize(json_path)/1024:.0f} KB)")

    # ==================================================================
    # Markdown table
    # ==================================================================
    algos = list(all_data[MAPS[0]].keys())
    print("\n## Results\n")
    hdr = "| Map | Algorithm | Success Rate | Mean Path Length | Time (ms) |"
    sep = "|-----|-----------|-------------:|-----------------:|----------:|"
    print(hdr)
    print(sep)
    for mname in MAPS:
        for vi, algo in enumerate(algos):
            r = all_data[mname][algo]
            pl = f"{r['mean_path_length']:.2f} +/- {r['std_path_length']:.2f}"
            print(f"| {mname if vi==0 else '':15s} | {algo:28s} | {r['success_rate']:.2f} | "
                  f"{pl:17s} | {r['mean_time_ms']:.0f} |")

    # ==================================================================
    # Delta vs Informed RRT*
    # ==================================================================
    print("\n## Path Length Delta vs Informed RRT*\n")
    for mname in MAPS:
        ri = all_data[mname]["Informed RRT*"]
        bl = ri["mean_path_length"]
        for algo in algos:
            if algo == "Informed RRT*":
                continue
            ra = all_data[mname][algo]
            d = (ra["mean_path_length"] - bl) / bl * 100
            w = "OK" if abs(d) <= 2.0 else "!!"
            print(f"  {mname:20s} | {algo:28s} | delta={d:+.2f}% [{w}]")

    # ==================================================================
    # Convergence curves
    # ==================================================================
    colors = {
        "RRT*": "#1f77b4",
        "Informed RRT*": "#ff7f0e",
        "DG-RRT* (new, p=0.3)": "#d62728",
        "DG-RRT* (old, p=0.3)": "#2ca02c",
    }

    for mname in MAPS:
        fig, ax = plt.subplots(figsize=(10, 6))
        for algo in algos:
            histories = all_data[mname][algo]["best_cost_histories"]
            # Compute mean best-cost at each iteration across runs (successful only)
            arr = np.array(histories, dtype=np.float64)  # (RUNS, ITERATIONS)
            mean_curve = []
            std_curve = []
            for j in range(arr.shape[1]):
                col = arr[:, j]
                finite = col[np.isfinite(col)]
                if len(finite) > 0:
                    mean_curve.append(float(np.mean(finite)))
                    std_curve.append(float(np.std(finite)) if len(finite) > 1 else 0.0)
                else:
                    mean_curve.append(float("nan"))
                    std_curve.append(0.0)
            xs = np.arange(1, ITERATIONS + 1)
            c = colors.get(algo, "#333")
            # Downsample for plotting (every 10th point)
            ds = 10
            ax.plot(xs[::ds], mean_curve[::ds], color=c, linewidth=1.8, label=algo, alpha=0.9)
            ax.fill_between(xs[::ds],
                            [m - s for m, s in zip(mean_curve[::ds], std_curve[::ds])],
                            [m + s for m, s in zip(mean_curve[::ds], std_curve[::ds])],
                            color=c, alpha=0.10)
        ax.set_xlabel("Iteration")
        ax.set_ylabel("Mean best path length")
        ax.set_title(f"Convergence — {mname}  (p=0.3)")
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(repo, f"convergence_p03_{mname}.png"), dpi=150)
        plt.close(fig)
        print(f"  Figure saved -> convergence_p03_{mname}.png")

    print("\nDone.")


if __name__ == "__main__":
    main()
