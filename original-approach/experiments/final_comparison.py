"""Final comparison: RRT* vs Informed RRT* vs DG-RRT* (old) vs DG-RRT* (new).

Compares 4 algorithms across 6 benchmark maps, 50 runs each.
Outputs markdown tables and convergence curves to ``experiments/final_comparison/``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from collections import defaultdict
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


# ======================================================================
# Benchmark maps (same as run_comparison.py)
# ======================================================================


def _wall_h(m: np.ndarray, row: int, gap_col: int, gap_width: int = 2) -> None:
    m[row, :gap_col] = True
    m[row, gap_col + gap_width:] = True


def _wall_v(m: np.ndarray, col: int, gap_row: int, gap_width: int = 2) -> None:
    m[:gap_row, col] = True
    m[gap_row + gap_width:, col] = True


def build_benchmark_maps(seed: int = 42) -> Dict[str, Tuple[np.ndarray, Point, Point]]:
    rng = np.random.default_rng(seed)
    maps: Dict[str, Tuple[np.ndarray, Point, Point]] = {}

    # empty (20x20)
    m0 = np.zeros((20, 20), dtype=bool)
    maps["empty"] = (m0, (2.0, 2.0), (17.0, 17.0))

    # simple (20x20)
    m1 = np.zeros((20, 20), dtype=bool)
    m1[5:8, 5:15] = True
    m1[12:15, 5:15] = True
    maps["simple"] = (m1, (2.0, 2.0), (17.0, 17.0))

    # cluttered (20x20)
    m2 = np.zeros((20, 20), dtype=bool)
    for _ in range(15):
        cx, cy = rng.integers(1, 17), rng.integers(1, 17)
        w, h = rng.integers(2, 5), rng.integers(2, 5)
        m2[cy: cy + h, cx: cx + w] = True
    for dx in range(-1, 2):
        for dy in range(-1, 2):
            if 0 <= 1 + dx < 20 and 0 <= 1 + dy < 20:
                m2[1 + dy, 1 + dx] = False
            if 0 <= 18 + dx < 20 and 0 <= 18 + dy < 20:
                m2[18 + dy, 18 + dx] = False
    maps["cluttered"] = (m2, (1.5, 1.5), (18.5, 18.5))

    # narrow_passage (20x20)
    m3 = np.zeros((20, 20), dtype=bool)
    _wall_h(m3, row=5, gap_col=7, gap_width=3)
    _wall_h(m3, row=10, gap_col=12, gap_width=2)
    _wall_h(m3, row=15, gap_col=6, gap_width=3)
    maps["narrow_passage"] = (m3, (3.0, 2.0), (17.0, 18.0))

    # maze (20x20)
    m4 = np.zeros((20, 20), dtype=bool)
    _wall_h(m4, row=3, gap_col=14, gap_width=3)
    _wall_h(m4, row=7, gap_col=3, gap_width=3)
    _wall_h(m4, row=11, gap_col=14, gap_width=3)
    _wall_h(m4, row=16, gap_col=5, gap_width=3)
    maps["maze"] = (m4, (2.0, 2.0), (18.0, 18.0))

    # extreme_narrow (20x20)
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
    maps["extreme_narrow"] = (m5, (float(ch_cols[0]), 1.0),
                               (float(ch_cols[-1]), 18.0))

    return maps


# ======================================================================
# Informed RRT* (ellipse sampling)
# ======================================================================


class InformedRRTStar(RRTStarBase):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.c_best: float = float("inf")
        self._c_min: float = euclidean_distance(self.start, self.goal)
        self._x_center: Point = (
            (self.start[0] + self.goal[0]) / 2.0,
            (self.start[1] + self.goal[1]) / 2.0,
        )
        self._theta: float = math.atan2(
            self.goal[1] - self.start[1],
            self.goal[0] - self.start[0],
        )

    def _random_sample(self) -> Point:
        if self.c_best < float("inf") and random.random() < 0.5:
            pt = self._sample_ellipse()
            if pt is not None:
                return pt
        return super()._random_sample()

    def _sample_ellipse(self) -> Optional[Point]:
        a1 = self.c_best / 2.0
        a2 = math.sqrt(max(a1 * a1 - (self._c_min / 2.0) ** 2, 1e-12))
        for _ in range(100):
            r = math.sqrt(random.random())
            angle = random.random() * 2.0 * math.pi
            ux = r * math.cos(angle) * a1
            uy = r * math.sin(angle) * a2
            cos_t, sin_t = math.cos(self._theta), math.sin(self._theta)
            x = ux * cos_t - uy * sin_t + self._x_center[0]
            y = ux * sin_t + uy * cos_t + self._x_center[1]
            if is_collision_free_point(x, y, self.grid_map):
                return (x, y)
        return None


# ======================================================================
# Planning with convergence tracking
# ======================================================================


def plan_with_convergence(
    planner: RRTStarBase,
    max_iter: int,
    check_every: int = 100,
) -> Dict[str, Any]:
    """Run RRT* while recording convergence. Updates adaptive guidance for DG-RRT*."""
    planner.nodes = [Node(planner.start[0], planner.start[1], parent=None, cost=0.0)]
    gm = planner.grid_map
    convergence: List[Tuple[int, Optional[float]]] = []
    first_path_iter: Optional[int] = None
    best_cost = float("inf")
    best_goal_node: Optional[Node] = None

    # Reset DG state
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
            _record_convergence(i, check_every, convergence, best_cost)
            continue

        if not is_collision_free_edge(nearest.pt, new_pt, gm):
            _record_convergence(i, check_every, convergence, best_cost)
            continue

        new_node = Node(
            new_pt[0], new_pt[1],
            parent=nearest,
            cost=nearest.cost + euclidean_distance(nearest.pt, new_pt),
        )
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
                best_goal_node = Node(
                    planner.goal[0], planner.goal[1],
                    parent=new_node, cost=c,
                )
                if first_path_iter is None:
                    first_path_iter = i + 1

                # Adaptive guidance for DG-RRT*
                if isinstance(planner, DiffusionGuidedRRTStar) and best_cost < prev_best:
                    planner.best_cost_this_run = best_cost
                    prev_p = planner.current_p_guidance
                    planner.current_p_guidance = min(
                        planner.p_guidance_max,
                        planner.current_p_guidance + planner.p_guidance_gamma,
                    )
                    if planner.current_p_guidance > prev_p + 1e-9:
                        planner.path_improvements += 1

        # Update informed-set bound
        if isinstance(planner, InformedRRTStar) and best_cost < float("inf"):
            planner.c_best = best_cost

        _record_convergence(i, check_every, convergence, best_cost)

    elapsed_ms = (time.perf_counter() - t_start) * 1000.0

    path: Path = []
    if best_goal_node is not None:
        cur: Optional[Node] = best_goal_node
        while cur is not None:
            path.append((cur.x, cur.y))
            cur = cur.parent
        path.reverse()

    return {
        "success": best_cost < float("inf"),
        "path": path,
        "path_length": best_cost if best_cost < float("inf") else None,
        "time_ms": elapsed_ms,
        "first_path_iter": first_path_iter,
        "convergence": convergence,
    }


def _record_convergence(i, every, convergence, best_cost):
    if (i + 1) % every == 0:
        convergence.append((i + 1, best_cost if best_cost < float("inf") else None))


# ======================================================================
# Experiment runner
# ======================================================================


def run_experiment(
    variant: str,
    gm: GridMap,
    start: Point,
    goal: Point,
    model_path: str,
    device: str,
    runs: int,
    max_iter: int,
    check_every: int,
    rrt_kwargs: Dict[str, Any],
    dg_kwargs: Dict[str, Any],
) -> Dict[str, Any]:
    """Run *runs* trials, aggregate convergence curves and statistics."""
    run_results: List[Dict[str, Any]] = []
    successes = 0

    for _ in range(runs):
        if variant == "RRT* (baseline)":
            planner = RRTStarBase(gm, start, goal, **rrt_kwargs)
        elif variant == "Informed RRT*":
            planner = InformedRRTStar(gm, start, goal, **rrt_kwargs)
        elif variant.startswith("DG-RRT*"):
            planner = DiffusionGuidedRRTStar(
                gm, start, goal,
                model_path=model_path,
                device=device,
                **dg_kwargs,
                **rrt_kwargs,
            )
        else:
            raise ValueError(f"Unknown variant: {variant}")

        result = plan_with_convergence(planner, max_iter, check_every=check_every)
        run_results.append(result)
        if result["success"]:
            successes += 1

    path_lens = [r["path_length"] for r in run_results if r["success"]]
    times = [r["time_ms"] for r in run_results]
    first_iters = [r["first_path_iter"] for r in run_results if r["first_path_iter"] is not None]

    # Aggregated convergence: average best_cost at each step across all runs
    # Runs without a path yet contribute inf (treated as NaN for mean)
    num_steps = len(run_results[0]["convergence"])
    agg_convergence: List[Tuple[int, float, float]] = []  # (iter, mean, std)
    for step_idx in range(num_steps):
        iter_num = run_results[0]["convergence"][step_idx][0]
        costs = []
        for r in run_results:
            c = r["convergence"][step_idx][1]
            if c is not None:
                costs.append(c)
        if costs:
            agg_convergence.append((iter_num, float(np.mean(costs)), float(np.std(costs))))
        else:
            agg_convergence.append((iter_num, float("nan"), float("nan")))

    return {
        "success_rate": successes / runs,
        "mean_path_length": float(np.mean(path_lens)) if path_lens else float("nan"),
        "std_path_length": float(np.std(path_lens)) if len(path_lens) > 1 else 0.0,
        "mean_time_ms": float(np.mean(times)),
        "std_time_ms": float(np.std(times)) if len(times) > 1 else 0.0,
        "mean_first_path_iter": float(np.mean(first_iters)) if first_iters else float("nan"),
        "convergence": agg_convergence,
    }


# ======================================================================
# Main
# ======================================================================


def main() -> None:
    parser = argparse.ArgumentParser(description="Final comparison: informed vs old model")
    parser.add_argument("--runs", type=int, default=50)
    parser.add_argument("--max_iter", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", type=str, default="experiments/final_comparison")
    parser.add_argument("--model_old", type=str, default="models/checkpoints/model_final.pt")
    parser.add_argument("--model_new", type=str, default="models/checkpoints_informed/model_final.pt")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--p_guidance", type=float, default=0.05)
    parser.add_argument("--ddim_steps", type=int, default=5)
    parser.add_argument("--check_every", type=int, default=100)
    args = parser.parse_args()

    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out_dir = os.path.join(repo_root, args.output_dir)
    fig_dir = os.path.join(out_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    model_old = os.path.join(repo_root, args.model_old)
    model_new = os.path.join(repo_root, args.model_new)

    if not os.path.isfile(model_old):
        print(f"[WARN] Old model not found: {model_old}")
    if not os.path.isfile(model_new):
        print(f"[WARN] New model not found: {model_new}")

    random.seed(args.seed)
    np.random.seed(args.seed)

    benchmark = build_benchmark_maps(seed=args.seed)
    map_names = list(benchmark.keys())
    print(f"Benchmark maps: {map_names}")
    print(f"Runs per (map, algo): {args.runs}, max_iter: {args.max_iter}")
    print(f"Device: {args.device}")
    print(f"Old model: {model_old}")
    print(f"New model: {model_new}")
    print(f"DG params: p_guidance={args.p_guidance}, ddim_steps={args.ddim_steps}\n")

    rrt_kwargs: Dict[str, Any] = dict(
        max_iter=args.max_iter, max_step=2.0,
        rewire_radius=5.0, goal_sample_rate=0.05,
    )
    dg_kwargs: Dict[str, Any] = dict(
        p_guidance=args.p_guidance,
        p_guidance_min=args.p_guidance,
        p_guidance_max=args.p_guidance,  # fixed p_guidance (non-adaptive)
        p_guidance_gamma=0.0,
        ddim_steps=args.ddim_steps,
        cache_size=200,
    )

    # Define algorithms: (label, variant_name, model_path)
    algorithms = [
        ("RRT* (baseline)", "RRT* (baseline)", None),
        ("Informed RRT*", "Informed RRT*", None),
    ]
    if os.path.isfile(model_old):
        algorithms.append(("DG-RRT* (old)", "DG-RRT* (old)", model_old))
    if os.path.isfile(model_new):
        algorithms.append(("DG-RRT* (new)", "DG-RRT* (new)", model_new))

    all_results: Dict[str, Dict[str, Any]] = {}

    for mname in map_names:
        map_arr, start, goal = benchmark[mname]
        gm = GridMap(map_arr)
        all_results[mname] = {}

        for label, variant, mpath in algorithms:
            print(f"[{mname:20s}] {label:20s}  ", end="", flush=True)
            r = run_experiment(
                variant, gm, start, goal,
                model_path=mpath if mpath else "",
                device=args.device,
                runs=args.runs, max_iter=args.max_iter,
                check_every=args.check_every,
                rrt_kwargs=rrt_kwargs, dg_kwargs=dg_kwargs,
            )
            all_results[mname][label] = r
            pl = r['mean_path_length']
            print(f"succ={r['success_rate']:.2f}  "
                  f"len={pl:.1f}±{r['std_path_length']:.1f}  "
                  f"time={r['mean_time_ms']:.0f}ms  "
                  f"1st={r['mean_first_path_iter']:.0f}")

    # ==================================================================
    # Markdown tables
    # ==================================================================
    print("\n## Results Summary\n")
    header = ("| Map | Algorithm | Success Rate | Mean Path Length | "
              "Mean Time (ms) | Mean 1st Iter |")
    sep = ("|-----|-----------|-------------:|-----------------:|"
           "--------------:|--------------:|")
    print(header)
    print(sep)

    for mname in map_names:
        for vi, (label, _, _) in enumerate(algorithms):
            r = all_results[mname][label]
            pl = f"{r['mean_path_length']:.2f} ± {r['std_path_length']:.2f}"
            prefix = mname if vi == 0 else ""
            print(f"| {prefix:15s} | {label:20s} | "
                  f"{r['success_rate']:.2f} | "
                  f"{pl:17s} | "
                  f"{r['mean_time_ms']:.0f} | "
                  f"{r['mean_first_path_iter']:.0f} |")

    # ==================================================================
    # Convergence curves
    # ==================================================================
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {
        "RRT* (baseline)": "#1f77b4",
        "Informed RRT*": "#ff7f0e",
        "DG-RRT* (old)": "#2ca02c",
        "DG-RRT* (new)": "#d62728",
    }

    for mname in map_names:
        fig, ax = plt.subplots(figsize=(9, 5.5))
        for label, _, _ in algorithms:
            conv = all_results[mname][label]["convergence"]
            iters = [c[0] for c in conv]
            means = [c[1] for c in conv]
            stds = [c[2] for c in conv]

            # Filter out NaN
            valid = [(i, m, s) for i, m, s in zip(iters, means, stds) if not np.isnan(m)]
            if not valid:
                continue
            viters, vmeans, vstds = zip(*valid)
            color = colors.get(label, "#333333")
            ax.plot(viters, vmeans, color=color, linewidth=1.8, label=label)
            ax.fill_between(viters,
                            [m - s for m, s in zip(vmeans, vstds)],
                            [m + s for m, s in zip(vmeans, vstds)],
                            color=color, alpha=0.12)

        ax.set_xlabel("Iteration")
        ax.set_ylabel("Best path length")
        ax.set_title(f"Convergence — {mname}")
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(fig_dir, f"convergence_{mname}.png"), dpi=150)
        plt.close(fig)
        print(f"  Figure saved -> {fig_dir}/convergence_{mname}.png")

    # ==================================================================
    # Save JSON
    # ==================================================================
    serialisable = {"maps": {}, "config": vars(args)}
    for mname in map_names:
        serialisable["maps"][mname] = {}
        for label, _, _ in algorithms:
            r = all_results[mname][label]
            serialisable["maps"][mname][label] = {
                "success_rate": r["success_rate"],
                "mean_path_length": r["mean_path_length"],
                "std_path_length": r["std_path_length"],
                "mean_time_ms": r["mean_time_ms"],
                "std_time_ms": r["std_time_ms"],
                "mean_first_path_iter": r["mean_first_path_iter"],
                "convergence": [(int(i), float(m), float(s)) for i, m, s in r["convergence"]],
            }

    json_path = os.path.join(out_dir, "results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(serialisable, f, indent=2, default=str)
    print(f"\nResults saved to {json_path}")

    # ==================================================================
    # Conclusions
    # ==================================================================
    print("\n## Conclusions\n")
    print("Comparing new model (Informed RRT* trained) vs Informed RRT* baseline:")
    for mname in map_names:
        r_info = all_results[mname].get("Informed RRT*")
        r_new = all_results[mname].get("DG-RRT* (new)")
        if r_info and r_new and r_info["success_rate"] > 0 and r_new["success_rate"] > 0:
            delta = (r_new["mean_path_length"] - r_info["mean_path_length"]) / r_info["mean_path_length"] * 100
            within_1pct = abs(delta) <= 1.0
            flag = "OK" if within_1pct else "!!"
            print(f"  {mname:20s}: delta_len={delta:+.1f}%  [{flag}]  "
                  f"time: {r_info['mean_time_ms']:.0f}ms (Informed) vs "
                  f"{r_new['mean_time_ms']:.0f}ms (DG-RRT* new)")


if __name__ == "__main__":
    main()
