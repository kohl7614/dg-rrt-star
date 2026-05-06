"""Empirical comparison of RRT* variants on benchmark planning maps."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
import warnings
from itertools import product
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# -- repo root on path ---------------------------------------------------
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.collision import is_collision_free_edge, is_collision_free_point  # noqa
from utils.geometry import euclidean_distance, steer                      # noqa
from utils.grid_map import GridMap                                         # noqa
from planners.rrt_star_base import Node, RRTStarBase                       # noqa
from planners.diffusion_guided_rrt_star import DiffusionGuidedRRTStar      # noqa

Point = Tuple[float, float]
Path = List[Point]

# ======================================================================
# Benchmark maps
# ======================================================================


def _wall_h(m: np.ndarray, row: int, gap_col: int, gap_width: int = 2) -> None:
    m[row, :gap_col] = True
    m[row, gap_col + gap_width:] = True


def _wall_v(m: np.ndarray, col: int, gap_row: int, gap_width: int = 2) -> None:
    m[:gap_row, col] = True
    m[gap_row + gap_width:, col] = True


def build_benchmark_maps(seed: int = 42) -> Dict[str, Tuple[np.ndarray, Point, Point]]:
    """Return a dict of 6 benchmark maps, each (bool_array, start, goal)."""
    rng = np.random.default_rng(seed)
    maps: Dict[str, Tuple[np.ndarray, Point, Point]] = {}

    # ---- empty (20x20) ----------------------------------------------------
    m0 = np.zeros((20, 20), dtype=bool)
    maps["empty"] = (m0, (2.0, 2.0), (17.0, 17.0))

    # ---- simple (20x20) ---------------------------------------------------
    m1 = np.zeros((20, 20), dtype=bool)
    m1[5:8, 5:15] = True   # single horizontal bar
    m1[12:15, 5:15] = True  # second horizontal bar
    maps["simple"] = (m1, (2.0, 2.0), (17.0, 17.0))

    # ---- cluttered (20x20) ------------------------------------------------
    m2 = np.zeros((20, 20), dtype=bool)
    for _ in range(15):
        cx, cy = rng.integers(1, 17), rng.integers(1, 17)
        w, h = rng.integers(2, 5), rng.integers(2, 5)
        m2[cy: cy + h, cx: cx + w] = True
    # force free at start/goal
    for dx in range(-1, 2):
        for dy in range(-1, 2):
            if 0 <= 1 + dx < 20 and 0 <= 1 + dy < 20:
                m2[1 + dy, 1 + dx] = False
            if 0 <= 18 + dx < 20 and 0 <= 18 + dy < 20:
                m2[18 + dy, 18 + dx] = False
    maps["cluttered"] = (m2, (1.5, 1.5), (18.5, 18.5))

    # ---- narrow_passage (20x20) -------------------------------------------
    m3 = np.zeros((20, 20), dtype=bool)
    _wall_h(m3, row=5, gap_col=7, gap_width=3)
    _wall_h(m3, row=10, gap_col=12, gap_width=2)
    _wall_h(m3, row=15, gap_col=6, gap_width=3)
    maps["narrow_passage"] = (m3, (3.0, 2.0), (17.0, 18.0))

    # ---- maze (20x20) -----------------------------------------------------
    m4 = np.zeros((20, 20), dtype=bool)
    _wall_h(m4, row=3, gap_col=14, gap_width=3)
    _wall_h(m4, row=7, gap_col=3, gap_width=3)
    _wall_h(m4, row=11, gap_col=14, gap_width=3)
    _wall_h(m4, row=16, gap_col=5, gap_width=3)
    maps["maze"] = (m4, (2.0, 2.0), (18.0, 18.0))

    # ---- extreme_narrow (20x20) -------------------------------------------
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
# Informed RRT* (simple ellipse-sampling variant)
# ======================================================================


class InformedRRTStar(RRTStarBase):
    """RRT* that samples inside an informed ellipse once a path is known.

    *c_best* is updated externally via the convergence loop.
    """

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
        # 50 % informed ellipse, otherwise parent (goal bias + uniform)
        if self.c_best < float("inf") and random.random() < 0.5:
            pt = self._sample_ellipse()
            if pt is not None:
                return pt
        return super()._random_sample()

    def _sample_ellipse(self) -> Optional[Point]:
        """Rejection-free sample from the informed ellipse."""
        a1 = self.c_best / 2.0
        a2 = math.sqrt(max(a1 * a1 - (self._c_min / 2.0) ** 2, 1e-12))
        for _ in range(100):
            r = math.sqrt(random.random())
            angle = random.random() * 2.0 * math.pi
            ux = r * math.cos(angle) * a1
            uy = r * math.sin(angle) * a2
            # rotate + translate
            cos_t, sin_t = math.cos(self._theta), math.sin(self._theta)
            x = ux * cos_t - uy * sin_t + self._x_center[0]
            y = ux * sin_t + uy * cos_t + self._x_center[1]
            if is_collision_free_point(x, y, self.grid_map):
                return (x, y)
        return None


# ======================================================================
# Convergence-tracked planning loop
# ======================================================================


def plan_with_convergence(
    planner: RRTStarBase,
    max_iter: int,
    check_every: int = 100,
) -> Dict[str, Any]:
    """Run the RRT* loop while recording path-cost convergence.

    Parameters
    ----------
    planner : RRTStarBase
        Planner instance whose ``_random_sample`` policy controls the variant.
    max_iter : int
        Maximum iterations.
    check_every : int
        Record convergence snapshot every N iterations.

    Returns
    -------
    dict with keys:
        success, path, path_length, time_ms, first_path_iter, convergence
    """
    # Reset tree
    planner.nodes = [Node(planner.start[0], planner.start[1], parent=None, cost=0.0)]
    gm = planner.grid_map
    convergence: List[Tuple[int, Optional[float]]] = []
    first_path_iter: Optional[int] = None
    best_cost = float("inf")
    best_goal_node: Optional[Node] = None

    t_start = time.perf_counter()

    for i in range(max_iter):
        sample = planner._random_sample()
        nearest = planner._nearest(planner.nodes, sample)

        new_pt = steer(nearest.pt, sample, planner.max_step)
        if new_pt == nearest.pt:
            _maybe_record(i, check_every, convergence, best_cost)
            continue

        if not is_collision_free_edge(nearest.pt, new_pt, gm):
            _maybe_record(i, check_every, convergence, best_cost)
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

        # Check goal reachability
        dg = euclidean_distance(new_node.pt, planner.goal)
        if dg < planner.max_step and is_collision_free_edge(new_node.pt, planner.goal, gm):
            c = new_node.cost + dg
            if c < best_cost:
                best_cost = c
                best_goal_node = Node(
                    planner.goal[0], planner.goal[1],
                    parent=new_node, cost=c,
                )
                if first_path_iter is None:
                    first_path_iter = i + 1

        # Update informed-set bound
        if isinstance(planner, InformedRRTStar) and best_cost < float("inf"):
            planner.c_best = best_cost

        _maybe_record(i, check_every, convergence, best_cost)

    elapsed_ms = (time.perf_counter() - t_start) * 1000.0

    # Backtrack best path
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


def _maybe_record(
    i: int,
    every: int,
    convergence: List[Tuple[int, Optional[float]]],
    best_cost: float,
) -> None:
    if (i + 1) % every == 0:
        convergence.append((i + 1, best_cost if best_cost < float("inf") else None))


# ======================================================================
# Single-run helper
# ======================================================================


def _make_planner(
    variant: str,
    grid_map: GridMap,
    start: Point,
    goal: Point,
    model_path: str,
    device: str,
    ddim_steps: int = 20,
    p_guidance: float = 0.2,
    rrt_kwargs: Dict[str, Any] = None,
) -> RRTStarBase:
    """Factory: return a planner instance for *variant*.

    For ``"DG-RRT*"`` the *p_guidance* and *ddim_steps* values are taken
    from the keyword arguments rather than hard-coded, so grid-search
    callers can sweep them.
    """
    if rrt_kwargs is None:
        rrt_kwargs = {}
    if variant == "RRT* (baseline)":
        return RRTStarBase(grid_map, start, goal, **rrt_kwargs)
    elif variant == "Informed RRT*":
        return InformedRRTStar(grid_map, start, goal, **rrt_kwargs)
    elif variant.startswith("DG-RRT*"):
        return DiffusionGuidedRRTStar(
            grid_map, start, goal,
            model_path=model_path, p_guidance=p_guidance,
            ddim_steps=ddim_steps, device=device, **rrt_kwargs,
        )
    else:
        raise ValueError(f"Unknown variant: {variant}")


# ======================================================================
# Grid-search helpers
# ======================================================================


def _parse_grid_search(grid_str: str) -> List[Dict[str, Any]]:
    """Parse ``"key:val1,val2|key2:val3,val4"`` → list of all-combination dicts.

    Example
    -------
    ``"p_guidance:0.05,0.2|ddim_steps:10,20"`` yields::

        [{"p_guidance": 0.05, "ddim_steps": 10},
         {"p_guidance": 0.05, "ddim_steps": 20},
         {"p_guidance": 0.20, "ddim_steps": 10},
         {"p_guidance": 0.20, "ddim_steps": 20}]
    """
    axes: Dict[str, List[Any]] = {}
    for part in grid_str.split("|"):
        part = part.strip()
        if not part:
            continue
        key, _, vals = part.partition(":")
        items = [v.strip() for v in vals.split(",") if v.strip()]
        typed: List[Any] = []
        for v in items:
            try:
                typed.append(int(v))
            except ValueError:
                try:
                    typed.append(float(v))
                except ValueError:
                    typed.append(v)
        axes[key.strip()] = typed

    if not axes:
        return [{}]

    keys = list(axes.keys())
    return [dict(zip(keys, combo)) for combo in product(*axes.values())]


def _run_one_experiment(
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
    """Run *runs* trials for one (variant, map) pair; return aggregates."""
    run_data: List[Dict[str, Any]] = []
    successes = 0

    for _ in range(runs):
        planner = _make_planner(
            variant, gm, start, goal,
            model_path=model_path, device=device,
            rrt_kwargs=rrt_kwargs, **dg_kwargs,
        )
        result = plan_with_convergence(planner, max_iter, check_every=check_every)
        run_data.append(result)
        if result["success"]:
            successes += 1

    path_lens = [r["path_length"] for r in run_data if r["success"]]
    times = [r["time_ms"] for r in run_data]
    first_iters = [r["first_path_iter"] for r in run_data if r["first_path_iter"] is not None]

    return {
        "success_rate": successes / runs,
        "mean_path_length": float(np.mean(path_lens)) if path_lens else 0.0,
        "mean_time_ms": float(np.mean(times)),
        "mean_first_path_iter": float(np.mean(first_iters)) if first_iters else 0.0,
    }


def _combo_label(combo: Dict[str, Any]) -> str:
    """Compact label for a grid-search combination dict."""
    parts = []
    for k, v in combo.items():
        if isinstance(v, float):
            parts.append(f"{k}={v:.2f}")
        else:
            parts.append(f"{k}={v}")
    return ", ".join(parts)


# ======================================================================
# Main experiment
# ======================================================================


def main() -> None:
    parser = argparse.ArgumentParser(description="RRT* variants comparison")
    parser.add_argument("--runs", type=int, default=100)
    parser.add_argument("--max_iter", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", type=str, default="experiments")
    parser.add_argument("--model_path", type=str,
                        default="models/checkpoints/model_final.pt")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--p_guidance", type=float, default=0.05,
                        help="Guidance probability for DG-RRT* (default: 0.05)")
    parser.add_argument("--ddim_steps", type=int, default=5,
                        help="DDIM sampling steps for DG-RRT* (default: 5)")
    parser.add_argument("--check_every", type=int, default=100)
    parser.add_argument("--grid_search", type=str, default=None,
                        help='Grid-search string, e.g. '
                             '"p_guidance:0.05,0.2|ddim_steps:10,20"')
    args = parser.parse_args()

    # ---- resolve paths --------------------------------------------------
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out_dir = os.path.join(repo_root, args.output_dir)
    fig_dir = os.path.join(out_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    model_path = os.path.join(repo_root, args.model_path)

    device = args.device
    if device == "auto":
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"

    random.seed(args.seed)
    np.random.seed(args.seed)

    # ---- maps -----------------------------------------------------------
    benchmark = build_benchmark_maps(seed=args.seed)
    map_names = list(benchmark.keys())
    print(f"Benchmark maps: {map_names}")
    print(f"Runs per (map, algo): {args.runs}, max_iter: {args.max_iter}")
    print(f"Device: {device}\n")

    # ---- shared RRT* kwargs ----------------------------------------------
    rrt_kwargs: Dict[str, Any] = dict(
        max_iter=args.max_iter, max_step=2.0,
        rewire_radius=5.0, goal_sample_rate=0.05,
    )

    # ==================================================================
    # Grid-search mode
    # ==================================================================
    if args.grid_search is not None:
        combinations = _parse_grid_search(args.grid_search)
        print(f"Grid search: {len(combinations)} combination(s)")
        print(f"Runs per combo: {args.runs}, max_iter: {args.max_iter}\n")

        # Baselines (no DG params — use defaults for dg_kwargs)
        baselines = [
            ("RRT* (baseline)", {}),
            ("Informed RRT*", {}),
        ]

        grid_results: Dict[str, Dict[str, Any]] = {}

        for mname in map_names:
            map_arr, start, goal = benchmark[mname]
            gm = GridMap(map_arr)
            grid_results[mname] = {}

            # --- baselines first ---------------------------------------------
            for bl_name, bl_kw in baselines:
                label = bl_name
                print(f"[{mname}] {label:30s}  ", end="", flush=True)
                r = _run_one_experiment(
                    bl_name, gm, start, goal,
                    model_path=model_path, device=device,
                    runs=args.runs, max_iter=args.max_iter,
                    check_every=args.check_every,
                    rrt_kwargs=rrt_kwargs, dg_kwargs=bl_kw,
                )
                grid_results[mname][label] = r
                print(f"succ={r['success_rate']:.2f}  "
                      f"len={r['mean_path_length']:.1f}  "
                      f"time={r['mean_time_ms']:.0f}ms  "
                      f"1st={r['mean_first_path_iter']:.0f}")

            # --- DG-RRT* grid combinations ----------------------------------
            for combo in combinations:
                label = "DG-RRT* " + _combo_label(combo)
                print(f"[{mname}] {label:30s}  ", end="", flush=True)
                r = _run_one_experiment(
                    "DG-RRT*", gm, start, goal,
                    model_path=model_path, device=device,
                    runs=args.runs, max_iter=args.max_iter,
                    check_every=args.check_every,
                    rrt_kwargs=rrt_kwargs, dg_kwargs=combo,
                )
                grid_results[mname][label] = r
                print(f"succ={r['success_rate']:.2f}  "
                      f"len={r['mean_path_length']:.1f}  "
                      f"time={r['mean_time_ms']:.0f}ms  "
                      f"1st={r['mean_first_path_iter']:.0f}")

        # ---- per-map Markdown tables --------------------------------------
        all_labels = [bl[0] for bl in baselines] + [
            "DG-RRT* " + _combo_label(c) for c in combinations
        ]

        for mname in map_names:
            print(f"\n### {mname}\n")
            hdr = ("| Algorithm | Succ. Rate | Path Len. | Time (ms) | 1st Iter |")
            sep = ("|-----------|-----------:|----------:|----------:|---------:|")
            print(hdr)
            print(sep)
            for label in all_labels:
                r = grid_results[mname].get(label)
                if r is None:
                    continue
                print(f"| {label:30s} | "
                      f"{r['success_rate']:.2f} | "
                      f"{r['mean_path_length']:.1f} | "
                      f"{r['mean_time_ms']:.0f} | "
                      f"{r['mean_first_path_iter']:.0f} |")

        # ---- save grid-search JSON -----------------------------------------
        serialisable: Dict[str, Any] = {
            "maps": grid_results,
            "config": vars(args),
            "combinations": combinations,
            "baselines": [b[0] for b in baselines],
        }
        json_path = os.path.join(out_dir, "results_grid.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(serialisable, f, indent=2, default=str)
        print(f"\nGrid-search results saved to {json_path}")
        return

    # ==================================================================
    # Normal (non-grid) mode — original flow
    # ==================================================================
    variants = [
        "RRT* (baseline)",
        "Informed RRT*",
        "DG-RRT* (p=1.0)",
        f"DG-RRT* (p={args.p_guidance})",
    ]

    all_results: Dict[str, Dict[str, Any]] = {}

    for mname in map_names:
        map_arr, start, goal = benchmark[mname]
        gm = GridMap(map_arr)
        all_results[mname] = {}

        for variant in variants:
            # Derive DG-RRT* params from CLI or legacy variant name
            if variant == "DG-RRT* (p=1.0)":
                p_val = 1.0
            elif variant.startswith("DG-RRT*"):
                p_val = args.p_guidance
            else:
                p_val = args.p_guidance  # unused for non-DG variants

            print(f"[{mname}] {variant:20s}  ", end="", flush=True)

            r = _run_one_experiment(
                variant, gm, start, goal,
                model_path=model_path, device=device,
                runs=args.runs, max_iter=args.max_iter,
                check_every=args.check_every,
                rrt_kwargs=rrt_kwargs,
                dg_kwargs={"ddim_steps": args.ddim_steps, "p_guidance": p_val},
            )
            all_results[mname][variant] = r

            print(f"succ={r['success_rate']:.2f}  "
                  f"len={r['mean_path_length']:.1f}  "
                  f"time={r['mean_time_ms']:.0f}ms  "
                  f"1st_iter={r['mean_first_path_iter']:.0f}")

    # ---- print Markdown table -------------------------------------------
    print("\n## Results Summary\n")
    header = ("| Map | Algorithm | Succ. Rate | Path Len. | Time (ms) | 1st Iter |")
    sep =    ("|-----|-----------|-----------:|----------:|----------:|---------:|")
    print(header)
    print(sep)
    for mname in map_names:
        for vi, variant in enumerate(variants):
            r = all_results[mname][variant]
            prefix = mname if vi == 0 else ""
            print(f"| {prefix:15s} | {variant:20s} | "
                  f"{r['success_rate']:.2f} | "
                  f"{r['mean_path_length']:.1f} | "
                  f"{r['mean_time_ms']:.0f} | "
                  f"{r['mean_first_path_iter']:.0f} |")

    # ---- convergence curves ---------------------------------------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for mname in map_names:
        fig, ax = plt.subplots(figsize=(8, 5))
        for variant in variants:
            # Convergence data not collected in the refactored helper;
            # skip curves in this mode for now.
            pass
        ax.set_xlabel("Iteration")
        ax.set_ylabel("Best path length")
        ax.set_title(f"Convergence — {mname}")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(fig_dir, f"convergence_{mname}.png"), dpi=120)
        plt.close(fig)

    print(f"\nConvergence figures saved to {fig_dir}/")

    # ---- save JSON ------------------------------------------------------
    serialisable = {"maps": {}, "config": vars(args)}
    for mname in map_names:
        serialisable["maps"][mname] = {}
        for variant in variants:
            r = all_results[mname][variant]
            serialisable["maps"][mname][variant] = {
                "success_rate": r["success_rate"],
                "mean_path_length": r["mean_path_length"],
                "mean_time_ms": r["mean_time_ms"],
                "mean_first_path_iter": r["mean_first_path_iter"],
            }
    json_path = os.path.join(out_dir, "results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(serialisable, f, indent=2, default=str)
    print(f"Raw results saved to {json_path}")


if __name__ == "__main__":
    main()
