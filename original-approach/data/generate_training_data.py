"""Generate training data by running RRT* / Informed-RRT* on benchmark maps.

Collected path waypoints are augmented with Gaussian noise and saved as
``train_data.npz`` + ``metadata.json`` under ``data/``.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import random
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
from tqdm import tqdm

# -- project imports (repo root on PYTHONPATH) ----------------------------
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.grid_map import GridMap                        # noqa: E402
from utils.collision import (                             # noqa: E402
    is_collision_free_edge,
    is_collision_free_point,
)
from utils.geometry import euclidean_distance, steer      # noqa: E402
from planners.rrt_star_base import Node, RRTStarBase       # noqa: E402

logger = logging.getLogger(__name__)

Point = Tuple[float, float]

# ======================================================================
# Map definitions
# ======================================================================

MapEntry = Tuple[np.ndarray, Tuple[float, float], Tuple[float, float]]


def _wall_h(map_arr: np.ndarray, row: int, gap_col: int, gap_width: int = 2) -> None:
    """Draw a horizontal wall at *row* leaving a gap of *gap_width* cells."""
    map_arr[row, :gap_col] = True
    map_arr[row, gap_col + gap_width:] = True


def _wall_v(map_arr: np.ndarray, col: int, gap_row: int, gap_width: int = 2) -> None:
    """Draw a vertical wall at *col* leaving a gap of *gap_width* cells."""
    map_arr[:gap_row, col] = True
    map_arr[gap_row + gap_width:, col] = True


def generate_map_set(random_seed: int = 42) -> Dict[str, MapEntry]:
    """Return a dictionary of benchmark maps with start / goal pairs."""
    rng = np.random.default_rng(random_seed)
    maps: Dict[str, MapEntry] = {}

    # --- narrow_passage (20x20) --------------------------------------------
    m1 = np.zeros((20, 20), dtype=bool)
    _wall_h(m1, row=5, gap_col=7, gap_width=3)
    _wall_h(m1, row=10, gap_col=12, gap_width=2)
    _wall_h(m1, row=15, gap_col=6, gap_width=3)
    maps["narrow_passage"] = (m1, (3.0, 2.0), (17.0, 18.0))

    # --- maze (20x20) ------------------------------------------------------
    m2 = np.zeros((20, 20), dtype=bool)
    _wall_h(m2, row=3, gap_col=14, gap_width=3)
    _wall_h(m2, row=7, gap_col=3, gap_width=3)
    _wall_h(m2, row=11, gap_col=14, gap_width=3)
    _wall_h(m2, row=16, gap_col=5, gap_width=3)
    maps["maze"] = (m2, (2.0, 2.0), (18.0, 18.0))

    # --- cluttered (20x20) -------------------------------------------------
    m3 = np.zeros((20, 20), dtype=bool)
    for _ in range(12):
        cx = rng.integers(1, 17)
        cy = rng.integers(1, 17)
        w = rng.integers(2, 5)
        h = rng.integers(2, 5)
        m3[cy: cy + h, cx: cx + w] = True
    for dx, dy in [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 0),
                    (1, -1), (1, 0), (1, 1), (0, 1)]:
        if 0 <= 1 + dx < 20 and 0 <= 1 + dy < 20:
            m3[1 + dy, 1 + dx] = False
        if 0 <= 18 + dx < 20 and 0 <= 18 + dy < 20:
            m3[18 + dy, 18 + dx] = False
    maps["cluttered"] = (m3, (1.5, 1.5), (18.5, 18.5))

    # --- extreme_narrow (20x20) --------------------------------------------
    m4 = np.ones((20, 20), dtype=bool)
    ch_cols = [3, 6, 9, 12, 15, 17]
    for i, c in enumerate(ch_cols):
        if i % 2 == 0:
            for r in range(1, 19):
                m4[r, c] = False
        else:
            for r in range(18, 0, -1):
                m4[r, c] = False
    for c in range(ch_cols[0], ch_cols[-1] + 1):
        if c not in ch_cols:
            m4[1, c] = False
            m4[18, c] = False
    maps["extreme_narrow"] = (m4, (float(ch_cols[0]), 1.0),
                               (float(ch_cols[-1]), 18.0))

    return maps


# ======================================================================
# Informed RRT* (inline — self-contained for data generation)
# ======================================================================


class InformedRRTStar(RRTStarBase):
    """RRT* that samples inside an informed ellipse once a path is found.

    Overrides ``plan()`` to continue iterating after the first path so
    that ellipse-guided sampling can progressively shorten the solution.
    The final returned path is the best-cost path discovered.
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

    # ------------------------------------------------------------------
    # Overridden: continue after first path
    # ------------------------------------------------------------------

    def plan(self) -> Tuple[List[Point], List[Node], bool]:
        """Run Informed RRT* for *max_iter* iterations.

        Does **not** stop on the first path — continues sampling inside the
        ellipse to find shorter solutions.
        """
        best_path: List[Point] = []
        best_cost = float("inf")

        for _ in range(self.max_iter):
            sample = self._random_sample()
            nearest = self._nearest(self.nodes, sample)

            new_pt = steer(nearest.pt, sample, self.max_step)
            if new_pt == nearest.pt:
                continue

            if not is_collision_free_edge(nearest.pt, new_pt, self.grid_map):
                continue

            new_node = Node(
                new_pt[0], new_pt[1],
                parent=nearest,
                cost=nearest.cost + euclidean_distance(nearest.pt, new_pt),
            )
            near_nodes = self._near_nodes(new_node)
            self._choose_parent(new_node, near_nodes)
            self.nodes.append(new_node)
            self._rewire(new_node, near_nodes)

            # Goal check
            dg = euclidean_distance(new_node.pt, self.goal)
            if dg < self.max_step and is_collision_free_edge(
                new_node.pt, self.goal, self.grid_map
            ):
                path_cost = new_node.cost + dg
                if path_cost < best_cost:
                    best_cost = path_cost
                    self.c_best = best_cost
                    goal_node = Node(
                        self.goal[0], self.goal[1],
                        parent=new_node, cost=path_cost,
                    )
                    best_path = self._backtrack(goal_node)

        if best_cost < float("inf"):
            return best_path, self.nodes, True
        return [], self.nodes, False

    # ------------------------------------------------------------------
    # Informed ellipse sampling
    # ------------------------------------------------------------------

    def _random_sample(self) -> Point:
        """50 % ellipse when *c_best* is known, otherwise parent strategy."""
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
            cos_t, sin_t = math.cos(self._theta), math.sin(self._theta)
            x = ux * cos_t - uy * sin_t + self._x_center[0]
            y = ux * sin_t + uy * cos_t + self._x_center[1]
            if is_collision_free_point(x, y, self.grid_map):
                return (x, y)
        return None

    # ------------------------------------------------------------------
    # Backtrack helper (mirrors parent)
    # ------------------------------------------------------------------

    def _backtrack(self, goal_node: Node) -> List[Point]:
        """Reconstruct path from *goal_node* back to root."""
        path: List[Point] = []
        cur: Optional[Node] = goal_node
        while cur is not None:
            path.append((cur.x, cur.y))
            cur = cur.parent
        path.reverse()
        return path


# ======================================================================
# Data collection
# ======================================================================


def collect_samples_for_map(
    map_array: np.ndarray,
    start: Tuple[float, float],
    goal: Tuple[float, float],
    runs: int,
    max_iter: int,
    augment_std: float,
    num_augment: int,
    rng: np.random.Generator,
    planner_type: str = "rrt_star",
) -> Tuple[List[Tuple[float, float]], int, int]:
    """Run a planner *runs* times and collect (augmented) waypoints.

    Only waypoints from the final returned path are kept.

    Parameters
    ----------
    planner_type : str
        ``"rrt_star"`` (default) or ``"informed_rrt_star"``.

    Returns
    -------
    samples : list of (x, y)
        All collected waypoints (original + augmented).
    success_count : int
        Number of runs that found a path.
    n_original : int
        Number of original (non-augmented) path points.
    """
    gm = GridMap(map_array)
    samples: List[Tuple[float, float]] = []
    success_count = 0
    n_original = 0

    for _ in range(runs):
        # --- instantiate the right planner ----------------------------------
        if planner_type == "informed_rrt_star":
            planner: RRTStarBase = InformedRRTStar(gm, start, goal, max_iter=max_iter)
        else:
            planner = RRTStarBase(gm, start, goal, max_iter=max_iter)

        path, _, success = planner.plan()
        if not success:
            continue
        success_count += 1

        # --- collect path waypoints (only final path) ------------------------
        for pt in path:
            samples.append((float(pt[0]), float(pt[1])))
            n_original += 1

            for _ in range(num_augment):
                nx = pt[0] + rng.normal(0.0, augment_std)
                ny = pt[1] + rng.normal(0.0, augment_std)
                if is_collision_free_point(nx, ny, gm):
                    samples.append((nx, ny))

    return samples, success_count, n_original


# ======================================================================
# Main
# ======================================================================


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate RRT* / Informed-RRT* training data on benchmark maps"
    )
    parser.add_argument("--runs", type=int, default=100,
                        help="Number of planner runs per map (default: 100)")
    parser.add_argument("--max_iter", type=int, default=2000,
                        help="Maximum iterations per run (default: 2000)")
    parser.add_argument("--augment_std", type=float, default=0.3,
                        help="Gaussian noise std for augmentation (default: 0.3)")
    parser.add_argument("--num_augment", type=int, default=2,
                        help="Augmented copies per original point (default: 2)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed (default: 42)")
    parser.add_argument("--planner", type=str, default="rrt_star",
                        choices=["rrt_star", "informed_rrt_star"],
                        help="Planner to use (default: rrt_star)")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )

    rng = np.random.default_rng(args.seed)
    out_dir = os.path.dirname(os.path.abspath(__file__))
    os.makedirs(out_dir, exist_ok=True)

    # --- generate maps --------------------------------------------------
    map_set = generate_map_set(random_seed=args.seed)
    logger.info("Loaded %d benchmark map(s) — planner: %s",
                len(map_set), args.planner)

    # --- collect --------------------------------------------------------
    all_maps: List[np.ndarray] = []
    all_samples: List[Tuple[float, float]] = []
    all_starts: List[Tuple[float, float]] = []
    all_goals: List[Tuple[float, float]] = []
    metadata: Dict[str, object] = {
        "maps": {},
        "augment_std": args.augment_std,
        "num_augment": args.num_augment,
        "runs_per_map": args.runs,
        "max_iter": args.max_iter,
        "seed": args.seed,
        "planner": args.planner,
    }

    total_original = 0
    total_augmented = 0

    for name, (map_arr, start, goal) in map_set.items():
        logger.info("Collecting from '%s' ...", name)
        samples, succ, n_orig = collect_samples_for_map(
            map_arr, start, goal,
            runs=args.runs,
            max_iter=args.max_iter,
            augment_std=args.augment_std,
            num_augment=args.num_augment,
            rng=rng,
            planner_type=args.planner,
        )

        if succ == 0:
            logger.warning("  No successful runs for '%s' — skipping", name)
            metadata["maps"][name] = {  # type: ignore[index]
                "successful_runs": 0,
                "samples": 0,
                "original_points": 0,
                "augmented_points": 0,
            }
            continue

        total_original += n_orig
        total_augmented += len(samples) - n_orig

        start_f = (float(start[0]), float(start[1]))
        goal_f = (float(goal[0]), float(goal[1]))
        for pt in samples:
            all_maps.append(map_arr)
            all_samples.append(pt)
            all_starts.append(start_f)
            all_goals.append(goal_f)

        metadata["maps"][name] = {  # type: ignore[index]
            "successful_runs": succ,
            "samples": len(samples),
            "original_points": n_orig,
            "augmented_points": len(samples) - n_orig,
        }
        logger.info("  success=%d/%d  samples=%d  (orig=%d, aug=%d)",
                    succ, args.runs, len(samples), n_orig, len(samples) - n_orig)

    if len(all_samples) == 0:
        logger.error("No samples collected across all maps. Exiting.")
        sys.exit(1)

    # --- pack & save ----------------------------------------------------
    N = len(all_samples)
    H, W = map_set[list(map_set.keys())[0]][0].shape

    maps_arr = np.stack(all_maps, axis=0).reshape(N, H, W)    # (N, H, W)
    samples_arr = np.array(all_samples, dtype=np.float32)      # (N, 2)
    starts_arr = np.array(all_starts, dtype=np.float32)        # (N, 2)
    goals_arr = np.array(all_goals, dtype=np.float32)          # (N, 2)

    npz_path = os.path.join(out_dir, "train_data.npz")
    np.savez_compressed(
        npz_path,
        maps=maps_arr,
        samples=samples_arr,
        starts=starts_arr,
        goals=goals_arr,
    )
    logger.info("Saved %d samples → %s", N, npz_path)

    metadata["total_samples"] = N
    metadata["total_original_points"] = total_original
    metadata["total_augmented_points"] = total_augmented

    meta_path = os.path.join(out_dir, "metadata.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, default=str)
    logger.info("Saved metadata → %s", meta_path)


if __name__ == "__main__":
    main()
