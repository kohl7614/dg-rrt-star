"""Generate path-mask training data using Informed RRT* paths.

Saves per-run (map, path_mask, start, goal) tuples as .pt files.
Path masks use tight radius-0.5 disks + line interpolation between waypoints.
Target: 500 samples per map, 2000 total.
"""

from __future__ import annotations

import argparse
import math
import os
import random
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.grid_map import GridMap
from utils.collision import is_collision_free_edge, is_collision_free_point
from utils.geometry import euclidean_distance, steer
from planners.rrt_star_base import Node, RRTStarBase

Point = Tuple[float, float]

# ======================================================================
# Map definitions (same 4 maps as generate_training_data.py)
# ======================================================================


def _wall_h(m, row, gap_col, gap_width=2):
    m[row, :gap_col] = True
    m[row, gap_col + gap_width:] = True


def build_maps() -> Dict[str, Tuple[np.ndarray, Point, Point]]:
    rng = np.random.default_rng(42)
    maps = {}

    m1 = np.zeros((20, 20), dtype=bool)
    _wall_h(m1, row=5, gap_col=7, gap_width=3)
    _wall_h(m1, row=10, gap_col=12, gap_width=2)
    _wall_h(m1, row=15, gap_col=6, gap_width=3)
    maps["narrow_passage"] = (m1, (3.0, 2.0), (17.0, 18.0))

    m2 = np.zeros((20, 20), dtype=bool)
    _wall_h(m2, row=3, gap_col=14, gap_width=3)
    _wall_h(m2, row=7, gap_col=3, gap_width=3)
    _wall_h(m2, row=11, gap_col=14, gap_width=3)
    _wall_h(m2, row=16, gap_col=5, gap_width=3)
    maps["maze"] = (m2, (2.0, 2.0), (18.0, 18.0))

    m3 = np.zeros((20, 20), dtype=bool)
    for _ in range(12):
        cx, cy = rng.integers(1, 17), rng.integers(1, 17)
        w, h = rng.integers(2, 5), rng.integers(2, 5)
        m3[cy:cy+h, cx:cx+w] = True
    for dx, dy in [(-1,-1),(-1,0),(-1,1),(0,-1),(0,0),(1,-1),(1,0),(1,1),(0,1)]:
        if 0 <= 1+dx < 20 and 0 <= 1+dy < 20: m3[1+dy, 1+dx] = False
        if 0 <= 18+dx < 20 and 0 <= 18+dy < 20: m3[18+dy, 18+dx] = False
    maps["cluttered"] = (m3, (1.5, 1.5), (18.5, 18.5))

    ch = [3, 6, 9, 12, 15, 17]
    m4 = np.ones((20, 20), dtype=bool)
    for i, c in enumerate(ch):
        if i % 2 == 0:
            for r in range(1, 19): m4[r, c] = False
        else:
            for r in range(18, 0, -1): m4[r, c] = False
    for c in range(ch[0], ch[-1]+1):
        if c not in ch: m4[1,c]=False; m4[18,c]=False
    maps["extreme_narrow"] = (m4, (float(ch[0]), 1.0), (float(ch[-1]), 18.0))

    return maps


# ======================================================================
# Informed RRT* (continues iterating, tracks and returns best path)
# ======================================================================


class InformedRRTStar(RRTStarBase):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.c_best = float("inf")
        self._c_min = euclidean_distance(self.start, self.goal)
        self._xc = ((self.start[0]+self.goal[0])/2, (self.start[1]+self.goal[1])/2)
        self._th = math.atan2(self.goal[1]-self.start[1], self.goal[0]-self.start[0])

    def plan(self):
        bc = float("inf")
        bg = None
        for _ in range(self.max_iter):
            s = self._random_sample()
            n = self._nearest(self.nodes, s)
            np_ = steer(n.pt, s, self.max_step)
            if np_ == n.pt: continue
            if not is_collision_free_edge(n.pt, np_, self.grid_map): continue
            nn = Node(np_[0], np_[1], parent=n, cost=n.cost+euclidean_distance(n.pt, np_))
            nr = self._near_nodes(nn)
            self._choose_parent(nn, nr)
            self.nodes.append(nn)
            self._rewire(nn, nr)
            dg = euclidean_distance(nn.pt, self.goal)
            if dg < self.max_step and is_collision_free_edge(nn.pt, self.goal, self.grid_map):
                c = nn.cost + dg
                if c < bc:
                    bc = c
                    self.c_best = bc
                    bg = Node(self.goal[0], self.goal[1], parent=nn, cost=c)
        if bg:
            p = []
            cur = bg
            while cur: p.append((cur.x, cur.y)); cur = cur.parent
            p.reverse()
            return p, bc
        return [], float("inf")

    def _random_sample(self):
        if self.c_best < float("inf") and random.random() < 0.5:
            pt = self._sample_ellipse()
            if pt is not None: return pt
        return super()._random_sample()

    def _sample_ellipse(self):
        a1 = self.c_best/2
        a2 = math.sqrt(max(a1*a1-(self._c_min/2)**2, 1e-12))
        for _ in range(100):
            r = math.sqrt(random.random())
            angle = random.random()*2*math.pi
            ux, uy = r*math.cos(angle)*a1, r*math.sin(angle)*a2
            c, s = math.cos(self._th), math.sin(self._th)
            x, y = ux*c-uy*s+self._xc[0], ux*s+uy*c+self._xc[1]
            if is_collision_free_point(x, y, self.grid_map): return (x, y)
        return None


# ======================================================================
# Path mask creation
# ======================================================================


def create_path_mask(path: List[Point], size: int = 20, radius: float = 0.5) -> np.ndarray:
    """Create a tight binary mask from a path of waypoints.

    For each waypoint: disk of *radius*.
    Between consecutive waypoints: linear interpolation filling the line.
    """
    mask = np.zeros((size, size), dtype=np.float32)
    yy, xx = np.meshgrid(np.arange(size, dtype=np.float32),
                         np.arange(size, dtype=np.float32), indexing="ij")

    # Draw disks at each waypoint
    for px, py in path:
        d2 = (xx - px) ** 2 + (yy - py) ** 2
        mask[d2 <= radius * radius] = 1.0

    # Draw connecting lines between consecutive waypoints
    for i in range(len(path) - 1):
        x0, y0 = path[i]
        x1, y1 = path[i + 1]
        seg_len = euclidean_distance((x0, y0), (x1, y1))
        steps = max(1, int(seg_len * 5))  # 5 points per unit length
        for j in range(steps + 1):
            t = j / steps
            cx = x0 + t * (x1 - x0)
            cy = y0 + t * (y1 - y0)
            d2 = (xx - cx) ** 2 + (yy - cy) ** 2
            mask[d2 <= radius * radius] = 1.0

    return mask


# ======================================================================
# Main
# ======================================================================


def main():
    parser = argparse.ArgumentParser(description="Generate path-mask training data")
    parser.add_argument("--runs_per_map", type=int, default=500)
    parser.add_argument("--max_iter", type=int, default=2000)
    parser.add_argument("--mask_radius", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val_frac", type=float, default=0.1)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    maps = build_maps()
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
    os.makedirs(out_dir, exist_ok=True)

    all_records = []  # list of (map_arr, path_mask, start, goal)

    for mname, (marr, start, goal) in maps.items():
        print(f"\n{mname}: generating {args.runs_per_map} runs ...")
        gm = GridMap(marr)
        successes = 0
        for run in range(args.runs_per_map):
            planner = InformedRRTStar(gm, start, goal, max_iter=args.max_iter,
                                     max_step=2.0, rewire_radius=5.0, goal_sample_rate=0.05)
            path, cost = planner.plan()
            if not path:
                continue
            successes += 1
            mask = create_path_mask(path, size=20, radius=args.mask_radius)
            all_records.append((marr.copy(), mask, (float(start[0]), float(start[1])),
                               (float(goal[0]), float(goal[1]))))

            if (run + 1) % 100 == 0:
                print(f"  {run+1}/{args.runs_per_map}  success={successes}  "
                      f"mask_pos={mask.sum():.0f}/400")

        print(f"  Done: {successes}/{args.runs_per_map} successful, mask pct={mask.sum()/400*100:.1f}%")

    # Shuffle and split
    random.shuffle(all_records)
    n_val = int(len(all_records) * args.val_frac)
    val_records = all_records[:n_val]
    train_records = all_records[n_val:]

    def pack(records):
        n = len(records)
        maps_a = np.stack([r[0] for r in records], axis=0).reshape(n, 20, 20)
        masks_a = np.stack([r[1] for r in records], axis=0).reshape(n, 20, 20)
        starts_a = np.array([r[2] for r in records], dtype=np.float32)
        goals_a = np.array([r[3] for r in records], dtype=np.float32)
        return {
            "maps": torch.from_numpy(maps_a).bool(),
            "path_masks": torch.from_numpy(masks_a).float(),
            "starts": torch.from_numpy(starts_a),
            "goals": torch.from_numpy(goals_a),
        }

    train_data = pack(train_records)
    val_data = pack(val_records)

    train_path = os.path.join(out_dir, "path_mask_train.pt")
    val_path = os.path.join(out_dir, "path_mask_val.pt")

    torch.save(train_data, train_path)
    torch.save(val_data, val_path)

    print(f"\nSaved: {len(train_records)} train → {train_path}")
    print(f"Saved: {len(val_records)} val     → {val_path}")

    # Quick stats
    for name, data in [("train", train_data), ("val", val_data)]:
        masks = data["path_masks"]
        pos_pct = masks.mean().item() * 100
        n_pos = masks.sum(dim=[1, 2])
        print(f"  {name}: {len(masks)} samples, positive pixels: "
              f"mean={n_pos.mean():.1f} ({pos_pct:.1f}%), min={n_pos.min():.0f}, max={n_pos.max():.0f}")


if __name__ == "__main__":
    main()
