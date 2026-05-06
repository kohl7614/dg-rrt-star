"""Generate path-mask v2 training data with Gaussian disk masks (radius=1.0).

- 2000 Informed RRT* runs per map
- 10 uniformly sampled waypoints per path
- Gaussian disk mask (sigma=1.0, clip to [0,1])
- Saves train/val .pt files
"""

from __future__ import annotations

import math, os, random, sys
from typing import Dict, List, Tuple

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.grid_map import GridMap
from utils.collision import is_collision_free_edge, is_collision_free_point
from utils.geometry import euclidean_distance, steer
from planners.rrt_star_base import Node, RRTStarBase

Point = Tuple[float, float]


# ======================================================================
# Informed RRT*
# ======================================================================

class InformedRRTStar(RRTStarBase):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.c_best = float("inf")
        self._c_min = euclidean_distance(self.start, self.goal)
        self._xc = ((self.start[0]+self.goal[0])/2, (self.start[1]+self.goal[1])/2)
        self._th = math.atan2(self.goal[1]-self.start[1], self.goal[0]-self.start[0])

    def plan(self):
        bc = float("inf"); bg = None
        for _ in range(self.max_iter):
            s = self._random_sample()
            n = self._nearest(self.nodes, s)
            np_ = steer(n.pt, s, self.max_step)
            if np_ == n.pt: continue
            if not is_collision_free_edge(n.pt, np_, self.grid_map): continue
            nn = Node(np_[0], np_[1], parent=n, cost=n.cost+euclidean_distance(n.pt, np_))
            nr = self._near_nodes(nn); self._choose_parent(nn, nr)
            self.nodes.append(nn); self._rewire(nn, nr)
            dg = euclidean_distance(nn.pt, self.goal)
            if dg < self.max_step and is_collision_free_edge(nn.pt, self.goal, self.grid_map):
                c = nn.cost + dg
                if c < bc: bc = c; self.c_best = bc
                bg = Node(self.goal[0], self.goal[1], parent=nn, cost=c)
        if bg:
            p = []; cur = bg
            while cur: p.append((cur.x, cur.y)); cur = cur.parent
            p.reverse(); return p, bc
        return [], float("inf")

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


# ======================================================================
# Gaussian disk mask
# ======================================================================

def gaussian_disk_mask(path_pts: List[Point], size: int = 20, sigma: float = 1.0) -> np.ndarray:
    """Create a soft heatmap by sum of Gaussian disks centered at each path point."""
    yy, xx = np.meshgrid(np.arange(size, dtype=np.float32),
                         np.arange(size, dtype=np.float32), indexing="ij")
    mask = np.zeros((size, size), dtype=np.float32)
    for px, py in path_pts:
        d2 = (xx - px) ** 2 + (yy - py) ** 2
        mask += np.exp(-d2 / (2 * sigma * sigma))
    return np.clip(mask, 0.0, 1.0)


def uniform_sample_path(path: List[Point], n_pts: int = 10) -> List[Point]:
    """Uniformly sample *n_pts* along a polyline path by arc length."""
    if len(path) < 2:
        return path[:]
    # Compute cumulative arc length
    seg_lens = []
    for i in range(len(path) - 1):
        seg_lens.append(euclidean_distance(path[i], path[i+1]))
    total = sum(seg_lens)
    if total < 1e-6:
        return [path[0]] * n_pts

    pts = []
    for j in range(n_pts):
        target = (j / (n_pts - 1)) * total if n_pts > 1 else 0.0
        cum = 0.0
        for i, sl in enumerate(seg_lens):
            if cum + sl >= target or i == len(seg_lens) - 1:
                t = (target - cum) / sl if sl > 1e-12 else 0.0
                t = max(0.0, min(1.0, t))
                x = path[i][0] + t * (path[i+1][0] - path[i][0])
                y = path[i][1] + t * (path[i+1][1] - path[i][1])
                pts.append((float(x), float(y)))
                break
            cum += sl
    return pts


# ======================================================================
# Map definitions
# ======================================================================

def _wall_h(m, row, gap_col, gap_width=2):
    m[row, :gap_col] = True; m[row, gap_col+gap_width:] = True


def build_maps() -> Dict[str, Tuple[np.ndarray, Point, Point]]:
    maps = {}
    m1 = np.zeros((20,20), dtype=bool)
    _wall_h(m1, 5, 7, 3); _wall_h(m1, 10, 12, 2); _wall_h(m1, 15, 6, 3)
    maps["narrow_passage"] = (m1, (3.0,2.0), (17.0,18.0))
    m2 = np.zeros((20,20), dtype=bool)
    _wall_h(m2, 3, 14, 3); _wall_h(m2, 7, 3, 3)
    _wall_h(m2, 11, 14, 3); _wall_h(m2, 16, 5, 3)
    maps["maze"] = (m2, (2.0,2.0), (18.0,18.0))
    ch = [3,6,9,12,15,17]
    m3 = np.ones((20,20), dtype=bool)
    for i,c in enumerate(ch):
        if i%2==0:
            for r in range(1,19): m3[r,c]=False
        else:
            for r in range(18,0,-1): m3[r,c]=False
    for c in range(ch[0], ch[-1]+1):
        if c not in ch: m3[1,c]=False; m3[18,c]=False
    maps["extreme_narrow"] = (m3, (float(ch[0]),1.0), (float(ch[-1]),18.0))
    return maps


# ======================================================================
# Main
# ======================================================================

def main():
    runs_per_map = 2000
    max_iter = 2000
    sigma = 1.0
    n_pts = 10
    seed = 42

    random.seed(seed)
    np.random.seed(seed)

    maps = build_maps()
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
    os.makedirs(out_dir, exist_ok=True)

    all_records = []

    for mname, (marr, start, goal) in maps.items():
        print(f"\n{mname}: {runs_per_map} runs ...")
        gm = GridMap(marr)
        successes = 0
        for run in range(runs_per_map):
            planner = InformedRRTStar(gm, start, goal, max_iter=max_iter,
                                     max_step=2.0, rewire_radius=5.0, goal_sample_rate=0.05)
            path, cost = planner.plan()
            if not path:
                continue
            successes += 1
            sampled = uniform_sample_path(path, n_pts)
            mask = gaussian_disk_mask(sampled, size=20, sigma=sigma)
            all_records.append((marr.copy(), mask, (float(start[0]), float(start[1])),
                               (float(goal[0]), float(goal[1]))))
            if (run + 1) % 500 == 0:
                print(f"  {run+1}/{runs_per_map}  success={successes}  "
                      f"mask_mean={mask.mean():.4f}  mask_max={mask.max():.2f}")
        print(f"  Done: {successes}/{runs_per_map}")

    random.shuffle(all_records)
    n_val = 300
    val_records = all_records[:n_val]
    train_records = all_records[n_val:n_val+1200]

    def pack(records):
        n = len(records)
        return {
            "maps": torch.from_numpy(np.stack([r[0] for r in records])).bool(),
            "path_masks": torch.from_numpy(np.stack([r[1] for r in records])).float(),
            "starts": torch.from_numpy(np.array([r[2] for r in records], dtype=np.float32)),
            "goals": torch.from_numpy(np.array([r[3] for r in records], dtype=np.float32)),
        }

    train_data = pack(train_records)
    val_data = pack(val_records)

    train_path = os.path.join(out_dir, "path_mask_v2_train.pt")
    val_path = os.path.join(out_dir, "path_mask_v2_val.pt")
    torch.save(train_data, train_path)
    torch.save(val_data, val_path)

    for name, data in [("train", train_data), ("val", val_data)]:
        masks = data["path_masks"]
        print(f"  {name}: {len(masks)} samples, mask mean={masks.mean():.4f}, "
              f"mask max={masks.max():.2f}, pos_frac(>0.5)={(masks>0.5).float().mean():.2%}")

    print(f"\nSaved: {train_path}\n       {val_path}")


if __name__ == "__main__":
    main()
