"""Regenerate training data v2: includes start/goal coordinates for FiLM conditioning.
Paper parameters: K=20, sigma=1.0, 32x32 resolution, 1500 Informed RRT* runs per map.
Output format: {maps, heatmaps, starts, goals} for train/val splits.
"""

import math, os, random, sys, time
from typing import Dict, List, Tuple

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.grid_map import GridMap
from utils.collision import is_collision_free_edge, is_collision_free_point
from utils.geometry import euclidean_distance, steer
from planners.rrt_star_base import Node, RRTStarBase

Point = Tuple[float, float]

# ============================================================================
# Informed RRT*
# ============================================================================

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

# ============================================================================
# Gaussian heatmap (Formula 3) — K=20, sigma=1.0, clip(0,1)
# ============================================================================

def uniform_sample_path(path, n=20):
    if len(path) < 2: return path * n
    seg_lens = [euclidean_distance(path[i], path[i+1]) for i in range(len(path)-1)]
    total = sum(seg_lens)
    if total < 1e-6: return [path[0]] * n
    pts = []
    for j in range(n):
        target = j/(n-1)*total if n>1 else 0.0
        cum = 0.0
        for i, sl in enumerate(seg_lens):
            if cum+sl >= target or i==len(seg_lens)-1:
                t = (target-cum)/sl if sl>1e-12 else 0.0
                t = max(0.0, min(1.0, t))
                x = path[i][0]+t*(path[i+1][0]-path[i][0])
                y = path[i][1]+t*(path[i+1][1]-path[i][1])
                pts.append((float(x), float(y)))
                break
            cum += sl
    return pts

def make_heatmap(path_pts, size=32, sigma=1.0, radius=2):
    hm = np.zeros((size, size), dtype=np.float32)
    for px, py in path_pts:
        gx = px/20.0*(size-1); gy = py/20.0*(size-1)
        gx_i = int(round(gx)); gy_i = int(round(gy))
        for dx in range(-radius, radius+1):
            for dy in range(-radius, radius+1):
                cx, cy = gx_i+dx, gy_i+dy
                if 0<=cx<size and 0<=cy<size:
                    d2 = (cx-gx)**2+(cy-gy)**2
                    hm[cy, cx] += math.exp(-d2/(2*sigma*sigma))
    return np.clip(hm, 0.0, 1.0).astype(np.float32)

def upsample_map(m, size=32):
    out = np.zeros((size, size), dtype=np.float32)
    for y in range(size):
        for x in range(size):
            sy = min(int(y/size*20), 19)
            sx = min(int(x/size*20), 19)
            out[y, x] = 1.0 if m[sy, sx] else 0.0
    return out

# ============================================================================
# Map definitions
# ============================================================================

def _wall_h(m, row, gap_col, gap_width=2):
    m[row, :gap_col] = True; m[row, gap_col+gap_width:] = True

def build_maps():
    m = {}
    m1 = np.zeros((20,20), dtype=bool)
    _wall_h(m1,5,7,3); _wall_h(m1,10,12,2); _wall_h(m1,15,6,3)
    m["narrow_passage"] = (m1, (3.0,2.0), (17.0,18.0))
    m2 = np.zeros((20,20), dtype=bool)
    _wall_h(m2,3,14,3); _wall_h(m2,7,3,3); _wall_h(m2,11,14,3); _wall_h(m2,16,5,3)
    m["maze"] = (m2, (2.0,2.0), (18.0,18.0))
    ch = [3,6,9,12,15,17]
    m3 = np.ones((20,20), dtype=bool)
    for i,c in enumerate(ch):
        if i%2==0:
            for r in range(1,19): m3[r,c]=False
        else:
            for r in range(18,0,-1): m3[r,c]=False
    for c in range(ch[0],ch[-1]+1):
        if c not in ch: m3[1,c]=False; m3[18,c]=False
    m["extreme_narrow"] = (m3, (float(ch[0]),1.0), (float(ch[-1]),18.0))
    return m

# ============================================================================
# Main
# ============================================================================

def main():
    runs_per_map = 1500
    max_iter = 2000
    size = 32; sigma = 1.0; radius = 2; n_pts = 20
    seed = 42

    random.seed(seed); np.random.seed(seed)
    maps = build_maps()
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
    os.makedirs(out_dir, exist_ok=True)

    all_maps = []; all_heatmaps = []; all_starts = []; all_goals = []

    t0 = time.time()
    for mname, (marr, start, goal) in maps.items():
        gm = GridMap(marr)
        map_32 = upsample_map(marr, size)
        successes = 0
        print(f"\n{mname}: target {runs_per_map} runs ...")
        for run in range(runs_per_map):
            planner = InformedRRTStar(gm, start, goal, max_iter=max_iter,
                                     max_step=2.0, rewire_radius=5.0, goal_sample_rate=0.05)
            path, _ = planner.plan()
            if not path: continue
            successes += 1
            sampled = uniform_sample_path(path, n_pts)
            hm = make_heatmap(sampled, size=size, sigma=sigma, radius=radius)
            all_maps.append(map_32.copy())
            all_heatmaps.append(hm)
            # Normalize start/goal to [0,1] relative to 20x20 map
            all_starts.append((start[0]/20.0, start[1]/20.0))
            all_goals.append((goal[0]/20.0, goal[1]/20.0))
            if (run+1)%500 == 0:
                elapsed = time.time()-t0
                hm_pos = (hm>0.5).mean()
                print(f"  {run+1}/{runs_per_map}  success={successes}  "
                      f"hm>0.5={hm_pos:.1%}  time={elapsed:.0f}s")
        print(f"  Done: {successes}/{runs_per_map}  ({successes/runs_per_map:.0%})")

    total = len(all_maps)
    print(f"\nTotal samples: {total}  Time: {time.time()-t0:.0f}s")

    # Shuffle
    indices = list(range(total))
    random.shuffle(indices)
    n_train = int(total * 0.8)
    n_val = int(total * 0.1)

    train_idx = indices[:n_train]
    val_idx = indices[n_train:n_train+n_val]
    # test indices reserved for the 3 standard maps (not included in training)

    def pack(idx_list):
        return {
            "maps": torch.from_numpy(np.stack([all_maps[i] for i in idx_list])).unsqueeze(1).float(),
            "heatmaps": torch.from_numpy(np.stack([all_heatmaps[i] for i in idx_list])).unsqueeze(1).float(),
            "starts": torch.from_numpy(np.array([all_starts[i] for i in idx_list], dtype=np.float32)),
            "goals": torch.from_numpy(np.array([all_goals[i] for i in idx_list], dtype=np.float32)),
        }

    train = pack(train_idx)
    val = pack(val_idx)

    torch.save(train, os.path.join(out_dir, "final_32_train_v2.pt"))
    torch.save(val, os.path.join(out_dir, "final_32_val_v2.pt"))

    for label, d in [("train", train), ("val", val)]:
        hms = d["heatmaps"]
        print(f"  {label}: {len(hms)} samples, hm_mean={hms.mean():.4f}, "
              f"hm>0.5={(hms>0.5).float().mean():.2%}")
    print(f"\nSaved: data/final_32_train_v2.pt  data/final_32_val_v2.pt")

if __name__ == "__main__":
    main()
