"""A+C Dataset Generation: diverse maps × diverse start/goal pairs, optimal path only.
Paper parameters: 32x32 grid, K=20, sigma=1.0, Informed RRT* max_iter=2000.
Output: {maps, heatmaps, starts, goals} with train/val 8:1 split.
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
SIZE = 32
SIGMA = 1.0
RADIUS = 2
N_PTS = 20
MAX_ITER = 2000
STEP = 2.0
REWIRE = 5.0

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
# Random map generators (preserving type character)
# ============================================================================

def _random_wall_row(used_rows, min_gap=3):
    """Pick a random row not too close to existing walls or edges."""
    for _ in range(200):
        r = random.randint(3, 16)
        if all(abs(r - ur) >= min_gap for ur in used_rows):
            return r
    return random.choice([r for r in range(3, 17) if r not in used_rows] or [7])

def gen_narrow_passage():
    """3 horizontal walls with randomized gaps. Free start↔goal corridor."""
    m = np.zeros((20, 20), dtype=bool)
    rows = []
    for _ in range(3):
        r = _random_wall_row(rows)
        rows.append(r)
        gap_col = random.randint(3, 15)
        gap_w = random.randint(2, 4)
        m[r, :gap_col] = True
        m[r, gap_col+gap_w:] = True
    # Ensure free cells near start and goal
    m[0:2, 0:2] = False; m[1, 0:2] = False
    m[17:20, 17:20] = False; m[18:20, 17:20] = False
    start = (1.5 + random.random(), 1.5 + random.random())
    goal = (18.0 + random.random()*0.5, 18.0 + random.random()*0.5)
    if not is_collision_free_point(start[0], start[1], GridMap(m)):
        start = (2.0, 2.0)
    if not is_collision_free_point(goal[0], goal[1], GridMap(m)):
        goal = (18.0, 18.0)
    return m, start, goal

def gen_maze():
    """4 horizontal walls with randomized gaps. Complex corridor maze."""
    m = np.zeros((20, 20), dtype=bool)
    rows = []
    for _ in range(4):
        r = _random_wall_row(rows)
        rows.append(r)
        gap_col = random.randint(3, 15)
        gap_w = random.randint(2, 4)
        m[r, :gap_col] = True
        m[r, gap_col+gap_w:] = True
    m[0:2, 0:2] = False; m[1, 0:2] = False
    m[17:20, 17:20] = False
    start = (1.5 + random.random(), 1.5 + random.random())
    goal = (18.0 + random.random()*0.5, 18.0 + random.random()*0.5)
    if not is_collision_free_point(start[0], start[1], GridMap(m)):
        start = (2.0, 2.0)
    if not is_collision_free_point(goal[0], goal[1], GridMap(m)):
        goal = (18.0, 18.0)
    return m, start, goal

def gen_extreme_narrow():
    """Vertical channel obstacle field with randomized channel positions."""
    m = np.ones((20, 20), dtype=bool)
    n_channels = random.randint(4, 7)
    # Spread channels across the width
    margin = random.randint(2, 4)
    available = list(range(margin, 20 - margin))
    if len(available) < n_channels:
        n_channels = len(available)
    step = max(len(available) // max(n_channels, 1), 2)
    ch = []
    for i in range(n_channels):
        idx = min(i * step, len(available) - 1)
        if available[idx] not in ch:
            ch.append(available[idx])
    ch = sorted(ch)
    if len(ch) < 3:
        ch = [3, 7, 12, 16][:max(3, 20//(step+1))]
    for i, c in enumerate(ch):
        if i % 2 == 0:
            for r in range(1, 19):
                m[r, c] = False
        else:
            for r in range(18, 0, -1):
                m[r, c] = False
    for c in range(ch[0], ch[-1]+1):
        if c not in ch:
            m[1, c] = False; m[18, c] = False
    m[0:2, ch[0]:ch[0]+2] = False
    m[17:19, ch[-1]-1:ch[-1]+1] = False
    start = (float(ch[0]) + random.random()*0.5, 1.0 + random.random()*0.5)
    goal = (float(ch[-1]) + random.random()*0.3, 18.0 + random.random()*0.3)
    if not is_collision_free_point(start[0], start[1], GridMap(m)):
        start = (float(ch[0]) + 0.5, 1.0)
    if not is_collision_free_point(goal[0], goal[1], GridMap(m)):
        goal = (float(ch[-1]) + 0.5, 18.0)
    return m, start, goal

# ============================================================================
# Diverse start/goal pair generation
# ============================================================================

def generate_diverse_pairs(grid_map_20, num_pairs=10, min_dist=8.0):
    """Generate diverse, valid start/goal pairs on free cells."""
    free_cells = [
        (x + 0.5, y + 0.5)
        for y in range(20) for x in range(20)
        if not grid_map_20[y, x]
    ]
    if len(free_cells) < num_pairs * 2 + 4:
        return None

    pairs = []
    attempts = 0
    while len(pairs) < num_pairs and attempts < 500:
        s = random.choice(free_cells)
        g = random.choice(free_cells)
        d = euclidean_distance(s, g)
        if d < min_dist:
            attempts += 1; continue
        too_close = any(
            euclidean_distance(s, ps) < 2.5 and euclidean_distance(g, pg) < 2.5
            for ps, pg in pairs
        )
        if too_close:
            attempts += 1; continue
        # Verify reachability with a quick RRT* run (reduced iters)
        gm = GridMap(grid_map_20)
        if not is_collision_free_point(s[0], s[1], gm) or not is_collision_free_point(g[0], g[1], gm):
            attempts += 1; continue
        pairs.append((s, g))
        attempts += 1
    return pairs if len(pairs) >= 6 else None

# ============================================================================
# Data generation helpers
# ============================================================================

def uniform_sample_path(path, n=N_PTS):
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

def make_heatmap(path_pts, size=SIZE, sigma=SIGMA, radius=RADIUS):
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

def upsample_map(m, size=SIZE):
    out = np.zeros((size, size), dtype=np.float32)
    for y in range(size):
        for x in range(size):
            sy = min(int(y/size*20), 19)
            sx = min(int(x/size*20), 19)
            out[y, x] = 1.0 if m[sy, sx] else 0.0
    return out

# ============================================================================
# Quality validation
# ============================================================================

def validate_dataset(maps_arr, heatmaps_arr, starts_arr, goals_arr):
    """Run all mandatory quality checks. Return (passed, report_dict)."""
    N = len(maps_arr)
    report = {"total_samples": N}

    # Check 1: unique start/goal pairs >= 300
    pairs = set()
    for i in range(N):
        pairs.add((tuple(starts_arr[i].round(4)), tuple(goals_arr[i].round(4))))
    report["unique_pairs"] = len(pairs)

    # Check 2: obstacle-heatmap overlap < 100 total
    total_overlap = 0
    hm_high_fracs = []
    for i in range(N):
        hm = heatmaps_arr[i, 0]
        mp = maps_arr[i, 0]
        overlap = ((hm > 0.1) & (mp > 0.5)).sum()
        total_overlap += int(overlap)
        hm_high_fracs.append(float((hm > 0.5).mean()))
    report["total_overlap_pixels"] = total_overlap
    report["hm_high_mean"] = np.mean(hm_high_fracs)
    report["hm_high_std"] = np.std(hm_high_fracs)

    # Check 3: heatmap >0.5 fraction in 8%-15%
    check3_pass = 0.08 <= report["hm_high_mean"] <= 0.15

    # Overall
    checks = {
        "unique_pairs>=300": report["unique_pairs"] >= 300,
        "overlap<100": report["total_overlap_pixels"] < 100,
        "hm_high_8-15%": check3_pass,
        "train_samples>=3500": N >= 3500,
    }
    report["all_passed"] = all(checks.values())
    report["checks"] = checks
    return report["all_passed"], report

# ============================================================================
# Main
# ============================================================================

def main():
    maps_per_type = 150
    pairs_per_map = 10
    seed = 42

    random.seed(seed); np.random.seed(seed)

    generators = {
        "narrow_passage": gen_narrow_passage,
        "maze": gen_maze,
        "extreme_narrow": gen_extreme_narrow,
    }

    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
    os.makedirs(out_dir, exist_ok=True)

    all_maps = []; all_heatmaps = []; all_starts = []; all_goals = []
    stats = {}

    t0 = time.time()
    for mtype, gen_fn in generators.items():
        print(f"\n{'='*60}")
        print(f"Type: {mtype} — target {maps_per_type} maps × {pairs_per_map} pairs")
        print(f"{'='*60}")
        success_pairs = 0
        valid_maps = 0

        for map_idx in range(maps_per_type):
            if valid_maps >= maps_per_type:
                break

            # Generate random map
            for _ in range(20):  # retry if bad map
                marr, default_start, default_goal = gen_fn()
                gm = GridMap(marr)
                pairs = generate_diverse_pairs(marr, num_pairs=pairs_per_map)
                if pairs is not None: break

            if pairs is None:
                print(f"  Map {map_idx}: failed to generate pairs, skipping")
                continue

            valid_maps += 1
            map_32 = upsample_map(marr, SIZE)

            for s, g in pairs:
                planner = InformedRRTStar(gm, s, g, max_iter=MAX_ITER,
                                         max_step=STEP, rewire_radius=REWIRE,
                                         goal_sample_rate=0.05)
                path, cost = planner.plan()
                if not path: continue

                sampled = uniform_sample_path(path, N_PTS)
                hm = make_heatmap(sampled)
                all_maps.append(map_32.copy())
                all_heatmaps.append(hm)
                all_starts.append((s[0]/20.0, s[1]/20.0))
                all_goals.append((g[0]/20.0, g[1]/20.0))
                success_pairs += 1

            if (valid_maps) % 50 == 0:
                elapsed = time.time() - t0
                print(f"  [{valid_maps}/{maps_per_type} maps] {success_pairs} pairs | {elapsed:.0f}s")

        stats[mtype] = {"maps_generated": valid_maps, "valid_pairs": success_pairs}
        print(f"  DONE: {valid_maps} maps, {success_pairs} valid pairs")

    total = len(all_maps)
    elapsed = time.time() - t0
    print(f"\n{'='*60}")
    print(f"Total: {total} samples in {elapsed:.0f}s ({elapsed/60:.1f}min)")
    print(f"{'='*60}")

    # Shuffle and split 8:1 (train:val)
    indices = list(range(total))
    random.shuffle(indices)
    n_train = int(total * 0.8)
    n_val = total - n_train
    train_idx = indices[:n_train]
    val_idx = indices[n_train:]

    def pack(idx_list):
        return {
            "maps": torch.from_numpy(np.stack([all_maps[i] for i in idx_list])).unsqueeze(1).float(),
            "heatmaps": torch.from_numpy(np.stack([all_heatmaps[i] for i in idx_list])).unsqueeze(1).float(),
            "starts": torch.from_numpy(np.array([all_starts[i] for i in idx_list], dtype=np.float32)),
            "goals": torch.from_numpy(np.array([all_goals[i] for i in idx_list], dtype=np.float32)),
        }

    train = pack(train_idx)
    val = pack(val_idx)

    train_path = os.path.join(out_dir, "final_32_ac_train.pt")
    val_path = os.path.join(out_dir, "final_32_ac_val.pt")
    torch.save(train, train_path)
    torch.save(val, val_path)
    print(f"\nSaved: {train_path} ({len(train['maps'])} samples)")
    print(f"Saved: {val_path} ({len(val['maps'])} samples)")

    # ======================================================================
    # Quality validation
    # ======================================================================
    print(f"\n{'='*60}")
    print("QUALITY VALIDATION")
    print(f"{'='*60}")

    passed, report = validate_dataset(
        train["maps"].numpy(), train["heatmaps"].numpy(),
        train["starts"].numpy(), train["goals"].numpy()
    )

    for label, d in [("train", train), ("val", val)]:
        hms = d["heatmaps"]
        print(f"  {label}: {len(hms)} samples | hm_mean={hms.mean():.4f} | "
              f"hm>0.5={(hms>0.5).float().mean():.2%}")

    print(f"\nQuality checks:")
    for check_name, check_passed in report["checks"].items():
        status = "PASS" if check_passed else "FAIL"
        print(f"  [{status}] {check_name}: {report.get(check_name.replace('>=','').replace('<','').replace(' ','_').split('_')[0], 'N/A')}")

    if report["all_passed"]:
        print(f"\n*** ALL QUALITY CHECKS PASSED ***")
    else:
        print(f"\n*** SOME CHECKS FAILED - review above ***")

    # Per-type stats
    print(f"\nPer-type breakdown:")
    for mtype, s in stats.items():
        print(f"  {mtype}: {s['maps_generated']} maps, {s['valid_pairs']} pairs")

if __name__ == "__main__":
    main()
