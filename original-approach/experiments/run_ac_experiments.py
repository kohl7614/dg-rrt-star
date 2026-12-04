"""Full experiment reproduction: 3 standard maps × 50 trials × 2000 iterations.
Baselines: RRT*, Informed RRT*, DG-RRT* (our method).
Records: path cost, first-solution iteration, planning time, success rate.
Matches paper Section 3.1 exactly.
"""
import math, os, random, sys, time, json
from typing import Dict, List, Tuple
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.grid_map import GridMap
from utils.collision import is_collision_free_edge, is_collision_free_point
from utils.geometry import euclidean_distance, steer
from planners.rrt_star_base import Node, RRTStarBase
from models.unet_32 import UNet_Medium

Point = Tuple[float, float]
SIZE = 32
P_GUIDANCE = 0.3
MAX_ITER = 2000
STEP = 2.0
REWIRE = 5.0

# ============================================================================
# Standard map definitions (paper test maps)
# ============================================================================

def _wall_h(m, row, gap_col, gap_width=2):
    m[row, :gap_col] = True; m[row, gap_col+gap_width:] = True

def build_standard_maps():
    m = {}
    m1 = np.zeros((20, 20), dtype=bool)
    _wall_h(m1, 5, 7, 3); _wall_h(m1, 10, 12, 2); _wall_h(m1, 15, 6, 3)
    m["narrow_passage"] = (m1, (3.0, 2.0), (17.0, 18.0))
    m2 = np.zeros((20, 20), dtype=bool)
    _wall_h(m2, 3, 14, 3); _wall_h(m2, 7, 3, 3); _wall_h(m2, 11, 14, 3); _wall_h(m2, 16, 5, 3)
    m["maze"] = (m2, (2.0, 2.0), (18.0, 18.0))
    ch = [3, 6, 9, 12, 15, 17]
    m3 = np.ones((20, 20), dtype=bool)
    for i, c in enumerate(ch):
        if i % 2 == 0:
            for r in range(1, 19): m3[r, c] = False
        else:
            for r in range(18, 0, -1): m3[r, c] = False
    for c in range(ch[0], ch[-1]+1):
        if c not in ch: m3[1, c] = False; m3[18, c] = False
    m["extreme_narrow"] = (m3, (float(ch[0]), 1.0), (float(ch[-1]), 18.0))
    return m

def upsample_map(m, size=SIZE):
    out = np.zeros((size, size), dtype=np.float32)
    for y in range(size):
        for x in range(size):
            sy = min(int(y / size * 20), 19)
            sx = min(int(x / size * 20), 19)
            out[y, x] = 1.0 if m[sy, sx] else 0.0
    return out

# ============================================================================
# RRT* (standard)
# ============================================================================

class StandardRRTStar(RRTStarBase):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.first_solution_iter = None

    def plan(self):
        bc = float("inf"); bg = None
        for it in range(self.max_iter):
            s = self._random_sample()
            n = self._nearest(self.nodes, s)
            np_ = steer(n.pt, s, self.max_step)
            if np_ == n.pt: continue
            if not is_collision_free_edge(n.pt, np_, self.grid_map): continue
            nn = Node(np_[0], np_[1], parent=n, cost=n.cost + euclidean_distance(n.pt, np_))
            nr = self._near_nodes(nn); self._choose_parent(nn, nr)
            self.nodes.append(nn); self._rewire(nn, nr)
            dg = euclidean_distance(nn.pt, self.goal)
            if dg < self.max_step and is_collision_free_edge(nn.pt, self.goal, self.grid_map):
                c = nn.cost + dg
                if c < bc:
                    bc = c
                    if self.first_solution_iter is None:
                        self.first_solution_iter = it + 1
                bg = Node(self.goal[0], self.goal[1], parent=nn, cost=c)
        if bg:
            p = []; cur = bg
            while cur: p.append((cur.x, cur.y)); cur = cur.parent
            p.reverse(); return p, bc
        return [], float("inf")

# ============================================================================
# Informed RRT*
# ============================================================================

class InformedRRTStar(StandardRRTStar):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.c_best = float("inf")
        self._c_min = euclidean_distance(self.start, self.goal)
        self._xc = ((self.start[0]+self.goal[0])/2, (self.start[1]+self.goal[1])/2)
        self._th = math.atan2(self.goal[1]-self.start[1], self.goal[0]-self.start[0])

    def plan(self):
        bc = float("inf"); bg = None
        for it in range(self.max_iter):
            s = self._random_sample()
            n = self._nearest(self.nodes, s)
            np_ = steer(n.pt, s, self.max_step)
            if np_ == n.pt: continue
            if not is_collision_free_edge(n.pt, np_, self.grid_map): continue
            nn = Node(np_[0], np_[1], parent=n, cost=n.cost + euclidean_distance(n.pt, np_))
            nr = self._near_nodes(nn); self._choose_parent(nn, nr)
            self.nodes.append(nn); self._rewire(nn, nr)
            dg = euclidean_distance(nn.pt, self.goal)
            if dg < self.max_step and is_collision_free_edge(nn.pt, self.goal, self.grid_map):
                c = nn.cost + dg
                if c < bc:
                    bc = c; self.c_best = bc
                    if self.first_solution_iter is None:
                        self.first_solution_iter = it + 1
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
        a1 = self.c_best / 2
        a2 = math.sqrt(max(a1*a1 - (self._c_min/2)**2, 1e-12))
        for _ in range(100):
            r = math.sqrt(random.random()); angle = random.random() * 2 * math.pi
            ux, uy = r * math.cos(angle) * a1, r * math.sin(angle) * a2
            c, s = math.cos(self._th), math.sin(self._th)
            x, y = ux*c - uy*s + self._xc[0], ux*s + uy*c + self._xc[1]
            if is_collision_free_point(x, y, self.grid_map): return (x, y)
        return None

# ============================================================================
# DG-RRT* (our method)
# ============================================================================

class DGGuidedRRTStar(StandardRRTStar):
    def __init__(self, *a, model=None, p_guidance=0.3, device="cuda", **kw):
        super().__init__(*a, **kw)
        self.model = model
        self.p_guidance = p_guidance
        self.device = device
        self.map_32 = None

    def set_map(self, map_32):
        self.map_32 = map_32

    def _make_condition(self):
        """Build FiLM condition: normalize start/goal to [0,1]."""
        return torch.tensor([[
            self.start[0] / 20.0, self.start[1] / 20.0,
            self.goal[0] / 20.0, self.goal[1] / 20.0,
        ]], device=self.device, dtype=torch.float32)

    def _predict_heatmap(self):
        if self.model is None or self.map_32 is None:
            return None
        x = torch.from_numpy(self.map_32).unsqueeze(0).unsqueeze(0).float().to(self.device)
        cond = self._make_condition()
        with torch.no_grad():
            pred = torch.sigmoid(self.model(x, cond))[0, 0].cpu().numpy()
        return pred

    def _random_sample(self):
        if self.map_32 is not None and random.random() < self.p_guidance:
            hm = self._predict_heatmap()
            if hm is not None:
                # Fast rejection sampling from heatmap
                for _ in range(50):
                    gx = random.randint(0, SIZE - 1)
                    gy = random.randint(0, SIZE - 1)
                    if random.random() < hm[gy, gx]:
                        x = gx / (SIZE - 1) * 20.0
                        y = gy / (SIZE - 1) * 20.0
                        if is_collision_free_point(x, y, self.grid_map):
                            return (float(x), float(y))
        return super()._random_sample()

# ============================================================================
# Experiment runner
# ============================================================================

def run_trial(planner_cls, gm, start, goal, map_32=None, **kwargs):
    t0 = time.time()
    planner = planner_cls(gm, start, goal, max_iter=MAX_ITER, max_step=STEP,
                          rewire_radius=REWIRE, goal_sample_rate=0.05, **kwargs)
    if map_32 is not None and hasattr(planner, 'set_map'):
        planner.set_map(map_32)
    path, cost = planner.plan()
    elapsed = time.time() - t0
    success = len(path) > 0
    first_iter = getattr(planner, 'first_solution_iter', None)
    return {
        "success": success,
        "cost": cost if success else float("inf"),
        "first_iter": first_iter if first_iter is not None else MAX_ITER,
        "time": elapsed,
        "path_len": len(path),
    }

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, default="models/final_32_ac/model_best.pt")
    parser.add_argument("--trials", type=int, default=50)
    parser.add_argument("--p_guidance", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=str, default="experiments/ac_results.json")
    args = parser.parse_args()

    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Load model
    model = UNet_Medium(in_channels=1, out_channels=1, use_condition=True, cond_dim=4).to(device)
    if os.path.exists(os.path.join(repo, args.model_path)):
        ckpt = torch.load(os.path.join(repo, args.model_path), map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        print(f"Loaded model: {args.model_path} (val_dice={ckpt.get('val_dice', 'N/A')})")
    else:
        print(f"WARNING: Model not found at {args.model_path}, using random weights")

    model.eval()

    maps = build_standard_maps()
    algorithms = {
        "RRT*": lambda gm, s, g, m32: run_trial(StandardRRTStar, gm, s, g),
        "Informed RRT*": lambda gm, s, g, m32: run_trial(InformedRRTStar, gm, s, g),
        "DG-RRT* (ours)": lambda gm, s, g, m32: run_trial(
            DGGuidedRRTStar, gm, s, g, map_32=m32, model=model, p_guidance=args.p_guidance, device=device
        ),
    }

    all_results = {}
    for mname, (marr_20, start, goal) in maps.items():
        gm = GridMap(marr_20)
        map_32 = upsample_map(marr_20, SIZE)
        print(f"\n{'='*60}")
        print(f"Map: {mname} | start=({start[0]:.1f},{start[1]:.1f}) goal=({goal[0]:.1f},{goal[1]:.1f})")
        print(f"{'='*60}")

        for alg_name, alg_fn in algorithms.items():
            print(f"\n  {alg_name}: {args.trials} trials...")
            results = []
            for trial in range(args.trials):
                seed = args.seed + trial
                random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
                r = alg_fn(gm, start, goal, map_32)
                results.append(r)

            successes = [r for r in results if r["success"]]
            succ_rate = len(successes) / len(results)
            if successes:
                avg_cost = np.mean([r["cost"] for r in successes])
                avg_first = np.mean([r["first_iter"] for r in successes])
                avg_time = np.mean([r["time"] for r in successes])
            else:
                avg_cost = float("inf"); avg_first = MAX_ITER; avg_time = 0

            key = f"{mname}/{alg_name}"
            all_results[key] = {
                "success_rate": succ_rate,
                "avg_cost": float(avg_cost),
                "avg_first_solution_iter": float(avg_first),
                "avg_time": float(avg_time),
                "trials": args.trials,
            }

            print(f"    Success: {succ_rate:.0%} | Cost: {avg_cost:.2f} | "
                  f"First sol: {avg_first:.0f} iter | Time: {avg_time:.3f}s")

    # Save
    out_path = os.path.join(repo, args.output)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved: {out_path}")

    # ======================================================================
    # Table 1: Summary
    # ======================================================================
    print(f"\n{'='*80}")
    print("TABLE 1: Planning Performance Comparison (Mean ± Std)")
    print(f"{'='*80}")
    print(f"{'Map':<18} {'Algorithm':<16} {'Success':>8} {'Cost':>10} {'1st Sol':>10} {'Time(s)':>10}")
    print(f"{'-'*18} {'-'*16} {'-'*8} {'-'*10} {'-'*10} {'-'*10}")

    for mname in maps:
        for alg_name in algorithms:
            key = f"{mname}/{alg_name}"
            r = all_results[key]
            print(f"{mname:<18} {alg_name:<16} {r['success_rate']:>7.0%}  "
                  f"{r['avg_cost']:>9.2f} {r['avg_first_solution_iter']:>9.0f}  "
                  f"{r['avg_time']:>9.3f}")

    print(f"\nDone.")

if __name__ == "__main__":
    main()
