"""Multi-dimensional evaluation: DG-RRT* vs RRT* on 3 maps.

Tracks: success rate, avg first-path iteration, avg time, avg cost.
"""

import math, os, random, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.collision import is_collision_free_edge, is_collision_free_point
from utils.geometry import euclidean_distance, steer
from utils.grid_map import GridMap
from planners.rrt_star_base import Node, RRTStarBase
from planners.diffusion_guided_rrt_star import DiffusionGuidedRRTStar


class InformedRRTStar(RRTStarBase):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.c_best = float("inf")
        self._c_min = euclidean_distance(self.start, self.goal)
        self._xc = ((self.start[0]+self.goal[0])/2, (self.start[1]+self.goal[1])/2)
        self._th = math.atan2(self.goal[1]-self.start[1], self.goal[0]-self.start[0])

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


def eval_planner(planner, max_iter):
    """Run planner and return (success, first_path_iter, time_ms, best_cost)."""
    planner.nodes = [Node(planner.start[0], planner.start[1], parent=None, cost=0.0)]
    gm = planner.grid_map
    best_cost = float("inf")
    best_goal = None
    first_path_iter = None

    if isinstance(planner, DiffusionGuidedRRTStar):
        planner.guidance_samples_used = 0
        planner.cache_refreshes = 0
        planner.path_improvements = 0
        planner.current_p_guidance = planner.p_guidance_min
        planner.c_best = float("inf")
        planner.best_cost_this_run = float("inf")
        planner.cache.clear()
        planner.cache_condition_hash = -1

    t0 = time.perf_counter()

    for i in range(max_iter):
        sample = planner._random_sample()
        nearest = planner._nearest(planner.nodes, sample)
        new_pt = steer(nearest.pt, sample, planner.max_step)
        if new_pt == nearest.pt: continue
        if not is_collision_free_edge(nearest.pt, new_pt, gm): continue

        nn = Node(new_pt[0], new_pt[1], parent=nearest,
                  cost=nearest.cost+euclidean_distance(nearest.pt, new_pt))
        nr = planner._near_nodes(nn)
        planner._choose_parent(nn, nr)
        planner.nodes.append(nn)
        planner._rewire(nn, nr)

        dg = euclidean_distance(nn.pt, planner.goal)
        if dg < planner.max_step and is_collision_free_edge(nn.pt, planner.goal, gm):
            c = nn.cost + dg
            if c < best_cost:
                best_cost = c
                best_goal = Node(planner.goal[0], planner.goal[1], parent=nn, cost=c)
                if first_path_iter is None:
                    first_path_iter = i + 1
                if isinstance(planner, DiffusionGuidedRRTStar):
                    planner.best_cost_this_run = best_cost
                    planner.c_best = best_cost
                    planner.current_p_guidance = min(planner.p_guidance_max,
                        planner.current_p_guidance + planner.p_guidance_gamma)
                    planner.path_improvements += 1

        if isinstance(planner, InformedRRTStar) and best_cost < float("inf"):
            planner.c_best = best_cost

    elapsed = (time.perf_counter() - t0) * 1000
    return best_cost < float("inf"), first_path_iter, elapsed, best_cost


def _wall_h(m, row, gap_col, gap_width=2):
    m[row, :gap_col] = True; m[row, gap_col+gap_width:] = True


def main():
    repo = os.path.dirname(os.path.abspath(__file__))
    model_p = os.path.join(repo, "models", "final_32", "model_best.pt")
    device = "cuda"
    runs, max_iter = 50, 2000
    random.seed(42); np.random.seed(42); torch.manual_seed(42)

    rrt_kw = dict(max_iter=max_iter, max_step=2.0, rewire_radius=5.0, goal_sample_rate=0.05)
    dg_kw = dict(p_guidance=0.3, p_guidance_min=0.3, p_guidance_max=0.3,
                 p_guidance_gamma=0.0, ddim_steps=5, cache_size=200)

    maps = {}
    m1 = np.zeros((20,20), dtype=bool)
    _wall_h(m1,5,7,3); _wall_h(m1,10,12,2); _wall_h(m1,15,6,3)
    maps["narrow_passage"] = (m1, (3.0,2.0), (17.0,18.0))
    m2 = np.zeros((20,20), dtype=bool)
    _wall_h(m2,3,14,3); _wall_h(m2,7,3,3); _wall_h(m2,11,14,3); _wall_h(m2,16,5,3)
    maps["maze"] = (m2, (2.0,2.0), (18.0,18.0))
    ch = [3,6,9,12,15,17]
    m3 = np.ones((20,20), dtype=bool)
    for i,c in enumerate(ch):
        if i%2==0:
            for r in range(1,19): m3[r,c]=False
        else:
            for r in range(18,0,-1): m3[r,c]=False
    for c in range(ch[0],ch[-1]+1):
        if c not in ch: m3[1,c]=False; m3[18,c]=False
    maps["extreme_narrow"] = (m3, (float(ch[0]),1.0), (float(ch[-1]),18.0))

    configs = [
        ("RRT* (baseline)", RRTStarBase, "", {}),
        ("Informed RRT*", InformedRRTStar, "", {}),
        ("DG-RRT* reg32 (p=0.3)", DiffusionGuidedRRTStar, model_p, dg_kw),
    ]

    print(f"\n{'='*80}")
    print(f"Multi-Dimensional Evaluation: RUNS={runs}, ITER={max_iter}")
    print(f"{'='*80}\n")

    all_r = {}
    for mname, (arr, s, g) in maps.items():
        gm = GridMap(arr); all_r[mname] = {}
        print(f"[{mname}]")
        for label, cls, mpath, ekw in configs:
            successes = 0; first_iters = []; times = []; costs = []
            for _ in range(runs):
                if cls is DiffusionGuidedRRTStar:
                    p = cls(gm, s, g, model_path=mpath, device=device, **ekw, **rrt_kw)
                else:
                    p = cls(gm, s, g, **rrt_kw)
                ok, fi, et, cost = eval_planner(p, max_iter)
                if ok:
                    successes += 1; costs.append(cost)
                    if fi is not None: first_iters.append(fi)
                times.append(et)

            succ_rate = successes / runs * 100
            avg_iter = np.mean(first_iters) if first_iters else 0
            avg_time = np.mean(times)
            avg_cost = np.mean(costs) if costs else 0.0
            all_r[mname][label] = {"succ": succ_rate, "iters": avg_iter,
                                    "time": avg_time, "cost": avg_cost}
            print(f"  {label:30s}: succ={succ_rate:.0f}%  "
                  f"iters={avg_iter:.0f}  time={avg_time:.0f}ms  cost={avg_cost:.2f}")

    # Speedup ratio
    print(f"\n{'='*80}")
    print("## Efficiency Analysis")
    print(f"{'='*80}\n")
    print("| Map | Planner | Success % | Avg Iters | Avg Time (ms) | Avg Cost | Speedup vs RRT* |")
    print("|-----|---------|----------:|----------:|--------------:|---------:|----------------:|")
    for mname in maps:
        r_base = all_r[mname]["RRT* (baseline)"]
        for vi, (label, _, _, _) in enumerate(configs):
            r = all_r[mname][label]
            spd = r_base["iters"] / r["iters"] if r["iters"] > 0 and "RRT*" not in label else 1.0
            spd_str = f"{spd:.2f}x" if spd != 1.0 else "--"
            print(f"| {mname if vi==0 else '':15s} | {label:30s} | "
                  f"{r['succ']:.0f}% | {r['iters']:.0f} | {r['time']:.0f} | "
                  f"{r['cost']:.2f} | {spd_str} |")

    # Compute improvement ratios
    print(f"\n## DG-RRT* Improvement vs RRT*\n")
    for mname in maps:
        r_rt = all_r[mname]["RRT* (baseline)"]
        r_dg = all_r[mname]["DG-RRT* reg32 (p=0.3)"]
        if r_rt["succ"] > 0 and r_dg["succ"] > 0:
            cost_d = (r_dg["cost"] - r_rt["cost"]) / r_rt["cost"] * 100
            iter_d = (r_dg["iters"] - r_rt["iters"]) / r_rt["iters"] * 100
            print(f"  {mname:20s}: cost {cost_d:+.1f}%  iters {iter_d:+.1f}%  "
                  f"({r_dg['iters']:.0f} vs {r_rt['iters']:.0f})")


if __name__ == "__main__":
    main()
