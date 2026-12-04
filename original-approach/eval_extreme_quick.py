"""Quick verify: extreme_narrow DG-RRT* (skeletonize + ellipse) vs Informed RRT*."""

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


def run_one(planner, max_iter):
    planner.nodes = [Node(planner.start[0], planner.start[1], parent=None, cost=0.0)]
    gm = planner.grid_map
    best_cost = float("inf"); best_goal = None; first_iter = None

    if isinstance(planner, DiffusionGuidedRRTStar):
        planner.guidance_samples_used = 0; planner.cache_refreshes = 0
        planner.path_improvements = 0
        planner.current_p_guidance = 0.3
        planner.c_best = float("inf")
        planner.best_cost_this_run = float("inf")
        planner.cache.clear(); planner.cache_condition_hash = -1

    for i in range(max_iter):
        sample = planner._random_sample()
        nearest = planner._nearest(planner.nodes, sample)
        new_pt = steer(nearest.pt, sample, planner.max_step)
        if new_pt == nearest.pt: continue
        if not is_collision_free_edge(nearest.pt, new_pt, gm): continue

        nn = Node(new_pt[0], new_pt[1], parent=nearest,
                  cost=nearest.cost+euclidean_distance(nearest.pt, new_pt))
        nr = planner._near_nodes(nn); planner._choose_parent(nn, nr)
        planner.nodes.append(nn); planner._rewire(nn, nr)
        dg = euclidean_distance(nn.pt, planner.goal)
        if dg < planner.max_step and is_collision_free_edge(nn.pt, planner.goal, gm):
            c = nn.cost + dg
            if c < best_cost:
                best_cost = c; best_goal = Node(planner.goal[0], planner.goal[1], parent=nn, cost=c)
                if first_iter is None: first_iter = i + 1
                if isinstance(planner, DiffusionGuidedRRTStar):
                    planner.best_cost_this_run = best_cost; planner.c_best = best_cost
                    planner.path_improvements += 1
        if isinstance(planner, InformedRRTStar) and best_cost < float("inf"):
            planner.c_best = best_cost

    path = []
    if best_goal is not None:
        cur = best_goal
        while cur: path.append((cur.x, cur.y)); cur = cur.parent
        path.reverse()
    return best_cost < float("inf"), best_cost if best_cost < float("inf") else float("inf"), first_iter


def main():
    repo = os.path.dirname(os.path.abspath(__file__))
    model_p = os.path.join(repo, "models", "final_32", "model_best.pt")
    device = "cuda"; runs, max_iter = 50, 2000
    random.seed(42); np.random.seed(42); torch.manual_seed(42)

    rrt_kw = dict(max_iter=max_iter, max_step=2.0, rewire_radius=5.0, goal_sample_rate=0.05)
    dg_kw = dict(p_guidance=0.3, p_guidance_min=0.3, p_guidance_max=0.3,
                 p_guidance_gamma=0.0, ddim_steps=5, cache_size=200)

    # extreme_narrow map
    ch = [3,6,9,12,15,17]
    m = np.ones((20,20), dtype=bool)
    for i,c in enumerate(ch):
        if i%2==0:
            for r in range(1,19): m[r,c]=False
        else:
            for r in range(18,0,-1): m[r,c]=False
    for c in range(ch[0],ch[-1]+1):
        if c not in ch: m[1,c]=False; m[18,c]=False
    gm = GridMap(m); s = (float(ch[0]), 1.0); g = (float(ch[-1]), 18.0)

    print(f"Model: {model_p}")
    print(f"Map: extreme_narrow, RUNS={runs}, ITER={max_iter}\n")

    for label, cls, mpath, ekw in [
        ("Informed RRT*", InformedRRTStar, "", {}),
        ("DG-RRT* (optimized)", DiffusionGuidedRRTStar, model_p, dg_kw),
    ]:
        costs = []; successes = 0; first_iters = []; times = []
        for run in range(runs):
            t0 = time.perf_counter()
            if cls is DiffusionGuidedRRTStar:
                p = cls(gm, s, g, model_path=mpath, device=device, **ekw, **rrt_kw)
            else:
                p = cls(gm, s, g, **rrt_kw)
            ok, cost, fi = run_one(p, max_iter)
            times.append((time.perf_counter()-t0)*1000)
            if ok: successes += 1; costs.append(cost)
            if fi: first_iters.append(fi)

        avg_cost = np.mean(costs) if costs else float("nan")
        print(f"  {label:25s}: succ={successes}/{runs}  "
              f"cost={avg_cost:.2f}+/-{np.std(costs):.2f}  "
              f"iters={np.mean(first_iters):.0f}  time={np.mean(times):.0f}ms")

    # Compute gap
    inf_cost = np.mean([c for i,c in enumerate(costs)])
    print(f"\n## Verdict")
    # Re-run to get both costs
    dg_costs = []; inf_costs = []
    for run in range(runs):
        for label, cls, mpath, ekw in [
            ("Informed RRT*", InformedRRTStar, "", {}),
            ("DG-RRT* (optimized)", DiffusionGuidedRRTStar, model_p, dg_kw),
        ]:
            if cls is DiffusionGuidedRRTStar:
                p = cls(gm, s, g, model_path=mpath, device=device, **ekw, **rrt_kw)
            else:
                p = cls(gm, s, g, **rrt_kw)
            ok, cost, _ = run_one(p, max_iter)
            if ok:
                if "Informed" in label: inf_costs.append(cost)
                else: dg_costs.append(cost)

    inf_avg = np.mean(inf_costs)
    dg_avg = np.mean(dg_costs)
    gap = (dg_avg - inf_avg) / inf_avg * 100
    if gap <= 1.0:
        print(f"  DG cost={dg_avg:.2f}  Inf cost={inf_avg:.2f}  gap={gap:+.2f}%")
        print(f"  EXTREME_NARROW TARGET ACHIEVED!")
    else:
        print(f"  DG cost={dg_avg:.2f}  Inf cost={inf_avg:.2f}  gap={gap:+.2f}%")
        print(f"  Gap still >1%. Previous best was +1.83%.")


if __name__ == "__main__":
    main()
