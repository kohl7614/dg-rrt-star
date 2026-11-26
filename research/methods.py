"""Three alternative ways to use a prior, and a runner that can warm-start.

Diagnosis behind this file
--------------------------
The submitted pipeline uses the heatmap **only as a sampling distribution**.
Two structural consequences:

1. it biases *where new nodes are tried*, but the tree still has to discover
   the goal from scratch, so the benefit is capped at "first solution sooner";
2. the final cost is decided by how many iterations are spent *after* the first
   solution, which sampling bias barely changes.

The alternative tested here treats the prior as an **initial solution** instead:

    proposal path  ->  validate  ->  seed the tree  ->  c_best from iteration 0
                   ->  the informed ellipse is active immediately

Once ``c_best`` is finite from the start, every sampling draw is already
restricted to the admissible ellipsoid, which is exactly the mechanism that the
submitted paper only switches on after its first solution.

Three variants are compared:

``warm``      warm start + uniform sampling inside the informed ellipse
``tube``      warm start + sampling inside a shrinking tube around the proposal
``adaptive``  the original heatmap sampling, but p controlled by the *yield*
              (fraction of draws that actually extended the tree) instead of a
              fixed constant
"""

from __future__ import annotations

import math
import os
import random
import sys
import time
from typing import List, Optional, Tuple

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import harness as H                                    # noqa: E402
from harness import (GuidedRRTStar, InformedRRTStar, Node,  # noqa: E402
                     Point, euclidean_distance, is_collision_free_edge,
                     is_collision_free_point, steer)
import planners.rrt_star_base as rrt_base               # noqa: E402


# ----------------------------------------------------------------------
# turning a grid path into a sparse, collision-free polyline
# ----------------------------------------------------------------------

def weighted_astar(gm, start: Point, goal: Point, w_inflate: float = 1.0):
    """8-connected A*; ``w_inflate`` > 1 inflates the heuristic (Weighted A*).

    Weighted A* is the clean way to synthesise a *sub-optimal but plausible*
    prior path: w = 1 is optimal, larger w trades optimality for speed, and the
    resulting cost ratio is monotone in w.  This is how we emulate "a model
    whose predicted path is close to, but not equal to, the optimum".
    """
    import heapq
    H_, W_ = gm.data.shape
    sx, sy = int(round(start[0])), int(round(start[1]))
    gx, gy = int(round(goal[0])), int(round(goal[1]))
    if gm.data[sy, sx] or gm.data[gy, gx]:
        return None
    h = lambda x, y: math.hypot(x - gx, y - gy)          # noqa: E731
    openq = [(h(sx, sy), 0.0, sx, sy)]
    g = {(sx, sy): 0.0}
    parent = {(sx, sy): None}
    nbrs = [(-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)]
    while openq:
        _, gc, x, y = heapq.heappop(openq)
        if (x, y) == (gx, gy):
            path, cur = [], (x, y)
            while cur is not None:
                path.append((float(cur[0]), float(cur[1])))
                cur = parent[cur]
            return path[::-1]
        if gc > g.get((x, y), math.inf):
            continue
        for dx, dy in nbrs:
            nx, ny = x + dx, y + dy
            if not (0 <= nx < W_ and 0 <= ny < H_) or gm.data[ny, nx]:
                continue
            if dx and dy and (gm.data[y, nx] or gm.data[ny, x]):
                continue                                  # no corner cutting
            ng = gc + math.hypot(dx, dy)
            if ng < g.get((nx, ny), math.inf):
                g[(nx, ny)] = ng
                parent[(nx, ny)] = (x, y)
                heapq.heappush(openq, (ng + w_inflate * h(nx, ny), ng, nx, ny))
    return None


def simplify(path: List[Point]) -> List[Point]:
    """Drop collinear grid points."""
    if len(path) <= 2:
        return list(path)
    out = [path[0]]
    for i in range(1, len(path) - 1):
        a, b, c = out[-1], path[i], path[i + 1]
        if abs((b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])) > 1e-9:
            out.append(b)
    out.append(path[-1])
    return out


def string_pull(path: List[Point], gm) -> List[Point]:
    """Greedy shortcut: connect i to the farthest visible j."""
    if len(path) <= 2:
        return list(path)
    out = [path[0]]
    i = 0
    while i < len(path) - 1:
        j = len(path) - 1
        while j > i + 1 and not is_collision_free_edge(path[i], path[j], gm):
            j -= 1
        out.append(path[j])
        i = j
    return out


def proposal_path(gm, start: Point, goal: Point, w_inflate: float = 1.0):
    """Weighted-A* + simplify + shortcut -> a feasible, sparse polyline."""
    raw = weighted_astar(gm, start, goal, w_inflate)
    if raw is None:
        return None
    pts = string_pull(simplify(raw), gm)
    # verify every segment
    for a, b in zip(pts, pts[1:]):
        if not is_collision_free_edge(a, b, gm):
            return None
    return pts


def perturbed_proposal(gm, start: Point, goal: Point,
                       alpha: float = 0.0, seed: int = 0):
    """A feasible path whose quality is controlled by *alpha*.

    Dijkstra on a cost field ``length * (1 + alpha * f)`` where ``f`` is a
    smooth random field in [0, 1].  ``alpha = 0`` returns the optimal path;
    larger alpha makes the path take a detour, which is how we emulate a
    learned model whose prediction is close to, but not exactly, optimal.
    The result is then string-pulled, so it is a continuous, collision-free
    polyline comparable to what a planner would produce.
    """
    import heapq
    from scipy.ndimage import gaussian_filter

    H_, W_ = gm.data.shape
    if alpha > 0:
        rng = np.random.default_rng(7000 + seed)
        f = gaussian_filter(rng.random((H_, W_)), sigma=10.0)
        f = (f - f.min()) / max(1e-9, f.max() - f.min())
    else:
        f = np.zeros((H_, W_))

    sx, sy = int(round(start[0])), int(round(start[1]))
    gx, gy = int(round(goal[0])), int(round(goal[1]))
    if gm.data[sy, sx] or gm.data[gy, gx]:
        return None

    dist = np.full((H_, W_), np.inf)
    dist[sy, sx] = 0.0
    parent = {}
    pq = [(0.0, sx, sy)]
    nbrs = [(-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)]
    while pq:
        d, x, y = heapq.heappop(pq)
        if d > dist[y, x]:
            continue
        if (x, y) == (gx, gy):
            break
        for dx, dy in nbrs:
            nx, ny = x + dx, y + dy
            if not (0 <= nx < W_ and 0 <= ny < H_) or gm.data[ny, nx]:
                continue
            if dx and dy and (gm.data[y, nx] or gm.data[ny, x]):
                continue
            step = math.hypot(dx, dy) * (1.0 + alpha * float(f[ny, nx]))
            nd = d + step
            if nd < dist[ny, nx]:
                dist[ny, nx] = nd
                parent[(nx, ny)] = (x, y)
                heapq.heappush(pq, (nd, nx, ny))

    if not np.isfinite(dist[gy, gx]):
        return None
    path, cur = [], (gx, gy)
    while cur != (sx, sy):
        path.append((float(cur[0]), float(cur[1])))
        cur = parent[cur]
    path.append((float(sx), float(sy)))
    path.reverse()
    pts = string_pull(simplify(path), gm)
    for a, b in zip(pts, pts[1:]):
        if not is_collision_free_edge(a, b, gm):
            return None
    return pts


def _dijkstra_tree(gm, src: Point):
    """Geodesic distances *and* parents from *src* (8-connected, no corner cut)."""
    import heapq
    H_, W_ = gm.data.shape
    sx, sy = int(round(src[0])), int(round(src[1]))
    dist = np.full((H_, W_), np.inf)
    parent = {}
    dist[sy, sx] = 0.0
    pq = [(0.0, sx, sy)]
    nbrs = [(-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)]
    while pq:
        d, x, y = heapq.heappop(pq)
        if d > dist[y, x]:
            continue
        for dx, dy in nbrs:
            nx, ny = x + dx, y + dy
            if not (0 <= nx < W_ and 0 <= ny < H_) or gm.data[ny, nx]:
                continue
            if dx and dy and (gm.data[y, nx] or gm.data[ny, x]):
                continue
            nd = d + math.hypot(dx, dy)
            if nd < dist[ny, nx]:
                dist[ny, nx] = nd
                parent[(nx, ny)] = (x, y)
                heapq.heappush(pq, (nd, nx, ny))
    return dist, parent


def _trace(parent, start, root):
    """Walk parent pointers from *start* to *root*; return [start, ..., root]."""
    path = [start]
    cur = start
    while cur != root:
        cur = parent[cur]
        path.append(cur)
    return [(float(x), float(y)) for x, y in path]


def via_proposal(gm, start: Point, goal: Point, target_ratio: float,
                 seed: int = 0, min_offset: float = 12.0):
    """A feasible path whose cost is approximately ``target_ratio`` x optimal.

    A via point ``v`` with ``d(s,v) + d(v,g) = target_ratio * c*`` is located
    from two Dijkstra fields, then each leg is string-pulled *separately* so
    the detour through ``v`` survives.  ``target_ratio = 1`` reproduces the
    optimal polyline.  This gives a proposal whose quality we can dial, which
    is what a learned model's prediction quality would look like in practice.
    """
    d_s, p_s = _dijkstra_tree(gm, start)
    d_g, p_g = _dijkstra_tree(gm, goal)
    H_, W_ = gm.data.shape
    sx, sy = int(round(start[0])), int(round(start[1]))
    c0 = d_g[sy, sx]
    if not np.isfinite(c0):
        return None

    s_pt, g_pt = (sx, sy), (int(round(goal[0])), int(round(goal[1])))
    if abs(target_ratio - 1.0) < 1e-6:
        pts = string_pull(_trace(p_g, s_pt, g_pt), gm)
        return pts

    score = d_s + d_g
    valid = np.isfinite(score) & (~gm.data)
    err = np.abs(score - target_ratio * c0)
    err[~valid] = np.inf
    # discourage via points that sit on the optimal path (no real detour)
    yy, xx = np.mgrid[0:H_, 0:W_]
    err[((xx - s_pt[0]) ** 2 + (yy - s_pt[1]) ** 2) < min_offset ** 2] = np.inf
    err[((xx - g_pt[0]) ** 2 + (yy - g_pt[1]) ** 2) < min_offset ** 2] = np.inf
    if not np.isfinite(err).any():
        return None
    vy, vx = np.unravel_index(np.argmin(err), err.shape)
    v = (int(vx), int(vy))

    leg1 = string_pull(_trace(p_s, v, s_pt), gm)[::-1]      # s -> v
    leg2 = string_pull(_trace(p_g, v, g_pt), gm)            # v -> g
    pts = leg1 + leg2[1:]
    for a, b in zip(pts, pts[1:]):
        if not is_collision_free_edge(a, b, gm):
            return None
    return pts


def polyline_cost(path: List[Point]) -> float:
    return sum(euclidean_distance(a, b) for a, b in zip(path, path[1:]))


# ----------------------------------------------------------------------
# planners
# ----------------------------------------------------------------------

class WarmStartRRTStar(InformedRRTStar):
    """RRT* seeded with a prior path: ellipse active from iteration 0."""

    def __init__(self, *a, seed_path: Optional[List[Point]] = None,
                 tube: Optional[float] = None, **kw):
        super().__init__(*a, **kw)
        self.seed_path = seed_path
        self.tube = tube                  # None -> uniform inside the ellipse
        self._tube0 = tube                # radius schedule starts here
        self.seeded = False
        self.seed_cost = math.inf

    # -- seeding -------------------------------------------------------
    def seed_tree(self) -> bool:
        if not self.seed_path or len(self.seed_path) < 2:
            return False
        # resample the polyline at <= max_step spacing so edges are legal
        pts: List[Point] = []
        for a, b in zip(self.seed_path, self.seed_path[1:]):
            d = euclidean_distance(a, b)
            n = max(1, int(math.ceil(d / self.max_step)))
            for k in range(n):
                pts.append((a[0] + (b[0] - a[0]) * k / n,
                            a[1] + (b[1] - a[1]) * k / n))
        pts.append(self.seed_path[-1])

        prev = self.nodes[0]
        for p in pts[1:]:
            if not is_collision_free_edge(prev.pt, p, self.grid_map):
                return False
            node = Node(p[0], p[1], parent=prev,
                        cost=prev.cost + euclidean_distance(prev.pt, p))
            self.nodes.append(node)
            prev = node
        self.seed_cost = prev.cost
        self.c_best = self.seed_cost
        self.seeded = True
        return True

    # -- sampling ------------------------------------------------------
    def _random_sample(self):
        if self.tube is None or not self.seed_path:
            return super()._random_sample()
        # draw uniformly inside a disc of radius ``tube`` centred on a random
        # point of the seed polyline, then fall back to the base sampler
        i = random.randrange(len(self.seed_path) - 1)
        a, b = self.seed_path[i], self.seed_path[i + 1]
        t = random.random()
        cx, cy = a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])
        for _ in range(20):
            ang = random.random() * 2 * math.pi
            rad = self.tube * math.sqrt(random.random())
            x, y = cx + rad * math.cos(ang), cy + rad * math.sin(ang)
            if is_collision_free_point(x, y, self.grid_map):
                return (x, y)
        return super()._random_sample()


class YieldAdaptiveGuided(GuidedRRTStar):
    """Heatmap sampling whose p follows the *yield* of guided draws.

    p is raised while guided draws extend the tree at least as often as uniform
    draws, and lowered when they do not.  Unlike the paper's abandoned
    "p follows path improvement" rule, this controller reacts to wasted work
    rather than to solution quality.
    """

    WINDOW = 40

    def __init__(self, *a, p_lo: float = 0.05, p_hi: float = 0.9,
                 eta: float = 0.05, **kw):
        super().__init__(*a, **kw)
        self.p_lo, self.p_hi, self.eta = p_lo, p_hi, eta
        self._g_win: List[int] = []
        self._u_win: List[int] = []
        self._last_guided = False
        self.p_trace: List[float] = []
        self.p = (p_lo + p_hi) / 2.0

    def _random_sample(self):
        self._last_guided = (self.p > 0 and random.random() < self.p and
                             bool(self.cache))
        s = super()._random_sample()
        self.p_trace.append(self.p)
        return s

    def notify(self, extended: bool):
        (self._g_win if self._last_guided else self._u_win).append(int(extended))
        if len(self._g_win) > self.WINDOW:
            self._g_win.pop(0)
        if len(self._u_win) > self.WINDOW:
            self._u_win.pop(0)
        if len(self._g_win) >= 10 and len(self._u_win) >= 10:
            yg = sum(self._g_win) / len(self._g_win)
            yu = sum(self._u_win) / len(self._u_win)
            self.p = min(self.p_hi, max(self.p_lo, self.p + self.eta * (yg - yu)))


# ----------------------------------------------------------------------
# runner with warm-start support
# ----------------------------------------------------------------------

def run(planner, max_iter: int, check_every: int = 50,
        cache_seed: Optional[int] = None) -> dict:
    H.install_counters()
    H.reset_counters()
    gm = planner.grid_map
    planner.nodes = [Node(planner.start[0], planner.start[1], parent=None, cost=0.0)]
    if hasattr(planner, "c_best"):
        planner.c_best = math.inf

    if isinstance(planner, WarmStartRRTStar) and planner.seed_path:
        planner.seed_tree()
    if isinstance(planner, GuidedRRTStar) and getattr(planner, "p", 0) > 0 and not planner.cache:
        planner.build_cache(rng_np=np.random.default_rng(cache_seed),
                            rng_py=random.Random(cache_seed))
        if getattr(planner, "seeded", False):
            planner.c_best = planner.seed_cost     # keep the warm start

    curve: List[Tuple[int, float]] = []
    first_iter: Optional[int] = None
    best = planner.c_best if getattr(planner, "seeded", False) else math.inf
    best_goal: Optional[Node] = None
    if getattr(planner, "seeded", False):
        first_iter = 0
        n = planner.nodes[-1]
        best_goal = n

    t0 = time.perf_counter()
    for i in range(max_iter):
        if isinstance(planner, WarmStartRRTStar) and planner.tube is not None:
            planner.tube = max(1.0, planner._tube0 * (1.0 - i / max_iter))

        sample = planner._random_sample()
        nearest = planner._nearest(planner.nodes, sample)
        new_pt = steer(nearest.pt, sample, planner.max_step)
        extended = False
        if new_pt != nearest.pt and rrt_base.is_collision_free_edge(
                nearest.pt, new_pt, gm):
            node = Node(new_pt[0], new_pt[1], parent=nearest,
                        cost=nearest.cost + euclidean_distance(nearest.pt, new_pt))
            near = planner._near_nodes(node)
            planner._choose_parent(node, near)
            planner.nodes.append(node)
            planner._rewire(node, near)
            extended = True

            dg = euclidean_distance(node.pt, planner.goal)
            if dg < planner.max_step and rrt_base.is_collision_free_edge(
                    node.pt, planner.goal, gm):
                c = node.cost + dg
                if c < best:
                    best = c
                    if first_iter is None:
                        first_iter = i + 1
                    best_goal = Node(planner.goal[0], planner.goal[1],
                                     parent=node, cost=c)
                    if hasattr(planner, "c_best"):
                        planner.c_best = best
                    if isinstance(planner, WarmStartRRTStar):
                        planner.seed_cost = best

        if isinstance(planner, YieldAdaptiveGuided):
            planner.notify(extended)

        if (i + 1) % check_every == 0:
            curve.append((i + 1, best))

    elapsed = (time.perf_counter() - t0) * 1000.0
    path: List[Point] = []
    if best_goal is not None:
        cur = best_goal
        while cur is not None:
            path.append((cur.x, cur.y))
            cur = cur.parent
        path.reverse()
    return {"success": best < math.inf,
            "cost": best if best < math.inf else None,
            "first_iter": first_iter,
            "time_ms": elapsed,
            "edge_checks": H._COUNTER["edge"],
            "nodes": len(planner.nodes),
            "guided_samples": getattr(planner, "guided_used", 0),
            "curve": curve,
            "path": path,
            "final_p": getattr(planner, "p", None)}
