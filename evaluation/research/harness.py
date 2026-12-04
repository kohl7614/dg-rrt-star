"""Experimental harness for the DG-RRT* follow-up study.

Why this harness exists
-----------------------
The repository's ``DiffusionGuidedRRTStar`` couples the *guidance mechanism*
to a trained UNet (torch required, checkpoint required).  To ask scientific
questions about the mechanism itself we need to inject arbitrary heatmaps --
including ones no model could ever produce.  So this harness:

* reuses the repository's own ``RRTStarBase`` (unmodified) and ``utils/`` for
  the tree, collision checking and geometry;
* re-implements only the guided *sampling* layer, faithful to
  ``DiffusionGuidedRRTStar._random_sample`` + ``_sample_from_heatmap``
  (cache of 200 points, probability-ordered draw, collision rejection,
   optional Informed-ellipse filter after the first solution);
* treats the heatmap as an experiment variable (oracle / distance field /
  random).

That makes possible the one experiment the paper is missing: an **upper bound**
on what any heatmap prior can buy.
"""

from __future__ import annotations

import heapq
import math
import os
import random
import sys
import time
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))          # repository root
_ORIG = os.path.join(_ROOT, "original-approach")         # utils/, planners/, ...
REPO = os.environ.get("DGRRT_REPO", _ORIG)
for _p in (REPO, _ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)


from utils.grid_map import GridMap                                  # noqa: E402
from utils.geometry import euclidean_distance, steer                # noqa: E402
from utils.collision import (                                       # noqa: E402
    is_collision_free_edge, is_collision_free_point,
)
import planners.rrt_star_base as rrt_base                           # noqa: E402
from planners.rrt_star_base import Node, RRTStarBase                # noqa: E402

Point = Tuple[float, float]
Path = List[Point]

# ----------------------------------------------------------------------
# instrumentation: count collision checks without touching repo code
# ----------------------------------------------------------------------

_COUNTER = {"edge": 0, "point": 0}


def _counting_edge(p1, p2, gm):
    _COUNTER["edge"] += 1
    return is_collision_free_edge(p1, p2, gm)


def _counting_point(x, y, gm):
    _COUNTER["point"] += 1
    return is_collision_free_point(x, y, gm)


def install_counters():
    """Patch the names the repo modules bound at import time."""
    rrt_base.is_collision_free_edge = _counting_edge


def reset_counters():
    _COUNTER["edge"] = 0
    _COUNTER["point"] = 0


class FastGridMap(GridMap):
    """GridMap with the free-cell list cached.

    The repo's ``get_random_free_point`` recomputes ``np.argwhere(~data)`` on
    every call, which is O(H*W) *per sample* -- at 2000 iterations on 100x100
    that dominates the runtime and obscures the algorithmic comparison.
    Caching it keeps the comparison fair across variants (all of them sample
    uniformly through this method).
    """

    def __init__(self, arr, resolution: float = 1.0, origin=(0.0, 0.0)):
        super().__init__(arr, resolution=resolution, origin=origin)
        self._free = np.argwhere(~self.data)          # (n, 2) = (y, x)

    def get_random_free_point(self):
        if len(self._free) == 0:
            raise RuntimeError("No free cells in the map")
        y, x = self._free[np.random.randint(len(self._free))]
        return int(x), int(y)


# ----------------------------------------------------------------------
# maps: 100x100 versions of the paper's three families
# ----------------------------------------------------------------------

def build_map(kind: str, size: int = 100) -> Tuple[np.ndarray, Point, Point]:
    """Return (occupancy, start, goal).  True = obstacle."""
    s = size
    m = np.zeros((s, s), dtype=bool)

    if kind == "narrow_passage":
        # three full-width walls with staggered gaps (calibrated: RRT* solves
        # every run, first solution around 750 iterations at 2000 budget)
        w = max(3, s // 16)
        for row_f, gap_f in ((0.33, 0.62), (0.60, 0.55), (0.85, 0.33)):
            row, gap = int(row_f * s), int(gap_f * s)
            m[row, :gap] = True
            m[row, gap + w:] = True
        start, goal = (8.0, 8.0), (90.0, 90.0)

    elif kind == "maze":
        # four partial walls leaving a 10-cell opening at alternating ends
        w = 10
        rows = np.linspace(0.15, 0.85, 6)[1:-1]
        for i, row_f in enumerate(rows):
            row = int(row_f * s)
            span = int(0.70 * s)
            if i % 2 == 0:
                m[row, :span] = True
                gap_at = max(3, span - w)
            else:
                m[row, s - span:] = True
                gap_at = min(s - w - 3, s - span)
            m[row, gap_at:gap_at + w] = False
        start, goal = (10.0, 10.0), (90.0, 90.0)

    elif kind == "extreme_narrow":
        # serpentine single-cell corridor
        m[:] = True
        cols = [int(f * s) for f in (0.15, 0.30, 0.45, 0.60, 0.75, 0.90)]
        for i, c in enumerate(cols):
            rows = range(2, s - 2) if i % 2 == 0 else range(s - 3, 1, -1)
            for r in rows:
                m[r, c] = False
        for c in range(cols[0], cols[-1] + 1):
            if c not in cols:
                m[2, c] = False
                m[s - 3, c] = False
        start, goal = (float(cols[0]), 2.0), (float(cols[-1]), float(s - 3))

    elif kind == "random":
        rng = np.random.default_rng(0)
        m = np.zeros((s, s), dtype=bool)
        for _ in range(int(s * 0.9)):
            cx, cy = rng.integers(2, s - 8), rng.integers(2, s - 8)
            w, h = rng.integers(5, max(6, s // 6)), rng.integers(2, max(3, s // 20))
            m[cy:cy + h, cx:cx + w] = True
        m[2:8, 2:8] = False
        m[s - 9:s - 2, s - 9:s - 2] = False
        start, goal = (4.0, 4.0), (float(s - 5), float(s - 5))
    else:
        raise ValueError(kind)

    return m, (float(start[0]), float(start[1])), (float(goal[0]), float(goal[1]))


# ----------------------------------------------------------------------
# heatmap priors
# ----------------------------------------------------------------------

def _dijkstra(gm: GridMap, goal: Point) -> np.ndarray:
    """8-connected geodesic distance (in cells) from every free cell to goal."""
    H, W = gm.data.shape
    dist = np.full((H, W), np.inf)
    gx, gy = int(round(goal[0])), int(round(goal[1]))
    if not (0 <= gx < W and 0 <= gy < H) or gm.data[gy, gx]:
        return dist
    dist[gy, gx] = 0.0
    heap = [(0.0, gx, gy)]
    nbrs = [(-1, -1, math.sqrt(2)), (0, -1, 1.0), (1, -1, math.sqrt(2)),
            (-1, 0, 1.0), (1, 0, 1.0),
            (-1, 1, math.sqrt(2)), (0, 1, 1.0), (1, 1, math.sqrt(2))]
    while heap:
        d, x, y = heapq.heappop(heap)
        if d > dist[y, x]:
            continue
        for dx, dy, w in nbrs:
            nx, ny = x + dx, y + dy
            if 0 <= nx < W and 0 <= ny < H and not gm.data[ny, nx]:
                nd = d + w
                if nd < dist[ny, nx]:
                    dist[ny, nx] = nd
                    heapq.heappush(heap, (nd, nx, ny))
    return dist


def _astar_path(gm: GridMap, start: Point, goal: Point) -> Optional[Path]:
    """8-connected A* with no corner cutting; returns grid waypoints."""
    H, W = gm.data.shape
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
            path = []
            cur = (x, y)
            while cur is not None:
                path.append((float(cur[0]), float(cur[1])))
                cur = parent[cur]
            return path[::-1]
        if gc > g.get((x, y), math.inf):
            continue
        for dx, dy in nbrs:
            nx, ny = x + dx, y + dy
            if not (0 <= nx < W and 0 <= ny < H) or gm.data[ny, nx]:
                continue
            if dx and dy:                         # forbid corner cutting
                if gm.data[y, nx] or gm.data[ny, x]:
                    continue
            ng = gc + math.hypot(dx, dy)
            if ng < g.get((nx, ny), math.inf):
                g[(nx, ny)] = ng
                parent[(nx, ny)] = (x, y)
                heapq.heappush(openq, (ng + h(nx, ny), ng, nx, ny))
    return None


def gaussian_corridor(path: Path, shape: Tuple[int, int], sigma: float = 3.0,
                      ) -> np.ndarray:
    """Sum of isotropic Gaussians centred on *path* waypoints, clipped to 1."""
    H, W = shape
    hm = np.zeros((H, W), dtype=np.float64)
    if not path:
        return np.full((H, W), 1.0 / (H * W))
    if len(path) == 1:
        path = path * 2
    for (x0, y0), (x1, y1) in zip(path, path[1:]):
        n = max(2, int(math.hypot(x1 - x0, y1 - y0) * 2))
        for t in np.linspace(0.0, 1.0, n):
            cx, cy = x0 + t * (x1 - x0), y0 + t * (y1 - y0)
            r = int(3 * sigma) + 1
            xlo, xhi = max(0, int(cx) - r), min(W, int(cx) + r + 1)
            ylo, yhi = max(0, int(cy) - r), min(H, int(cy) + r + 1)
            if xlo >= xhi or ylo >= yhi:
                continue
            ys, xs = np.mgrid[ylo:yhi, xlo:xhi]
            d2 = (xs - cx) ** 2 + (ys - cy) ** 2
            hm[ylo:yhi, xlo:xhi] += np.exp(-d2 / (2 * sigma * sigma))
    return np.clip(hm, 0.0, 1.0)


def make_prior(kind: str, gm: GridMap, start: Point, goal: Point,
               sigma: float = 3.0, lam: float = 20.0, tau_frac: float = 0.05,
               seed: int = 0) -> Tuple[np.ndarray, Dict]:
    """Return (heatmap normalised to sum 1, metadata)."""
    H, W = gm.data.shape
    info: Dict = {"kind": kind}
    if kind == "oracle":
        p = _astar_path(gm, start, goal)
        info["path_len"] = (sum(math.dist(a, b) for a, b in zip(p, p[1:]))
                            if p else None)
        hm = gaussian_corridor(p, (H, W), sigma=sigma)
    elif kind == "distance":
        d = _dijkstra(gm, goal)
        finite = np.isfinite(d)
        hm = np.zeros((H, W), dtype=np.float64)
        hm[finite] = np.exp(-d[finite] / lam)
    elif kind == "corridor":
        # Geodesic "informed set" prior: cells whose detour cost
        # d(start,x) + d(x,goal) is close to the shortest path length.
        # This is the fair *non-learned* competitor to a learned heatmap:
        # it knows where a near-shortest path could possibly go, without
        # any training, and it is cheap (two Dijkstra passes).
        dg = _dijkstra(gm, goal)
        ds = _dijkstra(gm, start)
        c_min = dg[int(round(start[1])), int(round(start[0]))]
        if not np.isfinite(c_min):
            hm = np.ones((H, W), dtype=np.float64)
        else:
            tau = tau_frac * c_min
            with np.errstate(invalid="ignore"):
                excess = ds + dg - c_min
                hm = np.where(np.isfinite(excess),
                              np.exp(-(excess ** 2) / (2.0 * tau * tau)), 0.0)
            # a touch of blur so isolated pixels do not dominate
            if sigma > 0:
                from scipy.ndimage import gaussian_filter
                hm = gaussian_filter(hm, sigma=max(0.5, sigma / 3.0))
        info["c_min"] = None if not np.isfinite(c_min) else float(c_min)
    elif kind == "random":
        rng = np.random.default_rng(seed)
        hm = rng.random((H, W))
        hm[gm.data] = 0.0
    elif kind == "flat":
        hm = np.ones((H, W), dtype=np.float64)
    else:
        raise ValueError(kind)

    hm = np.asarray(hm, dtype=np.float64)
    hm[gm.data] = 0.0
    total = hm.sum()
    if total <= 1e-12:
        hm = (~gm.data).astype(np.float64)
        total = hm.sum()
    return hm / total, info


# ----------------------------------------------------------------------
# planners
# ----------------------------------------------------------------------

class InformedRRTStar(RRTStarBase):
    """Same as experiments/final_comparison.py in the repo."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.c_best = math.inf
        self._c_min = euclidean_distance(self.start, self.goal)
        self._xc = ((self.start[0] + self.goal[0]) / 2.0,
                    (self.start[1] + self.goal[1]) / 2.0)
        self._th = math.atan2(self.goal[1] - self.start[1],
                              self.goal[0] - self.start[0])

    def _random_sample(self):
        if self.c_best < math.inf and random.random() < 0.5:
            pt = self._sample_ellipse()
            if pt is not None:
                return pt
        return super()._random_sample()

    def _sample_ellipse(self):
        a1 = self.c_best / 2.0
        a2 = math.sqrt(max(a1 * a1 - (self._c_min / 2.0) ** 2, 1e-12))
        for _ in range(100):
            r = math.sqrt(random.random())
            ang = random.random() * 2.0 * math.pi
            ux, uy = r * math.cos(ang) * a1, r * math.sin(ang) * a2
            c, s = math.cos(self._th), math.sin(self._th)
            x = ux * c - uy * s + self._xc[0]
            y = ux * s + uy * c + self._xc[1]
            if is_collision_free_point(x, y, self.grid_map):
                return (x, y)
        return None


class GuidedRRTStar(RRTStarBase):
    """RRT* whose sampling is mixed with a heatmap-derived distribution.

    Faithful to ``DiffusionGuidedRRTStar._random_sample``: with probability
    *p* draw from a cache of 200 heatmap-weighted, collision-checked points;
    otherwise fall back to the base sampler.  ``use_ellipse`` decides whether
    the Informed set filters guided draws after the first solution -- the
    repository's *paper* says yes, its *evaluation script* never enabled it,
    so both are measurable here.
    """

    CACHE_SIZE = 200

    def __init__(self, *a, heatmap=None, p: float = 0.3,
                 use_ellipse: bool = True, **kw):
        super().__init__(*a, **kw)
        self.heatmap = heatmap
        self.p = float(p)
        self.use_ellipse = bool(use_ellipse)
        self.c_best = math.inf
        self.guided_used = 0
        self._c_min = euclidean_distance(self.start, self.goal)
        self._xc = ((self.start[0] + self.goal[0]) / 2.0,
                    (self.start[1] + self.goal[1]) / 2.0)
        self._th = math.atan2(self.goal[1] - self.start[1],
                              self.goal[0] - self.start[0])
        self.cache: List[Point] = []

    # -- cache ---------------------------------------------------------
    def build_cache(self, rng_np=None, rng_py=None):
        """Draw CACHE_SIZE heatmap-weighted, collision-free points.

        ``rng_np`` / ``rng_py`` let the caller isolate the cache construction
        from the global random streams, so that a guided run and a uniform
        run still share the same sequence of *uniform* samples.  The repo
        builds the cache lazily inside the planning loop, which entangles the
        streams and makes paired baseline/guided comparisons impossible.
        """
        rng_np = rng_np or np.random
        rng_py = rng_py or random
        H, W = self.grid_map.data.shape
        flat = np.asarray(self.heatmap, dtype=np.float64).ravel()
        s = flat.sum()
        flat = np.ones_like(flat) / len(flat) if s <= 1e-12 else flat / s
        out: List[Point] = []
        attempts = 0
        max_attempts = self.CACHE_SIZE * 3
        while len(out) < self.CACHE_SIZE and attempts < max_attempts:
            idx = int(rng_np.choice(len(flat), p=flat))
            y, x = divmod(idx, W)
            jx = x + rng_py.uniform(-0.49, 0.49)
            jy = y + rng_py.uniform(-0.49, 0.49)
            if is_collision_free_point(jx, jy, self.grid_map):
                out.append((float(jx), float(jy)))
            attempts += 1
        while len(out) < self.CACHE_SIZE:
            pt = self.grid_map.get_random_free_point()
            out.append((float(pt[0]), float(pt[1])))
        self.cache = out

    # -- sampling ------------------------------------------------------
    def _random_sample(self):
        if self.p > 0.0 and random.random() < self.p and self.cache:
            self.guided_used += 1
            pt = self.cache[random.randrange(len(self.cache))]
            if self.use_ellipse and self.c_best < math.inf:
                for _ in range(5):
                    if self._in_ellipse(pt):
                        return pt
                    pt = self.cache[random.randrange(len(self.cache))]
                e = self._sample_ellipse()
                if e is not None:
                    return e
            return pt
        return super()._random_sample()

    def _in_ellipse(self, pt: Point) -> bool:
        return (euclidean_distance(pt, self.start)
                + euclidean_distance(pt, self.goal)) < self.c_best

    def _sample_ellipse(self):
        a1 = self.c_best / 2.0
        a2 = math.sqrt(max(a1 * a1 - (self._c_min / 2.0) ** 2, 1e-12))
        for _ in range(100):
            r = math.sqrt(random.random())
            ang = random.random() * 2.0 * math.pi
            ux, uy = r * math.cos(ang) * a1, r * math.sin(ang) * a2
            c, s = math.cos(self._th), math.sin(self._th)
            x = ux * c - uy * s + self._xc[0]
            y = ux * s + uy * c + self._xc[1]
            if is_collision_free_point(x, y, self.grid_map):
                return (x, y)
        return None


# ----------------------------------------------------------------------
# the evaluation loop (mirrors experiments/final_comparison.py, plus counters)
# ----------------------------------------------------------------------

def run_full(planner: RRTStarBase, max_iter: int,
             check_every: int = 50, cache_seed: Optional[int] = None) -> Dict:
    """Run the planner for the full budget and record the convergence curve."""
    install_counters()
    reset_counters()

    planner.nodes = [Node(planner.start[0], planner.start[1], parent=None, cost=0.0)]
    if hasattr(planner, "c_best"):
        planner.c_best = math.inf
    if isinstance(planner, GuidedRRTStar) and planner.p > 0.0 and not planner.cache:
        planner.build_cache(rng_np=np.random.default_rng(cache_seed),
                            rng_py=random.Random(cache_seed))
        if planner.use_ellipse:
            planner.c_best = math.inf
    gm = planner.grid_map
    curve: List[Tuple[int, float]] = []
    first_iter: Optional[int] = None
    best = math.inf
    best_goal: Optional[Node] = None
    t0 = time.perf_counter()

    for i in range(max_iter):
        sample = planner._random_sample()
        nearest = planner._nearest(planner.nodes, sample)
        new_pt = steer(nearest.pt, sample, planner.max_step)
        if new_pt == nearest.pt:
            if (i + 1) % check_every == 0:
                curve.append((i + 1, best))
            continue
        if not rrt_base.is_collision_free_edge(nearest.pt, new_pt, gm):
            if (i + 1) % check_every == 0:
                curve.append((i + 1, best))
            continue

        node = Node(new_pt[0], new_pt[1], parent=nearest,
                    cost=nearest.cost + euclidean_distance(nearest.pt, new_pt))
        near = planner._near_nodes(node)
        planner._choose_parent(node, near)
        planner.nodes.append(node)
        planner._rewire(node, near)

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

        if (i + 1) % check_every == 0:
            curve.append((i + 1, best))

    elapsed = (time.perf_counter() - t0) * 1000.0
    path: Path = []
    if best_goal is not None:
        cur: Optional[Node] = best_goal
        while cur is not None:
            path.append((cur.x, cur.y))
            cur = cur.parent
        path.reverse()

    return {
        "success": best < math.inf,
        "cost": best if best < math.inf else None,
        "first_iter": first_iter,
        "time_ms": elapsed,
        "edge_checks": _COUNTER["edge"],
        "nodes": len(planner.nodes),
        "guided_samples": getattr(planner, "guided_used", 0),
        "curve": curve,
        "path": path,
    }


def make_planner(variant: str, gm: GridMap, start: Point, goal: Point,
                 heatmap: Optional[np.ndarray], p: float, use_ellipse: bool,
                 max_step: float, rewire_radius: float,
                 goal_sample_rate: float, max_iter: int) -> RRTStarBase:
    kw = dict(max_iter=max_iter, max_step=max_step,
              rewire_radius=rewire_radius, goal_sample_rate=goal_sample_rate)
    if variant == "rrt":
        return RRTStarBase(gm, start, goal, **kw)
    if variant == "informed":
        return InformedRRTStar(gm, start, goal, **kw)
    if variant == "guided":
        return GuidedRRTStar(gm, start, goal, heatmap=heatmap, p=p,
                             use_ellipse=use_ellipse, **kw)
    raise ValueError(variant)
