"""BIT* (Batch Informed Trees) for a 7-DOF planning problem.

Rewritten after the earlier implementation stalled.  The three defects were:

1. **Empty queue / deadlock.**  New samples only proposed edges to each other
   (all with g = inf), so nothing was ever collision-checked and the batch loop
   never terminated.  Fixed by attaching every new sample to its nearest
   *connected* vertex.
2. **The batch was never allowed to end.**  Standard BIT* stops expanding a
   batch as soon as the best queued edge cannot improve the incumbent
   (``g(v) + c(v,v') + h(v') >= c_best``), discards the rest of the queue and
   samples a new batch.  The previous code instead used a "no progress for N
   batches" guard, which silently converged long before the batches could help.
3. **No informed sampling and no vertex pruning**, which in 7-DOF leaves the
   graph dense where it no longer matters.

This version implements the batch-exhaustion rule, informed sampling inside the
prolate hyperspheroid once a solution exists, and deactivation of vertices whose
``g + h`` cannot beat the incumbent.

Metrics: ``state_checks`` counts collision checks on edges (as elsewhere in the
project), and ``batches`` / ``samples`` are reported for tuning.
"""

from __future__ import annotations

import heapq
import math
from typing import List, Optional

import numpy as np

Array = np.ndarray


class BITStar:
    def __init__(self, prob, batch: int = 120, k_nn: int = 30,
                 max_checks: int = 60_000, max_batches: int = 400,
                 deadline_s: Optional[float] = None, rng_seed: int = 0,
                 seed_path=None, max_edge: float = 1.5):
        self.prob = prob
        self.batch = int(batch)
        self.k_nn = int(k_nn)
        self.max_checks = int(max_checks)
        self.max_batches = int(max_batches)
        self.deadline_s = deadline_s
        self.rng = np.random.default_rng(rng_seed)

        self.start = np.asarray(prob.start, float)
        self.goal = np.asarray(prob.goal, float)
        self.dim = self.start.size
        self.c_min = float(np.linalg.norm(self.goal - self.start))

        self.c_best = math.inf
        self.best_parent = -1
        self.checks = 0
        self.batches = 0
        self.samples = 0
        # A warm start puts informed sampling to work from the first batch; in
        # 7-DOF the uniform RGG is far too sparse for k-NN edges to connect.
        # Long k-NN edges are almost never collision-free in 7-DOF, so the
        # graph cannot grow through them; cap the edge length like the RRT*
        # rewire radius to get a usable practical BIT*.
        self.max_edge = float(max_edge)
        self.seed_path = list(seed_path) if seed_path else None
        self.seed_cost = math.inf

    # ------------------------------------------------------------- vertices
    def _h(self, q: Array) -> float:
        return float(np.linalg.norm(q - self.goal))

    def _add(self, q: Array) -> int:
        idx = len(self.vertices)
        self.vertices.append(np.asarray(q, float))
        self.g.append(math.inf)
        self.parent.append(-1)
        self.h.append(self._h(self.vertices[idx]))
        self.active.append(True)
        return idx

    def _neighbours(self, i: int) -> List[int]:
        if self.tree is None or len(self.vertices) <= 1:
            return []
        kk = min(self.k_nn + 1, len(self.vertices))
        _, idx = self.tree.query(self.vertices[i], k=kk)
        out = []
        for j in np.atleast_1d(idx):
            j = int(j)
            if j == i:
                continue
            if self.active[j] and self.g[j] < math.inf:
                out.append(j)
        return out

    def _push(self, a: int, b: int) -> None:
        if self.g[a] == math.inf or not self.active[b]:
            return
        c = float(np.linalg.norm(self.vertices[b] - self.vertices[a]))
        if c > self.max_edge:
            return
        key = self.g[a] + c + self.h[b]
        if key >= self.c_best:
            return
        self._seq += 1
        heapq.heappush(self.pq, (key, self._seq, a, b, c))

    # ------------------------------------------------------------ sampling
    def _sample(self) -> Array:
        if not np.isfinite(self.c_best) or self.c_best <= self.c_min:
            return self.prob.random_state()
        # uniform in the unit ball, then stretch into the prolate hyperspheroid
        v = self.rng.normal(size=self.dim)
        n = np.linalg.norm(v)
        if n < 1e-9:
            return self.prob.random_state()
        v = v / n * self.rng.random() ** (1.0 / self.dim)
        d = (self.goal - self.start) / max(self.c_min, 1e-9)
        alpha = self.c_best / 2.0
        beta = math.sqrt(max(self.c_best ** 2 - self.c_min ** 2, 0.0)) / 2.0
        centre = 0.5 * (self.start + self.goal)
        par = float(v @ d)
        q = centre + alpha * par * d + beta * (v - par * d)
        return np.clip(q, self.prob.lower, self.prob.upper)

    # ----------------------------------------------------------------- plan
    def plan(self):
        import time
        t0 = time.perf_counter()

        self.vertices: List[Array] = []
        self.g: List[float] = []
        self.parent: List[int] = []
        self.h: List[float] = []
        self.active: List[bool] = []
        self.pq: List = []
        self._seq = 0
        self.tree = None

        s = self._add(self.start)
        self.g[s] = 0.0
        self.goal_idx = self._add(self.goal)

        if self.seed_path:
            self.seed_cost = float(sum(math.dist(a, b) for a, b in
                                       zip(self.seed_path, self.seed_path[1:])))
            self.c_best = self.seed_cost

        base_checks = self.prob.state_checks
        from scipy.spatial import cKDTree

        while self.batches < self.max_batches:
            if self.prob.state_checks - base_checks >= self.max_checks:
                break
            if self.deadline_s is not None and time.perf_counter() - t0 > self.deadline_s:
                break

            # ---- new batch: connect every sample to the tree --------------
            self.batches += 1
            new = []
            for _ in range(self.batch):
                q = self._sample()
                if not self.prob.is_valid(q):
                    continue
                new.append(self._add(q))
            self.samples += len(new)

            # nearest connected vertex for each sample (keeps the queue alive)
            connected = [i for i in range(len(self.vertices)) if self.g[i] < math.inf]
            if connected:
                C = np.array([self.vertices[i] for i in connected])
                for i in new:
                    d = np.linalg.norm(C - self.vertices[i], axis=1)
                    self._push(connected[int(np.argmin(d))], i)

            self.tree = cKDTree(np.array(self.vertices))
            for i in new:
                for j in self._neighbours(i):
                    self._push(j, i)
                    self._push(i, j)

            # ---- expand the best edges -----------------------------------
            while self.pq:
                if self.prob.state_checks - base_checks >= self.max_checks:
                    break
                key, _, a, b, c = heapq.heappop(self.pq)
                if a == b or not self.active[b]:
                    continue
                if self.g[a] + c >= self.g[b]:
                    continue
                if key >= self.c_best:
                    # the batch is exhausted: nothing left can improve c_best
                    self.pq.clear()
                    break
                if not self.prob.is_valid_edge(self.vertices[a], self.vertices[b]):
                    continue

                self.g[b] = self.g[a] + c
                self.parent[b] = a

                if b == self.goal_idx:
                    self.c_best = self.g[b]
                    self.best_parent = a
                    # deactivate vertices that can no longer help
                    for v in range(len(self.vertices)):
                        if self.g[v] + self.h[v] >= self.c_best:
                            if v not in (s, self.goal_idx):
                                self.active[v] = False

                # positions never change, so the batch tree stays valid.
                # The goal is a single vertex, so it is almost never inside a
                # vertex's k-NN; propose the goal edge explicitly.
                self._push(b, self.goal_idx)
                for j in self._neighbours(b):
                    self._push(b, j)

            if self.pq:
                self.pq.clear()

        self.checks = self.prob.state_checks - base_checks
        path = self._path()
        if self.seed_path and (not path or self.c_best >= self.seed_cost):
            return self.seed_path, self.seed_cost
        return path, self.c_best

    # ------------------------------------------------------------- helpers
    def _path(self) -> List[Array]:
        if self.best_parent < 0:
            return []
        out, cur = [], self.goal_idx
        guard = 0
        while cur >= 0 and guard <= len(self.vertices):
            out.append(self.vertices[cur])
            cur = self.parent[cur]
            guard += 1
        return out[::-1]
