"""BIT* (Batch Informed Trees) with k-nearest edge sets, for a 7-DOF problem.

Why this baseline
-----------------
Everything in this project has been compared against RRT* and Informed RRT*.
The natural objection is "BIT* would beat your tube refinement".  BIT* is the
strongest practical asymptotically-optimal sampling planner, so it is the
baseline that can actually overturn the conclusion.

Performance notes (7-DOF is brutal for BIT*)
--------------------------------------------
* the theoretical RGG radius makes the edge queue explode in d=7, so edges come
  from a k-nearest set instead -- the standard practical variant;
* neighbour queries use an incrementally grown vertex matrix plus a KD-tree,
  rebuilt once per batch (rebuilding per query is quadratic and was the first
  implementation's bottleneck);
* the budget is counted in *state validity checks* (``prob.state_checks``), so
  BIT* can be matched against the RRT* family at equal collision-checking cost.
"""

from __future__ import annotations

import heapq
import math
from typing import List, Optional

import numpy as np

Array = np.ndarray


class _V:
    __slots__ = ("q", "g", "parent", "children", "h", "idx")

    def __init__(self, q, idx):
        self.q = np.asarray(q, float)
        self.g = math.inf
        self.parent = -1
        self.children: List[int] = []
        self.h = math.nan
        self.idx = idx


class BITStar:
    def __init__(self, prob, batch: int = 100, k_nn: int = 25,
                 max_checks: int = 20_000, trace_every: int = 0):
        self.prob = prob
        self.batch = batch
        self.k_nn = k_nn
        self.max_checks = max_checks
        self.start = np.asarray(prob.start, float)
        self.goal = np.asarray(prob.goal, float)
        self.c_best = math.inf
        self.checks = 0
        self.batches = 0
        self.trace_every = trace_every
        self.trace: List[tuple] = []
        self._cap = 4096
        self._Q = np.empty((self._cap, prob.dim))
        self._n_vertices = 0
        self._tree = None
        self._tree_len = -1
        self._connected: List[int] = []

    # -- vertex store ---------------------------------------------------
    def _add(self, q: Array) -> int:
        i = self._n_vertices
        if i >= self._cap:
            self._cap *= 2
            bigger = np.empty((self._cap, self.prob.dim))
            bigger[:i] = self._Q[:i]
            self._Q = bigger
        self._Q[i] = q
        self._n_vertices = i + 1
        v = _V(q, i)
        v.h = self._h(v.q)
        self.vertices.append(v)
        return i

    def _h(self, q: Array) -> float:
        return float(np.linalg.norm(q - self.goal))

    def _attach(self, i: int) -> None:
        """Push the edge from the nearest *connected* vertex to sample i.

        Without this, a batch of fresh samples only ever proposes edges between
        each other (all with g = inf), the queue drains without a single
        collision check, and the batch loop never terminates.  Standard BIT*
        gets this for free because samples join the graph only once connected;
        with eager vertices it has to be done explicitly.
        """
        if not self._connected:
            return
        C = self._Q[self._connected]
        d = np.linalg.norm(C - self.vertices[i].q, axis=1)
        j = self._connected[int(np.argmin(d))]
        self._push(j, i)

    def _rebuild_tree(self) -> None:
        """Rebuild the KD-tree once per batch (never per query)."""
        from scipy.spatial import cKDTree
        if self._n_vertices == 0:
            self._tree = None
            return
        self._tree = cKDTree(self._Q[:self._n_vertices])
        self._tree_len = self._n_vertices

    def _neighbours(self, i: int, k: int) -> List[int]:
        if self._n_vertices <= 1 or self._tree is None:
            return []
        kk = min(k + 1, self._n_vertices)
        _, idx = self._tree.query(self._Q[i], k=kk)
        idx = np.atleast_1d(idx)
        return [int(j) for j in idx if j != i]

    def _push(self, a: int, b: int) -> None:
        va, vb = self.vertices[a], self.vertices[b]
        if not np.isfinite(va.g):
            return
        c = float(np.linalg.norm(vb.q - va.q))
        key = va.g + c + vb.h
        if key >= self.c_best:
            return
        self._n += 1
        heapq.heappush(self.pq, (key, self._n, a, b, c))

    # -- main -----------------------------------------------------------
    def plan(self):
        self.vertices: List[_V] = []
        self.pq: List = []
        self._n = 0
        self._n_vertices = 0
        base_checks = self.prob.state_checks

        s = self._add(self.start)
        self.vertices[s].g = 0.0
        self._connected = [s]
        g = self._add(self.goal)
        self.goal_idx = g

        stalled = 0
        while self.prob.state_checks - base_checks < self.max_checks:
            before = self.prob.state_checks
            self.batches += 1
            new = [self._add(self.prob.random_state()) for _ in range(self.batch)]
            self._rebuild_tree()

            for i in new:
                self._attach(i)
                for j in self._neighbours(i, self.k_nn):
                    self._push(j, i)
                    self._push(i, j)

            while self.pq:
                if self.prob.state_checks - base_checks >= self.max_checks:
                    break
                key, _, a, b, c = heapq.heappop(self.pq)
                if key >= self.c_best:
                    continue
                va, vb = self.vertices[a], self.vertices[b]
                if not np.isfinite(va.g):
                    continue
                if vb.g <= va.g + c:
                    continue
                if not self.prob.is_valid_edge(va.q, vb.q):
                    continue

                if vb.parent >= 0:
                    try:
                        self.vertices[vb.parent].children.remove(b)
                    except ValueError:
                        pass
                vb.parent = a
                vb.g = va.g + c
                va.children.append(b)
                if vb.g < math.inf and b not in self._connected:
                    self._connected.append(b)

                if b == self.goal_idx:
                    self.c_best = min(self.c_best, vb.g)
                    self.pq = [e for e in self.pq if e[0] < self.c_best]
                    heapq.heapify(self.pq)

                for j in self._neighbours(b, self.k_nn):
                    self._push(b, j)
                    self._push(j, b)

            if self.trace_every and self.batches % self.trace_every == 0:
                self.trace.append((self.batches, self.c_best))
            if self.prob.state_checks == before:
                stalled += 1
                if stalled > 20:
                    break
            else:
                stalled = 0

        self.checks = self.prob.state_checks - base_checks
        return self._path(), self.c_best

    def _path(self) -> List[Array]:
        g = self.vertices[self.goal_idx]
        if g.parent < 0:
            return []
        out, cur = [], self.goal_idx
        while cur >= 0:
            out.append(self.vertices[cur].q)
            cur = self.vertices[cur].parent
        return out[::-1]
