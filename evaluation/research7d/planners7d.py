"""Sampling-based planners in a 7-DOF configuration space.

OMPL's Python bindings are not distributed for Windows/CPython 3.10 (no PyPI
wheel), so the planners are implemented here against a small ``Problem``
protocol.  The algorithms mirror their OMPL counterparts:

=================  =========================================================
RRT-Connect        two trees, greedy extend, stop at the first connection
RRT*               single tree, choose-parent + rewire, run to the budget
Informed RRT*      RRT* whose sampling is restricted to the admissible
                   ellipsoid once the first solution is found
WarmStartRRT*      RRT* seeded with a *prior path*: the prior is inserted as
                   tree nodes and its cost becomes ``c_best`` at iteration 0
TubeRRT*           warm start + sampling confined to a shrinking tube around
                   the prior path
=================  =========================================================

Every planner reports collision-check counts, so comparisons are not confounded
by the cost of state validity checking.
"""

from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

Array = np.ndarray


# ----------------------------------------------------------------------
# tree node
# ----------------------------------------------------------------------

class Node:
    __slots__ = ("q", "parent", "cost")

    def __init__(self, q: Array, parent: Optional["Node"] = None,
                 cost: float = 0.0) -> None:
        self.q = np.asarray(q, dtype=float)
        self.parent = parent
        self.cost = float(cost)


@dataclass
class Stats:
    state_checks: int = 0
    edge_checks: int = 0
    nodes: int = 0
    elapsed_ms: float = 0.0
    first_iter: Optional[int] = None

    def as_dict(self) -> dict:
        return {"state_checks": self.state_checks,
                "edge_checks": self.edge_checks,
                "nodes": self.nodes,
                "elapsed_ms": self.elapsed_ms,
                "first_iter": self.first_iter}


def _backtrack(node: Node) -> List[Array]:
    path = []
    cur: Optional[Node] = node
    while cur is not None:
        path.append(cur.q)
        cur = cur.parent
    return path[::-1]


def shortcut_path(prob, path: Sequence[Array], tries: int = 150):
    """Random shortcutting, applied identically to every planner.

    Post-processing is reported separately from the raw planner output so the
    two comparisons (algorithm-only vs algorithm+polish) can both be read.
    """
    if not path or len(path) < 3:
        return list(path) if path else []
    pts = [np.asarray(q, dtype=float) for q in path]
    cur = prob.path_cost(pts)
    for _ in range(tries):
        if len(pts) < 3:
            break
        i = random.randrange(len(pts) - 2)
        j = random.randrange(i + 2, len(pts))
        if not prob.is_valid_edge(pts[i], pts[j]):
            continue
        cand = pts[:i + 1] + pts[j:]
        c = prob.path_cost(cand)
        if c < cur - 1e-9:
            pts, cur = cand, c
    return pts


# ----------------------------------------------------------------------
# RRT-Connect (first-solution baseline)
# ----------------------------------------------------------------------

class RRTConnect:
    def __init__(self, prob, max_iter: int = 5000, max_step: float = 0.6,
                 goal_bias: float = 0.05) -> None:
        self.prob = prob
        self.max_iter = max_iter
        self.max_step = max_step
        self.goal_bias = goal_bias
        self.stats = Stats()

    def _extend(self, tree: List[Node], target: Array) -> Tuple[str, Optional[Node]]:
        near = self.prob.nearest(tree, target)
        new_q = self.prob.steer(near.q, target, self.max_step)
        if np.allclose(new_q, near.q):
            return "trapped", near
        self.stats.edge_checks += 1
        if not self.prob.is_valid_edge(near.q, new_q):
            return "trapped", near
        node = Node(new_q, parent=near,
                    cost=near.cost + self.prob.distance(near.q, new_q))
        tree.append(node)
        return ("reached" if np.allclose(new_q, target) else "advanced"), node

    def _connect(self, tree: List[Node], target: Array) -> Tuple[str, Optional[Node]]:
        last = None
        while True:
            status, node = self._extend(tree, target)
            last = node
            if status != "advanced":
                return status, last

    def plan(self):
        start = np.asarray(self.prob.start, dtype=float)
        goal = np.asarray(self.prob.goal, dtype=float)
        if not (self.prob.is_valid(start) and self.prob.is_valid(goal)):
            return None, [], self.stats
        ta = [Node(start)]      # rooted at start
        tb = [Node(goal)]       # rooted at goal
        self.stats.state_checks += 2

        for _ in range(self.max_iter):
            q_rand = (goal if random.random() < self.goal_bias
                      else self.prob.random_state())
            status_a, node_a = self._extend(ta, q_rand)
            if status_a != "trapped":
                status_b, node_b = self._connect(tb, node_a.q)
                if status_b == "reached":
                    # ta: start -> node_a ; tb: goal -> node_b (node_b.q == node_a.q)
                    path = _backtrack(node_a) + _backtrack(node_b)[::-1][1:]
                    self.stats.nodes = len(ta) + len(tb)
                    return path, path, self.stats
        self.stats.nodes = len(ta) + len(tb)
        return None, [], self.stats


# ----------------------------------------------------------------------
# RRT* family
# ----------------------------------------------------------------------

class RRTStar:
    informed: bool = False

    def __init__(self, prob, max_iter: int = 5000, max_step: float = 0.6,
                 rewire_radius: float = 1.2, goal_bias: float = 0.05,
                 seed_path: Optional[Sequence[Array]] = None,
                 tube: Optional[float] = None) -> None:
        self.prob = prob
        self.max_iter = max_iter
        self.max_step = max_step
        self.rewire_radius = rewire_radius
        self.goal_bias = goal_bias
        self.stats = Stats()
        self.seed_path = None if seed_path is None else [np.asarray(q, float) for q in seed_path]
        self.tube = tube
        self._tube0 = tube
        self.c_best = math.inf
        self.seeded = False

    # -- informed sampling ---------------------------------------------
    def _ellipsoid_sample(self) -> Array:
        c_min = self.prob.distance(self.prob.start, self.prob.goal)
        a1 = self.c_best / 2.0
        a2 = math.sqrt(max(a1 * a1 - (c_min / 2.0) ** 2, 1e-9))
        d = self.prob.goal - self.prob.start
        n = np.linalg.norm(d)
        if n < 1e-9:
            return self.prob.random_state()
        e1 = d / n
        # orthonormal basis with e1 first (via QR on a random completion)
        rng = np.random.default_rng()
        m = np.column_stack([e1, rng.standard_normal((self.prob.dim, self.prob.dim - 1))])
        q_mat, _ = np.linalg.qr(m)
        if np.dot(q_mat[:, 0], e1) < 0:
            q_mat[:, 0] *= -1
        for _ in range(50):
            x = rng.standard_normal(self.prob.dim)
            x /= np.linalg.norm(x)
            r = np.random.rand() ** (1.0 / self.prob.dim)
            y = np.zeros(self.prob.dim)
            y[0] = a1 * r * x[0]
            y[1:] = a2 * r * x[1:]
            q = self.prob.center + q_mat @ y
            if self.prob.in_limits(q):
                return q
        return self.prob.random_state()

    def _tube_sample(self) -> Array:
        path = self.seed_path
        i = random.randrange(len(path) - 1)
        a, b = path[i], path[i + 1]
        t = random.random()
        c = a + t * (b - a)
        for _ in range(30):
            v = np.random.standard_normal(self.prob.dim)
            v /= np.linalg.norm(v)
            q = c + v * self.tube * (random.random() ** (1.0 / self.prob.dim))
            if self.prob.in_limits(q):
                return q
        return self.prob.random_state()

    def _sample(self) -> Array:
        if self.tube is not None and self.seed_path:
            return self._tube_sample()
        if self.informed and self.c_best < math.inf:
            return self._ellipsoid_sample()
        if random.random() < self.goal_bias:
            return self.prob.goal
        return self.prob.random_state()

    # -- warm start ------------------------------------------------------
    def _seed(self, tree: List[Node]) -> bool:
        """Insert the prior polyline as tree nodes and set ``c_best``.

        The prior's own segments are used directly (they were already validated
        by whatever produced them); re-subdividing them introduced a *different*
        collision-check discretisation and could reject a path that is in fact
        valid.
        """
        if not self.seed_path or len(self.seed_path) < 2:
            return False
        prev = tree[0]
        for q in self.seed_path[1:]:
            if not self.prob.is_valid_edge(prev.q, q):
                return False
            self.stats.edge_checks += 1
            node = Node(q, parent=prev, cost=prev.cost + self.prob.distance(prev.q, q))
            tree.append(node)
            prev = node
        self.c_best = prev.cost
        self.seeded = True
        return True

    # -- main loop -------------------------------------------------------
    def plan(self, deadline=None):
        """Run to max_iter, or until ``deadline`` (perf_counter) passes.

        The deadline is optional and defaults to None, so every existing
        caller is unchanged.  It exists so that equal-wall-clock comparisons
        can give an arm exactly the time it has left instead of a fixed
        iteration count, which would silently favour the faster seed.
        """
        start = np.asarray(self.prob.start, float)
        goal = np.asarray(self.prob.goal, float)
        self.stats.state_checks += 2
        if not (self.prob.is_valid(start) and self.prob.is_valid(goal)):
            return None, [], self.stats

        tree = [Node(start)]
        best_goal_node: Optional[Node] = None
        first_iter: Optional[int] = None

        if self._seed(tree):
            best_goal_node = tree[-1]
            first_iter = 0

        t0 = time.perf_counter()
        for i in range(self.max_iter):
            if deadline is not None and time.perf_counter() >= deadline:
                break
            if self.tube is not None and self._tube0:
                self.tube = max(0.05 * self._tube0,
                                self._tube0 * (1.0 - i / self.max_iter))

            q_rand = self._sample()
            near = self.prob.nearest(tree, q_rand)
            q_new = self.prob.steer(near.q, q_rand, self.max_step)
            if np.allclose(q_new, near.q):
                continue
            self.stats.edge_checks += 1
            if not self.prob.is_valid_edge(near.q, q_new):
                continue

            node = Node(q_new, parent=near,
                        cost=near.cost + self.prob.distance(near.q, q_new))
            near_idx = self.prob.near_indices(tree, q_new, self.rewire_radius)
            best_parent, best_cost = near, node.cost
            for j in near_idx:
                cand = tree[j]
                c = cand.cost + self.prob.distance(cand.q, q_new)
                if c < best_cost:
                    self.stats.edge_checks += 1
                    if self.prob.is_valid_edge(cand.q, q_new):
                        best_parent, best_cost = cand, c
            node.parent, node.cost = best_parent, best_cost
            tree.append(node)

            for j in near_idx:
                cand = tree[j]
                if cand is node or cand is best_parent:
                    continue
                c = node.cost + self.prob.distance(node.q, cand.q)
                if c < cand.cost:
                    self.stats.edge_checks += 1
                    if self.prob.is_valid_edge(node.q, cand.q):
                        cand.parent, cand.cost = node, c

            dg = self.prob.distance(node.q, goal)
            if dg < self.max_step:
                self.stats.edge_checks += 1
                if self.prob.is_valid_edge(node.q, goal):
                    c = node.cost + dg
                    if c < self.c_best:
                        self.c_best = c
                        if first_iter is None:
                            first_iter = i + 1
                        best_goal_node = Node(goal, parent=node, cost=c)

        elapsed = (time.perf_counter() - t0) * 1000.0
        self.stats.nodes = len(tree)
        self.stats.elapsed_ms = elapsed
        self.stats.first_iter = first_iter
        path = _backtrack(best_goal_node) if best_goal_node is not None else []
        return (path if path else None), path, self.stats


class InformedRRTStar(RRTStar):
    informed = True


class WarmStartRRTStar(RRTStar):
    pass


class TubeRRTStar(RRTStar):
    pass
