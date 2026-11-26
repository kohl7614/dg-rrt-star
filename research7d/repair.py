"""Path repair utilities: turn an infeasible waypoint sequence into a feasible one.

Two tools:

``local_connect``   bidirectional RRT between two configurations, with a small
                    budget.  Used to bridge a single blocked segment.
``splice_repair``   walks a path and replaces every blocked segment with a
                    local RRT solution, so a proposal (learned, retrieved or
                    interpolated) becomes feasible.

Both are deliberately cheap: a prior is only useful if producing it costs far
less than planning from scratch.
"""

from __future__ import annotations

import math
from typing import List, Optional, Sequence

import numpy as np

Array = np.ndarray


class _N:
    __slots__ = ("q", "parent")

    def __init__(self, q, parent=None):
        self.q = np.asarray(q, float)
        self.parent = parent


def _back(n):
    out = []
    while n is not None:
        out.append(n.q)
        n = n.parent
    return out[::-1]


def local_connect(prob, a: Array, b: Array, max_iter: int = 400,
                  max_step: float = 0.8) -> Optional[List[Array]]:
    """Bidirectional RRT between *a* and *b*; returns a path or None."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    if not (prob.is_valid(a) and prob.is_valid(b)):
        return None
    if prob.is_valid_edge(a, b):
        return [a, b]

    ta, tb = [_N(a)], [_N(b)]
    delta = b - a
    span = float(np.linalg.norm(delta)) or 1.0

    def nearest(tree, q):
        Q = np.array([n.q for n in tree])
        return tree[int(np.argmin(np.linalg.norm(Q - q, axis=1)))]

    def steer(f, t):
        d = t - f
        n = float(np.linalg.norm(d))
        return t if n <= max_step else f + d * (max_step / n)

    for _ in range(max_iter):
        # sample along the corridor between a and b, with noise that shrinks
        t = np.random.rand()
        centre = a + delta * t
        noise = np.random.standard_normal(prob.dim) * 0.6
        q_rand = centre + noise
        if not prob.in_limits(q_rand):
            q_rand = np.clip(q_rand, prob.lower, prob.upper)

        for (tree_a, tree_b, flip) in ((ta, tb, False), (tb, ta, True)):
            na = nearest(tree_a, q_rand)
            q_new = steer(na.q, q_rand)
            if np.allclose(q_new, na.q):
                continue
            if not prob.is_valid_edge(na.q, q_new):
                continue
            node = _N(q_new, na)
            tree_a.append(node)
            nb = nearest(tree_b, q_new)
            if float(np.linalg.norm(nb.q - q_new)) < max_step and \
                    prob.is_valid_edge(q_new, nb.q):
                if flip:
                    return _back(node)[::-1] + _back(nb)[1:]
                return _back(nb) + _back(node)[::-1][1:]
    return None


def splice_repair(prob, pts: Sequence[Array], max_iter: int = 300,
                  max_step: float = 0.8) -> Optional[List[Array]]:
    """Make a waypoint sequence feasible by bridging every blocked segment."""
    pts = [np.asarray(p, float) for p in pts]
    if len(pts) < 2:
        return None
    out = [pts[0]]
    for b in pts[1:]:
        a = out[-1]
        if prob.is_valid_edge(a, b):
            out.append(b)
            continue
        bridge = local_connect(prob, a, b, max_iter=max_iter, max_step=max_step)
        if bridge is None:
            return None
        out.extend(bridge[1:])
    return out


def path_cost(path: Sequence[Array]) -> float:
    return float(sum(np.linalg.norm(np.asarray(b) - np.asarray(a))
                     for a, b in zip(path, path[1:])))
