"""7-DOF planning problem on the KUKA LBR iiwa, with PyBullet as the collision engine.

Why PyBullet and not OMPL
-------------------------
OMPL's Python bindings are not distributed as a Windows/CPython-3.10 wheel (no
PyPI distribution; conda-forge only), so OMPL cannot be imported here.  PyBullet
ships the KUKA iiwa URDF and a fast collision engine, and the planners in
``planners7d.py`` reimplement the OMPL algorithms (RRT-Connect, RRT*, Informed
RRT*) with the same semantics.  The advantage is that every collision check is
counted, so algorithmic comparisons are not confounded by the validity checker.

Simplifications, stated explicitly
----------------------------------
* self-collision is disabled (like many OMPL demo setups that restrict to
  environment collision); the arm is modelled as an open chain whose links are
  thin, and all scenarios are designed so self-collision is not the limiting
  factor;
* obstacles are inflated by ``MARGIN`` so contact queries act as a safety margin;
* the base is fixed.
"""

from __future__ import annotations

import json
import math
import os
from typing import List, Optional, Sequence, Tuple

import numpy as np
import pybullet as p
import pybullet_data

Array = np.ndarray

MARGIN = 0.03          # inflate obstacles -> effective safety distance
EDGE_RES = 0.10        # rad, L-inf resolution along an edge
CACHE_LIMIT = 200_000  # state-validity cache entries before it is dropped
NEIGHBOUR_CAP = 12     # max rewire neighbours examined per insertion
SELF_COLLISION = True  # load the URDF with URDF_USE_SELF_COLLISION


# ----------------------------------------------------------------------
# scenarios: obstacle sets in world coordinates
# ----------------------------------------------------------------------

def _scenario_sparse():
    return [([0.45, 0.10, 0.75], 0.14),
            ([0.20, -0.45, 0.60], 0.13),
            ([-0.35, 0.35, 0.85], 0.15),
            ([0.55, -0.25, 1.00], 0.12)]


def _scenario_cluttered():
    rng = np.random.default_rng(11)
    out = []
    for _ in range(12):
        r = float(rng.uniform(0.08, 0.14))
        pnt = [float(rng.uniform(-0.6, 0.6)),
               float(rng.uniform(-0.6, 0.6)),
               float(rng.uniform(0.35, 1.15))]
        if math.hypot(pnt[0], pnt[1]) < 0.22:      # keep the base clear
            continue
        out.append((pnt, r))
    return out


def _scenario_sparse(v: int = 0):
    rng = np.random.default_rng(100 + v)
    out = []
    for _ in range(4 + v):
        r = float(rng.uniform(0.12, 0.16))
        theta = float(rng.uniform(0, 2 * math.pi))
        rad = float(rng.uniform(0.30, 0.60))
        out.append(([rad * math.cos(theta), rad * math.sin(theta),
                     float(rng.uniform(0.55, 1.00))], r))
    return out


def _scenario_cluttered(v: int, n: int = 12):
    rng = np.random.default_rng(200 + v)
    out = []
    while len(out) < n:
        r = float(rng.uniform(0.08, 0.14))
        pnt = [float(rng.uniform(-0.6, 0.6)),
               float(rng.uniform(-0.6, 0.6)),
               float(rng.uniform(0.35, 1.15))]
        if math.hypot(pnt[0], pnt[1]) < 0.22:      # keep the base clear
            continue
        out.append((pnt, r))
    return out


def _scenario_wall(v: int, gap_lo: float = 0.60, gap_hi: float = 1.05):
    """A partition at y = 0.30 + 0.05 v with a gap at z in [gap_lo, gap_hi]."""
    y = 0.30 + 0.05 * v
    return {"boxes": [
        ([0.25, y, gap_lo / 2.0], [0.80, 0.05, gap_lo / 2.0]),
        ([0.25, y, (gap_hi + 1.65) / 2.0], [0.80, 0.05, (1.65 - gap_hi) / 2.0]),
    ]}


# NOTE: WIP. The bin cannot currently be entered by the wrist (0 reachable
# "inside" configurations in 4 000 samples at any opening size tested), so it is
# left out of SCENARIOS until the geometry is tuned.
def _scenario_slot(v: int = 0, opening: float = 0.18, cx: float = 0.72,
                   cz: float = 0.40):
    """A bin beside the robot: open top, narrow square opening, reachable by
    leaning over.  This is the bin-picking regime where greedy RRT-Connect
    tends to fail and a demonstrated prior should pay off.

    The bin sits *beside* the base (cx > 0); a bin centred on the base is
    infeasible because its floor would intersect the robot's lower links.
    """
    half = 0.17
    wall = 0.02
    h = height
    boxes = [
        ([cx + half, 0.0, cz], [wall, half, h / 2]),      # +x wall
        ([cx - half, 0.0, cz], [wall, half, h / 2]),      # -x wall
        ([cx, half, cz], [half, wall, h / 2]),            # +y wall
        ([cx, -half, cz], [half, wall, h / 2]),           # -y wall
        ([cx, 0.0, cz - h / 2], [half, half, wall]),      # floor
    ]
    zl = cz + h / 2                                       # lid height
    g = opening / 2.0
    boxes += [
        ([cx + (g + half) / 2, 0.0, zl], [(half - g) / 2, half, 0.012]),
        ([cx - (g + half) / 2, 0.0, zl], [(half - g) / 2, half, 0.012]),
        ([cx, (g + half) / 2, zl], [g, (half - g) / 2, 0.012]),
        ([cx, -(g + half) / 2, zl], [g, (half - g) / 2, 0.012]),
    ]
    return {"boxes": boxes, "meta": {"cx": cx, "cz": cz, "zl": zl,
                                     "opening": opening}}


SCENARIOS = {
    "sparse_a": lambda: _scenario_sparse(0),
    "sparse_b": lambda: _scenario_sparse(1),
    "cluttered_a": lambda: _scenario_cluttered(0),
    "cluttered_b": lambda: _scenario_cluttered(1),
    "cluttered_c": lambda: _scenario_cluttered(2),
    "cluttered_d": lambda: _scenario_cluttered(3),
    "cluttered_e": lambda: _scenario_cluttered(4),
    "cluttered_f": lambda: _scenario_cluttered(5),
    "cluttered_g": lambda: _scenario_cluttered(6),
    "cluttered_h": lambda: _scenario_cluttered(7),
    "cluttered_i": lambda: _scenario_cluttered(8),
    "cluttered_j": lambda: _scenario_cluttered(9),
    "cluttered_k": lambda: _scenario_cluttered(10),
    "cluttered_l": lambda: _scenario_cluttered(11),
    "cluttered_m": lambda: _scenario_cluttered(12),
    "cluttered_n": lambda: _scenario_cluttered(13),
    "cluttered_o": lambda: _scenario_cluttered(14),
    "cluttered_p": lambda: _scenario_cluttered(15),
    "cluttered_q": lambda: _scenario_cluttered(16),
    "cluttered_r": lambda: _scenario_cluttered(17),
    "cluttered_s": lambda: _scenario_cluttered(18),
    "cluttered_t": lambda: _scenario_cluttered(19),
    "cluttered_u": lambda: _scenario_cluttered(20),
    "cluttered_v": lambda: _scenario_cluttered(21),
    "cluttered_w": lambda: _scenario_cluttered(22),
    "cluttered_x1": lambda: _scenario_cluttered(23),
    "cluttered_x2": lambda: _scenario_cluttered(24),
    "cluttered_x3": lambda: _scenario_cluttered(25),
    "cluttered_x4": lambda: _scenario_cluttered(26),
    "cluttered_x5": lambda: _scenario_cluttered(27),
    "cluttered_x6": lambda: _scenario_cluttered(28),
    "cluttered_x7": lambda: _scenario_cluttered(29),
    "cluttered_x8": lambda: _scenario_cluttered(30),
    "wall_a": lambda: _scenario_wall(0),
    "wall_b": lambda: _scenario_wall(1),
}

FAMILY = {name: name.split("_")[0] for name in SCENARIOS}

#: which side of the obstacle the two end-effector positions must be on,
#: so that the straight line between them is blocked by construction.
SIDE_CONSTRAINTS = {
    "wall_a": lambda ea, eb: ea[1] < -0.10 and eb[1] > 0.42,
    "wall_b": lambda ea, eb: ea[1] < -0.10 and eb[1] > 0.42,
    # slot: end-effector starts above the lid, goal must be inside the box
}

#: hand-picked fallbacks; ``scenarios.json`` (produced by ``make_scenarios.py``)
#: overrides them with generated, validated pairs.
START_GOAL: dict = {}   # all pairs come from scenarios.json


def _load_generated(scenario: str):
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "scenarios.json")
    if not os.path.exists(path):
        return None
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        entry = data.get(scenario)
        if entry:
            return (np.asarray(entry["start"], float),
                    np.asarray(entry["goal"], float))
    except Exception:
        return None
    return None


# ----------------------------------------------------------------------
# the planning problem
# ----------------------------------------------------------------------

class Arm7Problem:
    """Configuration-space problem for the 7-DOF iiwa."""

    dim = 7

    def __init__(self, scenario: str = "sparse_a", verbose: bool = False,
                 gui: bool = False, self_collision: bool = SELF_COLLISION) -> None:
        self.scenario = scenario
        self.self_collision = self_collision
        self.cid = p.connect(p.GUI if gui else p.DIRECT)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, -9.81)
        self.plane = p.loadURDF("plane.urdf")
        self.robot = p.loadURDF(
            "kuka_iiwa/model.urdf", [0, 0, 0], useFixedBase=True,
            flags=p.URDF_USE_SELF_COLLISION if self_collision else 0)
        self.n_joints = p.getNumJoints(self.robot)
        self.ee_link = self.n_joints - 1

        lows, highs = [], []
        for j in range(self.n_joints):
            info = p.getJointInfo(self.robot, j)
            lows.append(float(info[8]))
            highs.append(float(info[9]))
        self.lower = np.array(lows)
        self.upper = np.array(highs)
        vmax = [info[11] for info in
                (p.getJointInfo(self.robot, j) for j in range(self.n_joints))]
        self.vmax = np.array([v if v and v > 0 else 1.0 for v in vmax])
        self.center = (self.lower + self.upper) / 2.0

        # counters and the state-validity cache must exist before any query
        self.state_checks = 0
        self.cache_hits = 0
        self.self_contacts = 0
        self.env_contacts = 0
        self._cache: dict = {}
        self._Q: Optional[Array] = None
        self._Q_len = -1

        spec = SCENARIOS[scenario]()
        self.obstacles: List[int] = []
        if isinstance(spec, dict):
            for pos, half in spec["boxes"]:
                col = p.createCollisionShape(p.GEOM_BOX,
                                             halfExtents=[h + MARGIN for h in half])
                self.obstacles.append(
                    p.createMultiBody(0, col, basePosition=pos))
        else:
            for pos, r in spec:
                col = p.createCollisionShape(p.GEOM_SPHERE, radius=r + MARGIN)
                self.obstacles.append(
                    p.createMultiBody(0, col, basePosition=pos))

        q0, q1 = START_GOAL.get(scenario, (None, None))
        gen = _load_generated(scenario)
        if gen is not None:
            q0, q1 = gen
        if q0 is None or q1 is None:
            q0, q1 = self._fallback_pair()
        self.start = np.asarray(q0, dtype=float)
        self.goal = np.asarray(q1, dtype=float)

        if verbose:
            print(f"[{scenario}] obstacles={len(self.obstacles)} "
                  f"start_valid={self.is_valid(self.start)} "
                  f"goal_valid={self.is_valid(self.goal)}")
            print(f"           EE(start)={np.round(self.end_effector(self.start), 3)} "
                  f"EE(goal)={np.round(self.end_effector(self.goal), 3)}")

    # -- lifecycle ------------------------------------------------------
    def _fallback_pair(self):
        """Deterministic bootstrap pair, used before ``scenarios.json`` exists."""
        rng = np.random.default_rng(7)
        found = []
        for _ in range(8000):
            q = self.lower + (self.upper - self.lower) * rng.random(self.dim)
            if not self.is_valid(q):
                continue
            if not found:
                found.append(q)
            elif float(np.linalg.norm(q - found[0])) > 3.0:
                return found[0], q
        if len(found) == 2:
            return found[0], found[1]
        raise RuntimeError(f"could not bootstrap a start/goal pair for {self.scenario}")

    def close(self) -> None:
        try:
            p.disconnect(self.cid)
        except Exception:
            pass

    # -- basic geometry --------------------------------------------------
    def random_state(self) -> Array:
        return self.lower + (self.upper - self.lower) * np.random.rand(self.dim)

    def in_limits(self, q: Array) -> bool:
        return bool(np.all(q >= self.lower) and np.all(q <= self.upper))

    def distance(self, a: Array, b: Array) -> float:
        return float(np.linalg.norm(a - b))

    def steer(self, a: Array, b: Array, step: float) -> Array:
        d = b - a
        n = float(np.linalg.norm(d))
        if n <= step or n < 1e-12:
            return np.array(b, dtype=float)
        return a + d * (step / n)

    # -- validity --------------------------------------------------------
    def _set_and_check(self, q: Array) -> bool:
        key = (np.round(q, 3) * 1000).astype(np.int32).tobytes()
        hit = self._cache.get(key)
        if hit is not None:
            self.cache_hits += 1
            return hit
        for j in range(self.n_joints):
            p.resetJointState(self.robot, j, float(q[j]))
        p.performCollisionDetection()
        self.state_checks += 1
        contacts = p.getContactPoints(bodyA=self.robot)
        if contacts:
            # one query returns both kinds; bodyB == robot flags link-vs-link
            self_c = sum(1 for c in contacts if c[2] == self.robot)
            env_c = len(contacts) - self_c
            self.self_contacts += self_c
            self.env_contacts += env_c
            ok = False
        else:
            ok = True
        if len(self._cache) > CACHE_LIMIT:
            self._cache.clear()
        self._cache[key] = ok
        return ok

    def is_valid(self, q: Array) -> bool:
        return self._set_and_check(q)

    def is_valid_edge(self, a: Array, b: Array) -> bool:
        d = float(np.max(np.abs(b - a)))
        n = max(2, int(math.ceil(d / EDGE_RES)) + 1)
        for t in np.linspace(0.0, 1.0, n):
            if not self._set_and_check(a + (b - a) * t):
                return False
        return True

    # -- tree queries ----------------------------------------------------
    def _matrix(self, tree) -> Array:
        if self._Q_len != len(tree):
            self._Q = np.array([n.q for n in tree])
            self._Q_len = len(tree)
        return self._Q

    def nearest(self, tree, q: Array):
        Q = self._matrix(tree)
        idx = int(np.argmin(np.linalg.norm(Q - q, axis=1)))
        return tree[idx]

    def near_indices(self, tree, q: Array, radius: float) -> List[int]:
        """Indices within *radius*, capped at the NEIGHBOUR_CAP closest.

        The cap is a generic efficiency measure applied to every planner
        equally (the tube sampler clusters nodes, so it would otherwise pay a
        quadratic number of rewire checks).
        """
        Q = self._matrix(tree)
        d = np.linalg.norm(Q - q, axis=1)
        idx = np.nonzero(d < radius)[0]
        if len(idx) > NEIGHBOUR_CAP:
            idx = idx[np.argsort(d[idx])[:NEIGHBOUR_CAP]]
        return [int(i) for i in idx]

    def invalidate_cache(self) -> None:
        self._Q_len = -1

    # -- reporting -------------------------------------------------------
    def end_effector(self, q: Array) -> Array:
        for j in range(self.n_joints):
            p.resetJointState(self.robot, j, float(q[j]))
        ls = p.getLinkState(self.robot, self.ee_link,
                            computeForwardKinematics=True)
        return np.asarray(ls[4], dtype=float)

    def path_cost(self, path: Sequence[Array]) -> float:
        return float(sum(self.distance(a, b) for a, b in zip(path, path[1:])))

    def ee_path_length(self, path: Sequence[Array]) -> float:
        pts = [self.end_effector(q) for q in path]
        return float(sum(np.linalg.norm(b - a) for a, b in zip(pts, pts[1:])))


