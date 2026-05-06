"""Native RRT* planner operating on an occupancy grid."""

from __future__ import annotations

import math
import random
import warnings
from typing import List, Optional, Tuple

from utils.collision import is_collision_free_edge
from utils.geometry import euclidean_distance, steer
from utils.grid_map import GridMap

Point = Tuple[float, float]
Path = List[Point]


# ======================================================================
# Node
# ======================================================================


class Node:
    """A single node (configuration) in the RRT* tree.

    Attributes
    ----------
    x, y : float
        World coordinates.
    parent : Node or None
        Parent node in the tree (``None`` for the root).
    cost : float
        Accumulated path cost from the root to this node.
    """

    __slots__ = ("x", "y", "parent", "cost")

    def __init__(
        self, x: float, y: float, parent: Optional[Node] = None, cost: float = 0.0
    ) -> None:
        self.x = x
        self.y = y
        self.parent = parent
        self.cost = cost

    @property
    def pt(self) -> Point:
        return (self.x, self.y)

    def __repr__(self) -> str:
        return f"Node({self.x:.2f}, {self.y:.2f}, cost={self.cost:.2f})"


# ======================================================================
# RRT* Planner
# ======================================================================


class RRTStarBase:
    """Basic RRT* planner on a 2-D occupancy grid.

    Parameters
    ----------
    grid_map : GridMap
        Occupancy grid used for collision queries and free-space sampling.
    start : tuple[float, float]
        Start coordinates.
    goal : tuple[float, float]
        Goal coordinates.
    max_iter : int
        Maximum number of extension iterations.
    max_step : float
        Maximum edge length when steering toward a sample.
    rewire_radius : float
        Radius for neighbourhood queries during parent selection and rewiring.
    goal_sample_rate : float
        Probability of sampling the goal directly (goal biasing).
    """

    def __init__(
        self,
        grid_map: GridMap,
        start: Tuple[float, float],
        goal: Tuple[float, float],
        max_iter: int = 1000,
        max_step: float = 2.0,
        rewire_radius: float = 5.0,
        goal_sample_rate: float = 0.05,
    ) -> None:
        self.grid_map = grid_map
        self.start: Point = (float(start[0]), float(start[1]))
        self.goal: Point = (float(goal[0]), float(goal[1]))
        self.max_iter = max_iter
        self.max_step = max_step
        self.rewire_radius = rewire_radius
        self.goal_sample_rate = goal_sample_rate

        # Tree
        self.nodes: List[Node] = [
            Node(self.start[0], self.start[1], parent=None, cost=0.0)
        ]

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def plan(self) -> Tuple[Path, List[Node], bool]:
        """Run the RRT* planning loop.

        Returns
        -------
        path : list of (x, y)
            Sequence of waypoints from start to goal (empty on failure).
        nodes : list of Node
            All nodes in the final tree (useful for visualisation).
        success : bool
            ``True`` if a path was found.
        """
        for _ in range(self.max_iter):
            # 1. Sample
            sample = self._random_sample()

            # 2. Nearest neighbour
            nearest = self._nearest(self.nodes, sample)

            # 3. Steer
            new_pt = steer(nearest.pt, sample, self.max_step)
            if new_pt == nearest.pt:
                continue  # already at the sample point

            # 4. Collision check on the edge
            if not is_collision_free_edge(nearest.pt, new_pt, self.grid_map):
                continue

            # 5. Create node and choose best parent
            new_node = Node(
                new_pt[0],
                new_pt[1],
                parent=nearest,
                cost=nearest.cost + euclidean_distance(nearest.pt, new_pt),
            )
            near_nodes = self._near_nodes(new_node)
            self._choose_parent(new_node, near_nodes)
            self.nodes.append(new_node)

            # 6. Rewire neighbours
            self._rewire(new_node, near_nodes)

            # 7. Goal check
            if (
                euclidean_distance(new_node.pt, self.goal) < self.max_step
                and is_collision_free_edge(new_node.pt, self.goal, self.grid_map)
            ):
                goal_node = Node(
                    self.goal[0],
                    self.goal[1],
                    parent=new_node,
                    cost=new_node.cost + euclidean_distance(new_node.pt, self.goal),
                )
                self.nodes.append(goal_node)
                return self._backtrack(goal_node), self.nodes, True

        # Exhausted iterations without reaching the goal
        return [], self.nodes, False

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _random_sample(self) -> Point:
        """Return a random free point, with occasional goal biasing."""
        if random.random() < self.goal_sample_rate:
            return self.goal
        pt = self.grid_map.get_random_free_point()
        return (float(pt[0]), float(pt[1]))

    def _nearest(self, node_list: List[Node], point: Point) -> Node:
        """Linear-scan nearest-neighbour search."""
        best = node_list[0]
        best_d = euclidean_distance(best.pt, point)
        for n in node_list[1:]:
            d = euclidean_distance(n.pt, point)
            if d < best_d:
                best = n
                best_d = d
        return best

    def _near_nodes(self, new_node: Node) -> List[Node]:
        """Return all existing nodes within ``rewire_radius`` of *new_node*."""
        r2 = self.rewire_radius * self.rewire_radius
        result: List[Node] = []
        for n in self.nodes:
            dx = n.x - new_node.x
            dy = n.y - new_node.y
            if dx * dx + dy * dy < r2:
                result.append(n)
        return result

    def _choose_parent(self, new_node: Node, near_nodes: List[Node]) -> None:
        """Assign the parent from *near_nodes* that yields the lowest collision-free cost."""
        best_parent = new_node.parent
        best_cost = new_node.cost
        for n in near_nodes:
            d = euclidean_distance(n.pt, new_node.pt)
            candidate_cost = n.cost + d
            if candidate_cost < best_cost and is_collision_free_edge(
                n.pt, new_node.pt, self.grid_map
            ):
                best_parent = n
                best_cost = candidate_cost
        new_node.parent = best_parent
        new_node.cost = best_cost

    def _rewire(self, new_node: Node, near_nodes: List[Node]) -> None:
        """Re-route *near_nodes* through *new_node* if it yields cheaper, collision-free paths."""
        for n in near_nodes:
            d = euclidean_distance(new_node.pt, n.pt)
            candidate_cost = new_node.cost + d
            if candidate_cost < n.cost and is_collision_free_edge(
                new_node.pt, n.pt, self.grid_map
            ):
                n.parent = new_node
                n.cost = candidate_cost

    def _backtrack(self, goal_node: Node) -> Path:
        """Reconstruct path from *goal_node* back to the root."""
        path: Path = []
        cur: Optional[Node] = goal_node
        while cur is not None:
            path.append((cur.x, cur.y))
            cur = cur.parent
        path.reverse()
        return path

    # ------------------------------------------------------------------
    # Data-collection utility (stub)
    # ------------------------------------------------------------------

    @staticmethod
    def collect_training_data(
        grid_map: GridMap,
        start: Tuple[float, float],
        goal: Tuple[float, float],
        runs: int = 100,
        max_iter: int = 2000,
    ) -> Path:
        """Run the planner repeatedly and collect path waypoints.

        .. note::
            This is a stub — the full data-generation pipeline will be
            implemented in a later step.
        """
        warnings.warn(
            "collect_training_data is a stub and returns an empty list. "
            "The full data-generation pipeline will be added in a later step."
        )
        return []
