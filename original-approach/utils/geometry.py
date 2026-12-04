"""Basic 2D geometry helpers for RRT-style planners."""

from __future__ import annotations

import math
from typing import Tuple

Point = Tuple[float, float]


def euclidean_distance(p1: Point, p2: Point) -> float:
    """Straight-line distance between two 2-D points."""
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


def steer(from_pt: Point, to_pt: Point, max_step: float) -> Point:
    """Move from *from_pt* toward *to_pt* by at most *max_step*.

    If the distance between the two points is ≤ *max_step*, *to_pt* is
    returned unchanged.
    """
    dx = to_pt[0] - from_pt[0]
    dy = to_pt[1] - from_pt[1]
    dist = math.hypot(dx, dy)
    if dist <= max_step or dist == 0.0:
        return to_pt
    ratio = max_step / dist
    return from_pt[0] + dx * ratio, from_pt[1] + dy * ratio


def polar_coordinates(point: Point, start: Point, goal: Point) -> tuple[float, float]:
    """Represent *point* relative to *start* and *goal*.

    Returns
    -------
    rho : float
        Distance from *start* to *point*.
    theta : float
        Angle (radians) between the vector *point*→*goal* and the X-axis.
    """
    rho = math.hypot(point[0] - start[0], point[1] - start[1])
    theta = math.atan2(goal[1] - point[1], goal[0] - point[0])
    return rho, theta
