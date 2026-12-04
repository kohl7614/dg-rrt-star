"""Collision detection on occupancy grids."""

from __future__ import annotations

from typing import Tuple

from .grid_map import GridMap

Point = Tuple[float, float]


def is_collision_free_point(x: float, y: float, grid_map: GridMap) -> bool:
    """Return ``True`` if the cell containing *(x, y)* is free."""
    ix, iy = int(round(x)), int(round(y))
    if not grid_map.in_boundary(ix, iy):
        return False
    return not grid_map.is_occupied(ix, iy)


def is_collision_free_edge(p1: Point, p2: Point, grid_map: GridMap) -> bool:
    """Return ``True`` if every cell along the Bresenham line *p1*→*p2* is free."""
    x0, y0 = int(round(p1[0])), int(round(p1[1]))
    x1, y1 = int(round(p2[0])), int(round(p2[1]))

    # ----- Bresenham traversal -------------------------------------------------
    points = _bresenham_line(x0, y0, x1, y1)
    for xi, yi in points:
        if not grid_map.in_boundary(xi, yi) or grid_map.is_occupied(xi, yi):
            return False
    return True


class CollisionDetector:
    """Thin wrapper bundling point and edge collision queries."""

    def __init__(self, grid_map: GridMap) -> None:
        self._map = grid_map

    def point(self, x: float, y: float) -> bool:
        """Check a single point."""
        return is_collision_free_point(x, y, self._map)

    def edge(self, p1: Point, p2: Point) -> bool:
        """Check the line segment between two points."""
        return is_collision_free_edge(p1, p2, self._map)


# ------------------------------------------------------------------
# Internal
# ------------------------------------------------------------------


def _bresenham_line(x0: int, y0: int, x1: int, y1: int) -> list[tuple[int, int]]:
    """Bresenham's line algorithm returning every pixel on the segment."""
    points: list[tuple[int, int]] = []
    dx = abs(x1 - x0)
    dy = -abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx + dy

    while True:
        points.append((x0, y0))
        if x0 == x1 and y0 == y1:
            break
        e2 = 2 * err
        if e2 >= dy:
            if x0 == x1:
                break
            err += dy
            x0 += sx
        if e2 <= dx:
            if y0 == y1:
                break
            err += dx
            y0 += sy

    return points
