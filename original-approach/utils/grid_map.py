"""Occupancy grid map with obstacle inflation and sampling utilities."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage


class GridMap:
    """2D occupancy grid with safety-distance inflation and free-space sampling.

    Attributes
    ----------
    data : NDArray[np.bool_]
        Binary occupancy map (True = occupied / obstacle).
    resolution : float
        Meters per cell.
    origin : tuple[float, float]
        World coordinates of cell (0, 0).
    """

    def __init__(
        self,
        map_array: NDArray[np.bool_],
        resolution: float = 1.0,
        origin: tuple[float, float] = (0.0, 0.0),
    ) -> None:
        self.data = map_array.astype(bool)
        self.resolution = resolution
        self.origin = origin

    # ------------------------------------------------------------------
    # Factory
    # ------------------------------------------------------------------

    @staticmethod
    def load_from_npy(path: str, resolution: float = 1.0) -> GridMap:
        """Load a grid map from a ``.npy`` file.

        The file is expected to contain a 2D binary array.
        """
        arr: NDArray[np.bool_] = np.load(path)
        return GridMap(arr, resolution=resolution)

    # ------------------------------------------------------------------
    # Inflation
    # ------------------------------------------------------------------

    def inflate_obstacles(self, radius: int) -> None:
        """Grow occupied cells by *radius* cells in-place (Manhattan disk)."""
        if radius <= 0:
            return
        struct = np.ones((2 * radius + 1, 2 * radius + 1), dtype=bool)
        self.data = ndimage.binary_dilation(self.data, structure=struct)

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    def is_occupied(self, x: int, y: int) -> bool:
        """Return ``True`` if the cell at world coordinates *(x, y)* contains an obstacle."""
        return bool(self.data[y, x])

    def get_random_free_point(self) -> tuple[int, int]:
        """Return world coordinates of a uniformly-sampled free cell.

        Raises
        ------
        RuntimeError
            If no free cell exists.
        """
        free = np.argwhere(~self.data)
        if len(free) == 0:
            raise RuntimeError("No free cells in the map")
        y, x = free[np.random.randint(len(free))]
        return int(x), int(y)

    def in_boundary(self, x: int, y: int) -> bool:
        """Return ``True`` if *(x, y)* lies within the map extent."""
        h, w = self.data.shape
        return 0 <= x < w and 0 <= y < h
