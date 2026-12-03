"""MovingAI benchmark support: parse ``.map``/``.scen`` files and cut test cases.

MovingAI ``.map`` format
------------------------
    type octile
    height 512
    width 512
    map
    @@@@@....
    ...

``.`` is passable; ``@`` and ``T`` are blocked (``T`` is a tree in the octile
grid: traversable at higher cost in some benchmarks, blocked here -- being
conservative matters more than being faithful when the point is collision
safety).  ``.scen`` is CSV: ``bucket, map, width, height, sx, sy, gx, gy, dist``
with ``(x, y)`` in (column, row).

To keep the comparison comparable with the rest of this project, each test case
is a crop of the public map around a scenario's start and goal, so the planner
sees a ~100x100 window instead of a 512x512 grid where a 2000-iteration budget
would be meaningless.
"""

from __future__ import annotations

import os
from typing import List, Optional, Tuple

import numpy as np

Point = Tuple[float, float]


def parse_map(path: str) -> np.ndarray:
    """Return a boolean occupancy array (True = obstacle)."""
    with open(path, encoding="utf-8", errors="replace") as f:
        lines = [ln.rstrip("\n") for ln in f]
    try:
        i = lines.index("map")
    except ValueError:
        raise ValueError(f"{path}: no 'map' section")
    rows = [ln for ln in lines[i + 1:] if ln.strip()]
    h = len(rows)
    w = max(len(r) for r in rows)
    grid = np.zeros((h, w), dtype=bool)
    for r, row in enumerate(rows):
        for c, ch in enumerate(row):
            if ch not in ".G":
                grid[r, c] = True
    return grid


def parse_scen(path: str) -> List[Tuple[int, int, int, int]]:
    """Return [(sx, sy, gx, gy)] as (column, row) pairs."""
    out = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for ln in f:
            ln = ln.strip()
            if not ln or ln.startswith("version"):
                continue
            parts = ln.split("\t") if "\t" in ln else ln.split(",")
            parts = [p for p in parts if p != ""]
            if len(parts) < 8:
                continue
            try:
                sx, sy, gx, gy = (int(parts[4]), int(parts[5]),
                                  int(parts[6]), int(parts[7]))
            except ValueError:
                continue
            out.append((sx, sy, gx, gy))
    return out


def crop_case(grid: np.ndarray, sx: int, sy: int, gx: int, gy: int,
              size: int = 100, margin: int = 8) -> Optional[dict]:
    """Crop a *size* x *size* window containing both endpoints.

    Returns None when the window leaves the map, when either endpoint is blocked
    in the window, or when the straight line between them is already free (a
    trivial case would inflate every planner's success rate).
    """
    H, W = grid.shape
    if size > H or size > W:
        return None
    cx = min(max((sx + gx) // 2, size // 2), W - size // 2 - 1)
    cy = min(max((sy + gy) // 2, size // 2), H - size // 2 - 1)
    x0, y0 = cx - size // 2, cy - size // 2
    if x0 < 0 or y0 < 0 or x0 + size > W or y0 + size > H:
        return None
    sub = grid[y0:y0 + size, x0:x0 + size]
    lx_s, ly_s = sx - x0, sy - y0
    lx_g, ly_g = gx - x0, gy - y0
    if not (0 <= lx_s < size and 0 <= ly_s < size):
        return None
    if not (0 <= lx_g < size and 0 <= ly_g < size):
        return None
    if sub[ly_s, lx_s] or sub[ly_g, lx_g]:
        return None
    # keep a free border so the planner is not boxed in by the crop
    if (lx_s < margin or lx_s >= size - margin or ly_s < margin
            or ly_s >= size - margin or lx_g < margin or lx_g >= size - margin
            or ly_g < margin or ly_g >= size - margin):
        return None
    if _line_free(sub, (lx_s, ly_s), (lx_g, ly_g)):
        return None
    return {"grid": sub,
            "start": (float(lx_s), float(ly_s)),
            "goal": (float(lx_g), float(ly_g)),
            "free_frac": float((~sub).mean())}


def _line_free(grid: np.ndarray, a: Point, b: Point) -> bool:
    """Bresenham line check (same criterion the planners use)."""
    x0, y0 = int(round(a[0])), int(round(a[1]))
    x1, y1 = int(round(b[0])), int(round(b[1]))
    dx, dy = abs(x1 - x0), -abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx + dy
    H, W = grid.shape
    while True:
        if not (0 <= x0 < W and 0 <= y0 < H) or grid[y0, x0]:
            return False
        if x0 == x1 and y0 == y1:
            return True
        e2 = 2 * err
        if e2 >= dy:
            err += dy
            x0 += sx
        if e2 <= dx:
            err += dx
            y0 += sy


def load_cases(map_path: str, scen_path: str, n: int = 10, size: int = 100,
               seed: int = 0) -> List[dict]:
    grid = parse_map(map_path)
    scens = parse_scen(scen_path)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(scens))
    cases = []
    for idx in order:
        sx, sy, gx, gy = scens[idx]
        case = crop_case(grid, sx, sy, gx, gy, size=size)
        if case is None:
            continue
        case["name"] = f"{os.path.basename(map_path).replace('.map','')}#{idx}"
        case["source"] = map_path
        cases.append(case)
        if len(cases) >= n:
            break
    return cases


if __name__ == "__main__":
    import sys
    p = sys.argv[1] if len(sys.argv) > 1 else ""
    if p and os.path.exists(p):
        g = parse_map(p)
        print(f"{p}: {g.shape}, obstacles {(g).mean():.1%}")
