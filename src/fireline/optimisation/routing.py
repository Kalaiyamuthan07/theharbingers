"""Phase 5: Terrain-aware A* path search avoiding burning cells on the 64x64 grid."""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass

import numpy as np

_NEIGHBOURS: tuple[tuple[int, int, float], ...] = (
    (-1, 0, 1.0),
    (1, 0, 1.0),
    (0, -1, 1.0),
    (0, 1, 1.0),
    (-1, -1, math.sqrt(2.0)),
    (-1, 1, math.sqrt(2.0)),
    (1, -1, math.sqrt(2.0)),
    (1, 1, math.sqrt(2.0)),
)


@dataclass(frozen=True)
class RouteResult:
    """Grid path result with physical distance (m) and terrain-adjusted travel cost."""

    path: list[tuple[int, int]]
    distance_m: float
    cost: float


def a_star_path(
    start: tuple[int, int],
    goal: tuple[int, int],
    blocked: np.ndarray,
    elevation_m: np.ndarray | None = None,
    cell_size_m: float = 100.0,
    slope_penalty: float = 2.0,
    offroad_factor: float = 1.25,
) -> RouteResult | None:
    """Find a minimum-cost 8-neighbor path avoiding ``blocked`` (burning) cells.

    Returns ``None`` if no safe path exists. Uphill moves incur a positive slope penalty.
    The goal cell itself is permitted even if burning (units stop adjacent to apply drops).
    """
    h, w = blocked.shape
    sr, sc = int(np.clip(start[0], 0, h - 1)), int(np.clip(start[1], 0, w - 1))
    gr, gc = int(np.clip(goal[0], 0, h - 1)), int(np.clip(goal[1], 0, w - 1))
    if (sr, sc) == (gr, gc):
        return RouteResult(path=[(sr, sc)], distance_m=0.0, cost=0.0)

    def _heur(r: int, c: int) -> float:
        return math.hypot(gr - r, gc - c) * cell_size_m

    open_heap: list[tuple[float, float, int, int]] = [(_heur(sr, sc), 0.0, sr, sc)]
    came_from: dict[tuple[int, int], tuple[int, int]] = {}
    g_cost: dict[tuple[int, int], float] = {(sr, sc): 0.0}
    g_dist: dict[tuple[int, int], float] = {(sr, sc): 0.0}

    while open_heap:
        _, cur_g, r, c = heapq.heappop(open_heap)
        if (r, c) == (gr, gc):
            path: list[tuple[int, int]] = [(r, c)]
            while (r, c) in came_from:
                r, c = came_from[(r, c)]
                path.append((r, c))
            path.reverse()
            return RouteResult(
                path=path, distance_m=round(g_dist[(gr, gc)], 2), cost=round(cur_g, 2)
            )

        if cur_g > g_cost.get((r, c), float("inf")):
            continue

        for dr, dc, dmult in _NEIGHBOURS:
            nr, nc = r + dr, c + dc
            if not (0 <= nr < h and 0 <= nc < w):
                continue
            if blocked[nr, nc] and (nr, nc) != (gr, gc):
                continue
            dist_m = cell_size_m * dmult
            step_cost = dist_m * offroad_factor
            if elevation_m is not None:
                dz = float(elevation_m[nr, nc] - elevation_m[r, c])
                slope = max(0.0, dz / max(dist_m, 1e-6))
                step_cost *= 1.0 + slope_penalty * slope

            nxt_g = cur_g + step_cost
            if nxt_g < g_cost.get((nr, nc), float("inf")):
                g_cost[(nr, nc)] = nxt_g
                g_dist[(nr, nc)] = g_dist[(r, c)] + dist_m
                came_from[(nr, nc)] = (r, c)
                heapq.heappush(open_heap, (nxt_g + _heur(nr, nc), nxt_g, nr, nc))

    return None
