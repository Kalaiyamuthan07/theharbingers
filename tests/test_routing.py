"""Phase 5 tests: Terrain-aware A* routing avoids burning cells and penalizes uphill."""

from __future__ import annotations

import numpy as np

from prometheus.optimisation.routing import a_star_path


def test_path_routes_around_burning_wall() -> None:
    blocked = np.zeros((16, 16), dtype=bool)
    blocked[2:14, 8] = True  # vertical wall of fire
    res = a_star_path((8, 4), (8, 12), blocked)
    assert res is not None
    assert res.path[0] == (8, 4)
    assert res.path[-1] == (8, 12)
    # No intermediate cell may be blocked
    for cell in res.path[:-1]:
        assert not blocked[cell]
    assert res.distance_m > 800.0  # longer than straight line (8 cells = 800 m)


def test_uphill_costs_more_than_flat() -> None:
    blocked = np.zeros((16, 16), dtype=bool)
    flat = np.zeros((16, 16), dtype=np.float32)
    hill = np.repeat(np.linspace(0.0, 400.0, 16, dtype=np.float32)[None, :], 16, axis=0)
    r_flat = a_star_path((8, 2), (8, 12), blocked, elevation_m=flat)
    r_hill = a_star_path((8, 2), (8, 12), blocked, elevation_m=hill)
    assert r_flat is not None and r_hill is not None
    assert r_hill.cost > r_flat.cost


def test_unreachable_returns_none() -> None:
    blocked = np.zeros((16, 16), dtype=bool)
    blocked[6:11, 6:11] = True
    # Completely ring the goal so all neighbors are blocked
    res = a_star_path((1, 1), (8, 8), blocked)
    assert res is None
