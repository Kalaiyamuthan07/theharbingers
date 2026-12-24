"""Task 8 tests: A* routing integration in dispatch and unreachable target penalties."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from prometheus.optimisation.routing import a_star_path
from prometheus.services.dispatch import plan_organiser_dispatch

_HAS_RAW = (Path("data/01_raw/core_reference") / "resources.csv").exists()
_HAS_BLIND01 = (Path("reports/blind/BLIND01") / "BLIND01_step42_forecast.npz").exists()


def test_astar_avoids_burning_barrier_and_flags_unreachable() -> None:
    blocked = np.zeros((16, 16), dtype=bool)
    # Build a vertical wall across rows 0..11; unit must route through gap at row 12..15.
    blocked[:12, 8] = True
    route = a_star_path(start=(2, 2), goal=(2, 12), blocked=blocked, cell_size_m=100.0)
    assert route is not None
    assert route.distance_m > 1000.0  # Longer than straight-line 10 cells
    for r, c in route.path:
        if (r, c) != (2, 12):
            assert not blocked[r, c]

    # Completely seal off the goal cell on all 8 neighbors.
    sealed = np.zeros((16, 16), dtype=bool)
    sealed[1:4, 11:14] = True
    sealed[2, 12] = False
    assert a_star_path(start=(2, 2), goal=(2, 12), blocked=sealed) is None


@pytest.mark.skipif(
    not (_HAS_RAW and _HAS_BLIND01),
    reason="Organiser CSVs or frozen BLIND01 forecast not present",
)
def test_dispatch_attaches_astar_route_metrics() -> None:
    plan = plan_organiser_dispatch("BLIND01", 42, strategy="O1")
    assert len(plan["orders"]) == 6
    for order in plan["orders"]:
        assert "reachable" in order
        assert "route_distance_m" in order
        assert "route_cost" in order
        if order["reachable"]:
            assert order["route_distance_m"] is not None
            assert "A*-routed" in order["reason"]
