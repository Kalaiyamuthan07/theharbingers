"""O3 bulldozer firebreak line planner ahead of the active head fire."""

from __future__ import annotations

import numpy as np

from prometheus.agents.units import AgentUnit, UnitAction
from prometheus.simulation.engine import BURNING, FIREBREAK, UNBURNED


def plan_dozer_firebreaks(
    units: list[AgentUnit],
    state_grid: np.ndarray,
    wind_dir_from_deg: float,
    lead_distance_cells: float = 4.0,
) -> list[UnitAction]:
    """Assign available bulldozers to cut permanent FIREBREAK cells ahead of the head fire."""
    dozers = [u for u in units if u.is_available and u.unit_type == "bulldozer"]
    if not dozers:
        return []

    br, bc = np.where(state_grid == BURNING)
    if len(br) == 0:
        return []

    h, w = state_grid.shape
    cent_r, cent_c = float(br.mean()), float(bc.mean())

    # Unit vector in direction wind is BLOWING TOWARDS (grid coords: +r south, +c east)
    to_rad = np.radians((wind_dir_from_deg + 180.0) % 360.0)
    dr_w = -float(np.cos(to_rad))
    dc_w = float(np.sin(to_rad))
    # Perpendicular line across the head fire
    perp_r, perp_c = -dc_w, dr_w

    # Project burning cells onto wind axis to find head fire front
    proj = (br - cent_r) * dr_w + (bc - cent_c) * dc_w
    head_idx = int(np.argmax(proj))
    anchor_r = br[head_idx] + lead_distance_cells * dr_w
    anchor_c = bc[head_idx] + lead_distance_cells * dc_w

    # Build ordered candidate cells along a perpendicular line (length 9 cells)
    candidates: list[tuple[int, int]] = []
    for offset in range(-4, 5):
        rr = int(np.clip(round(anchor_r + offset * perp_r), 0, h - 1))
        cc = int(np.clip(round(anchor_c + offset * perp_c), 0, w - 1))
        if state_grid[rr, cc] == UNBURNED and (rr, cc) not in candidates:
            candidates.append((rr, cc))
    if not candidates:
        return []

    actions: list[UnitAction] = []
    for d in dozers:
        # Pick the closest unburned cell on the planned firebreak line
        best = min(candidates, key=lambda p: np.hypot(p[0] - d.row, p[1] - d.col))
        if state_grid[best[0], best[1]] == FIREBREAK:
            continue
        dist = float(np.hypot(best[0] - d.row, best[1] - d.col))
        actions.append(
            UnitAction(
                unit_id=d.unit_id,
                target_row=best[0],
                target_col=best[1],
                action_type="firebreak",
                reason="O3 dozer firebreak line perpendicular to downwind head fire",
                threat=1.0,
                travel_cost=round(dist / max(d.speed_offroad, 0.5), 3),
            )
        )
    return actions
