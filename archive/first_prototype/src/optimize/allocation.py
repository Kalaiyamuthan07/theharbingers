"""Resource optimisation and unit-to-target assignment solver."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from fireline.agents.unit import FirefightingUnit


@dataclass(frozen=True)
class CandidateTarget:
    """High-priority active fire / perimeter cell scored for intervention."""

    row: int
    col: int
    priority: float


def select_priority_targets(
    burning_mask: np.ndarray,
    risk_map: np.ndarray,
    wind_u: np.ndarray,
    wind_v: np.ndarray,
    max_targets: int = 12,
    min_spacing_cells: float = 2.0,
) -> list[CandidateTarget]:
    """Identify the top high-risk active burning cells, preferring downwind flanks.

    Uses spatial non-max spacing so units spread across the fire front rather than
    stacking onto a single cell.
    """
    rows, cols = np.where(burning_mask)
    if len(rows) == 0:
        return []

    centroid_r = float(rows.mean())
    centroid_c = float(cols.mean())
    mean_u = float(wind_u.mean())
    mean_v = float(wind_v.mean())
    # Grid wind vector: (w_r, w_c) = (-v, u)
    w_r, w_c = -mean_v, mean_u
    w_norm = float(np.hypot(w_r, w_c))

    scored: list[CandidateTarget] = []
    for r, c in zip(rows, cols):
        base_risk = float(risk_map[r, c])
        # Bias toward downwind head of the fire (fastest-spreading sector)
        if w_norm > 1e-4:
            dr, dc = r - centroid_r, c - centroid_c
            d_norm = float(np.hypot(dr, dc))
            align = ((dr * w_r + dc * w_c) / (d_norm * w_norm)) if d_norm > 1e-4 else 0.0
        else:
            align = 0.0
        score = 0.55 * base_risk + 0.45 * max(0.0, 0.5 + 0.5 * align)
        scored.append(CandidateTarget(row=int(r), col=int(c), priority=score))

    scored.sort(key=lambda t: t.priority, reverse=True)

    # Greedy diversity filtering
    selected: list[CandidateTarget] = []
    for cand in scored:
        if all(np.hypot(cand.row - s.row, cand.col - s.col) >= min_spacing_cells for s in selected):
            selected.append(cand)
            if len(selected) >= max_targets:
                break
    return selected


def assign_units_optimal(
    units: list[FirefightingUnit],
    targets: list[CandidateTarget],
    distance_weight: float = 0.12,
) -> dict[str, CandidateTarget]:
    """Assign available (non-cooling-down) units to targets via Hungarian algorithm.

    Units on cooldown (`not unit.is_available`) are strictly excluded before
    building the cost matrix so they can NEVER receive an assignment.
    """
    available = [u for u in units if u.is_available]
    if not available or not targets:
        return {}

    n_u = len(available)
    n_t = len(targets)
    cost = np.zeros((n_u, n_t), dtype=np.float64)

    for i, u in enumerate(available):
        for j, t in enumerate(targets):
            dist = u.distance_to(t.row, t.col)
            # Minimize travel time penalized against priority value
            travel_steps = dist / max(u.speed_cells_per_step, 0.1)
            value = t.priority * (0.7 + 0.3 * u.suppression_strength)
            cost[i, j] = distance_weight * travel_steps - value

    row_ind, col_ind = linear_sum_assignment(cost)
    assignments: dict[str, CandidateTarget] = {}
    for ri, ci in zip(row_ind, col_ind):
        assignments[available[ri].unit_id] = targets[ci]
    return assignments
