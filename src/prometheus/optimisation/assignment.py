"""Risk-weighted Hungarian assignment solver with explainability metadata."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from prometheus.agents.units import AgentUnit, UnitAction


@dataclass(frozen=True)
class TargetCandidate:
    row: int
    col: int
    threat: float


def top_k_threat_targets(
    burning_mask: np.ndarray,
    threat_map: np.ndarray,
    top_k: int = 16,
    min_spacing: float = 2.0,
) -> list[TargetCandidate]:
    """Pick spatially diverse active/perimeter cells with highest threat score."""
    rows, cols = np.where(burning_mask)
    if len(rows) == 0:
        return []
    scored = sorted(
        (TargetCandidate(int(r), int(c), float(threat_map[r, c])) for r, c in zip(rows, cols)),
        key=lambda t: t.threat,
        reverse=True,
    )
    selected: list[TargetCandidate] = []
    for cand in scored:
        if all(np.hypot(cand.row - s.row, cand.col - s.col) >= min_spacing for s in selected):
            selected.append(cand)
            if len(selected) >= top_k:
                break
    return selected


def hungarian_assign(
    units: list[AgentUnit],
    targets: list[TargetCandidate],
    travel_cost_weight: float = 0.25,
    action_type: str = "suppress",
) -> list[UnitAction]:
    """Assign available units to targets via `scipy.optimize.linear_sum_assignment`.

    Units on cooldown, refilling, or disabled are strictly excluded before
    forming the cost matrix so they can NEVER receive an assignment.
    """
    available = [u for u in units if u.is_available and u.unit_type != "bulldozer"]
    if not available or not targets:
        return []

    cost = np.zeros((len(available), len(targets)), dtype=np.float64)
    travel_mat = np.zeros_like(cost)
    for i, u in enumerate(available):
        spd = max(u.speed_offroad, 0.5)
        for j, t in enumerate(targets):
            dist = float(np.hypot(t.row - u.row, t.col - u.col))
            t_cost = dist / spd
            travel_mat[i, j] = t_cost
            cost[i, j] = travel_cost_weight * t_cost - t.threat

    ri, ci = linear_sum_assignment(cost)
    actions: list[UnitAction] = []
    for i, j in zip(ri, ci):
        u = available[i]
        t = targets[j]
        tc = float(travel_mat[i, j])
        actions.append(
            UnitAction(
                unit_id=u.unit_id,
                target_row=t.row,
                target_col=t.col,
                action_type=action_type,
                reason=f"O1/O2 Hungarian: threat={t.threat:.3f}, travel={tc:.2f} steps",
                threat=round(t.threat, 4),
                travel_cost=round(tc, 3),
            )
        )
    return actions
