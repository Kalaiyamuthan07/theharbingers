"""Default priority-score multi-agent coordinator backed by Hungarian allocation."""

from __future__ import annotations

from typing import Any

import numpy as np

from fireline.agents.unit import FirefightingUnit
from fireline.optimize.allocation import assign_units_optimal, select_priority_targets
from fireline.simulation.grid import FireGridState
from fireline.simulation.physics import BURNING


def _sector_label(row: int, col: int, h: int = 64, w: int = 64) -> str:
    """Human-readable sector label (e.g. 'C4') for offline mission logs."""
    letters = "ABCDEFGH"
    r_idx = min(int(row / max(h / 8, 1)), 7)
    c_idx = min(int(col / max(w / 8, 1)), 7) + 1
    return f"{letters[r_idx]}{c_idx}"


class GreedyCoordinator:
    """Coordinates multiple firefighting units under speed, capacity, and cooldown limits."""

    def __init__(self, distance_weight: float = 0.12, max_targets: int = 12) -> None:
        self.distance_weight = distance_weight
        self.max_targets = max_targets
        self.units: list[FirefightingUnit] = []

    def reset(self, fleet_cfg: list[dict[str, Any]]) -> None:
        self.units = [FirefightingUnit.from_config(u) for u in fleet_cfg]

    def step(
        self,
        grid: FireGridState,
        risk_map: np.ndarray,
        step_idx: int,
        suppression_radius: float = 1.5,
    ) -> list[str]:
        """Tick cooldowns, allocate available units to high-risk fire cells, move & suppress."""
        logs: list[str] = []
        h, w = grid.state.shape
        mins = step_idx * int(grid.contract.step_minutes)

        # 1. Tick cooldown timers first
        for u in self.units:
            recovered = u.tick_cooldown()
            if recovered:
                logs.append(
                    f"[Step {step_idx:02d} | {mins:03d}m] "
                    f"{u.unit_id} back online (cooldown complete)."
                )

        # 2. Identify active high-risk downwind targets
        burning_mask = grid.state == BURNING
        targets = select_priority_targets(
            burning_mask=burning_mask,
            risk_map=risk_map,
            wind_u=grid.wind_u,
            wind_v=grid.wind_v,
            max_targets=self.max_targets,
        )
        if not targets:
            return logs

        # 3. Assign only available (non-cooling-down) units
        assignments = assign_units_optimal(
            units=self.units,
            targets=targets,
            distance_weight=self.distance_weight,
        )

        # 4. Move and suppress
        for u in self.units:
            if not u.is_available:
                continue
            tgt = assignments.get(u.unit_id)
            if tgt is None:
                continue

            prev_target = u.target
            u.target = (tgt.row, tgt.col)
            if (
                prev_target is None
                or np.hypot(prev_target[0] - tgt.row, prev_target[1] - tgt.col) >= 3.0
            ):
                sec = _sector_label(tgt.row, tgt.col, h, w)
                logs.append(
                    f"[Step {step_idx:02d} | {mins:03d}m] {u.unit_id} dispatched to Sector {sec} "
                    f"({tgt.row},{tgt.col}) — priority {tgt.priority:.2f}"
                )

            u.move_toward(tgt.row, tgt.col)
            if u.distance_to(tgt.row, tgt.col) <= max(suppression_radius, 1.2):
                pr, pc = u.position
                contained = grid.apply_suppression(
                    row=pr,
                    col=pc,
                    strength=u.suppression_strength,
                    radius_cells=suppression_radius,
                )
                u.total_cells_contained += contained
                u.perform_action()
                if u.is_on_cooldown:
                    logs.append(
                        f"[Step {step_idx:02d} | {mins:03d}m] {u.unit_id} reached capacity "
                        f"-> cooldown ({u.cooldown_remaining} steps)."
                    )
        return logs

    def get_trails(self) -> dict[str, list[tuple[int, int]]]:
        return {u.unit_id: list(u.trail) for u in self.units}

    def get_unit_metrics(self) -> dict[str, dict[str, float]]:
        return {u.unit_id: u.metrics() for u in self.units}
