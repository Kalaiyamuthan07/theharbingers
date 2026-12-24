"""Firefighting unit model with speed, operational capacity, and cooldown constraints."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class FirefightingUnit:
    """Represents a single firefighting resource (engine, crew, or helitack)."""

    unit_id: str
    name: str
    unit_type: str
    row: float
    col: float
    speed_cells_per_step: float = 2.0
    capacity: int = 3
    cooldown_steps: int = 3
    suppression_strength: float = 0.72
    water_per_action: float = 1.0

    # Dynamic operational state
    actions_used: int = 0
    cooldown_remaining: int = 0
    total_distance_cells: float = 0.0
    total_water_used: float = 0.0
    total_cells_contained: int = 0
    total_actions: int = 0
    cooldown_events: int = 0
    target: tuple[int, int] | None = None
    trail: list[tuple[int, int]] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.trail:
            self.trail.append((int(round(self.row)), int(round(self.col))))

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> FirefightingUnit:
        return cls(
            unit_id=str(cfg["id"]),
            name=str(cfg.get("name", cfg["id"])),
            unit_type=str(cfg.get("unit_type", "engine")),
            row=float(cfg.get("start_row", 0)),
            col=float(cfg.get("start_col", 0)),
            speed_cells_per_step=float(cfg.get("speed_cells_per_step", 2.0)),
            capacity=int(cfg.get("capacity", 3)),
            cooldown_steps=int(cfg.get("cooldown_steps", 3)),
            suppression_strength=float(cfg.get("suppression_strength", 0.72)),
            water_per_action=float(cfg.get("water_per_action", 1.0)),
        )

    @property
    def position(self) -> tuple[int, int]:
        return (int(round(self.row)), int(round(self.col)))

    @property
    def is_on_cooldown(self) -> bool:
        return self.cooldown_remaining > 0

    @property
    def is_available(self) -> bool:
        """A unit on cooldown MUST NEVER be assignable."""
        return not self.is_on_cooldown

    def tick_cooldown(self) -> bool:
        """Advance cooldown timer by 1 step. Returns True when unit just recovered."""
        if self.cooldown_remaining > 0:
            self.cooldown_remaining -= 1
            if self.cooldown_remaining == 0:
                self.actions_used = 0
                return True
        return False

    def move_toward(self, target_row: int, target_col: int) -> float:
        """Move up to speed_cells_per_step toward target. Returns distance travelled (cells)."""
        dr = target_row - self.row
        dc = target_col - self.col
        dist = float(np.hypot(dr, dc))
        if dist < 1e-6:
            return 0.0
        step_dist = min(dist, self.speed_cells_per_step)
        self.row += (dr / dist) * step_dist
        self.col += (dc / dist) * step_dist
        self.total_distance_cells += step_dist
        self.trail.append(self.position)
        return step_dist

    def distance_to(self, target_row: int, target_col: int) -> float:
        return float(np.hypot(target_row - self.row, target_col - self.col))

    def perform_action(self) -> None:
        """Record one suppression action and trigger cooldown when capacity is reached."""
        self.total_actions += 1
        self.actions_used += 1
        self.total_water_used += self.water_per_action
        if self.actions_used >= self.capacity:
            self.cooldown_remaining = self.cooldown_steps
            self.cooldown_events += 1
            self.target = None

    def metrics(self) -> dict[str, float]:
        return {
            "distance_cells": round(self.total_distance_cells, 2),
            "distance_km": round(self.total_distance_cells * 0.1, 3),
            "water_used": round(self.total_water_used, 2),
            "actions": float(self.total_actions),
            "cells_contained": float(self.total_cells_contained),
            "cooldown_events": float(self.cooldown_events),
        }
