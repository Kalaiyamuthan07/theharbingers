"""Unit types, state machine (IDLE/MOVING/ACTING/COOLDOWN/REFILL), and actions."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

import yaml


class UnitState(str, Enum):
    IDLE = "IDLE"
    MOVING = "MOVING"
    ACTING = "ACTING"
    COOLDOWN = "COOLDOWN"
    REFILL = "REFILL"


@dataclass(frozen=True)
class UnitAction:
    """Action returned by every strategy via `act(env_state) -> list[UnitAction]`."""

    unit_id: str
    target_row: int
    target_col: int
    action_type: str  # "suppress" | "firebreak" | "hold"
    reason: str = ""
    threat: float = 0.0
    travel_cost: float = 0.0


@dataclass
class AgentUnit:
    """Config-driven firefighting unit with explicit state machine."""

    unit_id: str
    unit_type: str
    row: float
    col: float
    speed_road: float
    speed_offroad: float
    capacity: int           # -1 means unlimited (bulldozer)
    action_radius: int
    suppress_duration_steps: int
    cooldown_steps: int
    refill_at_water: bool
    ignores_terrain: bool

    state: UnitState = UnitState.IDLE
    drops_remaining: int = 0
    cooldown_remaining: int = 0
    disabled: bool = False
    drops_used: int = 0
    active_steps: int = 0
    travel_cells: float = 0.0

    def __post_init__(self) -> None:
        self.drops_remaining = self.capacity

    @property
    def is_available(self) -> bool:
        """Disabled, cooling-down, or refilling units are NEVER assignable."""
        if self.disabled:
            return False
        return self.state not in {UnitState.COOLDOWN, UnitState.REFILL}

    @property
    def position(self) -> tuple[int, int]:
        return (int(round(self.row)), int(round(self.col)))

    def tick(self) -> None:
        """Advance cooldown/refill timers by one step."""
        if self.disabled:
            return
        if self.state in {UnitState.COOLDOWN, UnitState.REFILL}:
            self.cooldown_remaining -= 1
            if self.cooldown_remaining <= 0:
                self.cooldown_remaining = 0
                if self.capacity > 0 and self.state == UnitState.REFILL:
                    self.drops_remaining = self.capacity
                elif self.capacity > 0 and self.drops_remaining <= 0:
                    self.drops_remaining = self.capacity
                self.state = UnitState.IDLE

    def record_action(self) -> None:
        """Consume capacity and enter COOLDOWN/REFILL when exhausted."""
        self.active_steps += 1
        if self.capacity < 0:
            self.state = UnitState.ACTING
            return
        self.drops_used += 1
        self.drops_remaining -= 1
        if self.drops_remaining <= 0:
            if self.refill_at_water:
                self.state = UnitState.REFILL
                self.cooldown_remaining = max(1, self.cooldown_steps)
            elif self.cooldown_steps > 0:
                self.state = UnitState.COOLDOWN
                self.cooldown_remaining = self.cooldown_steps
            else:
                self.drops_remaining = self.capacity
                self.state = UnitState.IDLE
        elif self.cooldown_steps > 0:
            self.state = UnitState.COOLDOWN
            self.cooldown_remaining = max(1, self.cooldown_steps // 2)
        else:
            self.state = UnitState.ACTING


def load_fleet(path: str | Path = "configs/agents.yaml") -> list[AgentUnit]:
    """Load fleet definitions from YAML config (no hardcoded unit specs)."""
    with open(path, "r", encoding="utf-8") as f:
        cfg: dict[str, Any] = yaml.safe_load(f) or {}
    types = cfg["unit_types"]
    units: list[AgentUnit] = []
    for item in cfg["fleet"]:
        spec = types[item["type"]]
        units.append(
            AgentUnit(
                unit_id=str(item["id"]),
                unit_type=str(item["type"]),
                row=float(item["start_row"]),
                col=float(item["start_col"]),
                speed_road=float(spec["speed_road"]),
                speed_offroad=float(spec["speed_offroad"]),
                capacity=int(spec["capacity"]),
                action_radius=int(spec["action_radius"]),
                suppress_duration_steps=int(spec["suppress_duration_steps"]),
                cooldown_steps=int(spec["cooldown_steps"]),
                refill_at_water=bool(spec["refill_at_water"]),
                ignores_terrain=bool(spec["ignores_terrain"]),
            )
        )
    return units
