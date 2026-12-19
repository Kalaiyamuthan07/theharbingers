"""Shared YAML configuration loading and fixed grid contract helpers."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_GRID_CONFIG = REPO_ROOT / "config" / "grid.yaml"
DEFAULT_FUEL_CONFIG = REPO_ROOT / "config" / "fuel_models.yaml"
DEFAULT_SCENARIO_CONFIG = REPO_ROOT / "config" / "scenario_baseline.yaml"

CHANNELS: tuple[str, ...] = (
    "elevation_m",
    "slope_deg",
    "fuel_density",
    "fuel_moisture",
    "wind_u_mps",
    "wind_v_mps",
    "prior_fire_mask",
    "ignition_risk",
)


@dataclass(frozen=True)
class GridContract:
    """Fixed 64x64 / 100 m / 10-minute operational contract."""

    height: int = 64
    width: int = 64
    cell_size_m: float = 100.0
    step_minutes: float = 10.0
    burn_duration_steps: int = 10
    suppression_radius_cells: float = 1.5
    containment_patience_steps: int = 3
    channels: tuple[str, ...] = CHANNELS

    @property
    def cell_area_ha(self) -> float:
        return (self.cell_size_m * self.cell_size_m) / 10_000.0

    @property
    def shape(self) -> tuple[int, int]:
        return (self.height, self.width)


@dataclass(frozen=True)
class FuelModel:
    """Single vegetation/fuel class."""

    fuel_id: int
    name: str
    description: str
    fuel_density: float
    base_spread_rate: float
    moisture_extinction: float
    burn_duration_steps: int
    color: str = "#15803d"


def resolve_path(path: str | Path) -> Path:
    """Resolve a path relative to the repo root if not absolute."""
    p = Path(path)
    return p if p.is_absolute() else (REPO_ROOT / p)


def load_yaml(path: str | Path) -> dict[str, Any]:
    with open(resolve_path(path), "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return data


def load_grid_contract(path: str | Path = DEFAULT_GRID_CONFIG) -> GridContract:
    raw = load_yaml(path)
    g = raw.get("grid", {})
    s = raw.get("simulation", {})
    ch = tuple(raw.get("channels", CHANNELS))
    return GridContract(
        height=int(g.get("height", 64)),
        width=int(g.get("width", 64)),
        cell_size_m=float(g.get("cell_size_m", 100.0)),
        step_minutes=float(g.get("step_minutes", 10.0)),
        burn_duration_steps=int(s.get("burn_duration_steps", 10)),
        suppression_radius_cells=float(s.get("suppression_radius_cells", 1.5)),
        containment_patience_steps=int(s.get("containment_patience_steps", 3)),
        channels=ch,
    )


def load_fuel_models(path: str | Path = DEFAULT_FUEL_CONFIG) -> dict[int, FuelModel]:
    raw = load_yaml(path)
    models: dict[int, FuelModel] = {}
    for fid, spec in raw.get("fuel_models", {}).items():
        idx = int(fid)
        models[idx] = FuelModel(
            fuel_id=idx,
            name=str(spec.get("name", f"fuel_{idx}")),
            description=str(spec.get("description", "")),
            fuel_density=float(spec.get("fuel_density", 0.0)),
            base_spread_rate=float(spec.get("base_spread_rate", 0.0)),
            moisture_extinction=float(spec.get("moisture_extinction", 0.25)),
            burn_duration_steps=int(spec.get("burn_duration_steps", 0)),
            color=str(spec.get("color", "#15803d")),
        )
    return models


def load_scenario(path: str | Path = DEFAULT_SCENARIO_CONFIG) -> dict[str, Any]:
    return load_yaml(path)
