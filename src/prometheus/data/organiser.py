"""Clean loaders for organiser core_reference CSVs (resources, terrain, weather)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from prometheus.agents.units import AgentUnit
from prometheus.blackout.packets import (
    DEFAULT_RAW_DIR,
    FT_TO_M,
    GRID_H,
    GRID_W,
    KMH_TO_MPS,
    SENTINEL_VALUE,
    cell_id_to_rc,
)

CORE_REF_SUBDIR = Path("core_reference")
CELL_SIZE_M = 100.0
STEP_MINUTES = 10.0


@dataclass(frozen=True)
class OrganiserTerrain:
    """Cleaned 64x64 terrain arrays from ``core_reference/terrain.csv``."""

    elevation_m: np.ndarray
    fuel_density: np.ndarray
    fuel_moisture: np.ndarray
    land_cover: np.ndarray
    duplicates_removed: int
    fuel_sentinels_imputed: int
    ft_rows_converted: int


@dataclass(frozen=True)
class OrganiserWeatherSummary:
    """Cleaned weather snapshot from ``core_reference/weather.csv``."""

    hour: int
    wind_speed_mps: float
    wind_from_deg: float
    temp_c: float
    humidity_frac: float
    kmh_rows_converted: int
    n_rows: int


def load_organiser_resources(
    raw_dir: Path = DEFAULT_RAW_DIR,
    cell_size_m: float = CELL_SIZE_M,
    step_minutes: float = STEP_MINUTES,
) -> list[AgentUnit]:
    """Load organiser firefighting units ``U1``..``U6`` from ``core_reference/resources.csv``."""
    path = raw_dir / CORE_REF_SUBDIR / "resources.csv"
    if not path.exists():
        raise FileNotFoundError(f"Organiser resources file not found: {path}")

    df = pd.read_csv(path)
    units: list[AgentUnit] = []
    for row in df.itertuples(index=False):
        r, c = cell_id_to_rc(str(row.start_cell))
        speed_m_per_min = float(row.speed_m_per_min)
        cells_per_step = max(0.1, (speed_m_per_min * step_minutes) / cell_size_m)
        cooldown_min = float(row.cooldown_min)
        cooldown_steps = max(1, int(math.ceil(cooldown_min / step_minutes)))
        units.append(
            AgentUnit(
                unit_id=str(row.unit_id).strip(),
                unit_type="crew",
                row=float(r),
                col=float(c),
                speed_road=cells_per_step,
                speed_offroad=cells_per_step,
                capacity=int(row.capacity_cells),
                action_radius=1,
                suppress_duration_steps=3,
                cooldown_steps=cooldown_steps,
                refill_at_water=False,
                ignores_terrain=False,
            )
        )
    return units


def load_organiser_terrain(raw_dir: Path = DEFAULT_RAW_DIR) -> OrganiserTerrain:
    """Load and clean ``core_reference/terrain.csv`` into 64x64 arrays.

    Handles mixed ``m``/``ft`` elevation units, ``-999.0`` fuel sentinels, and
    duplicate ``cell_id`` rows.
    """
    path = raw_dir / CORE_REF_SUBDIR / "terrain.csv"
    if not path.exists():
        raise FileNotFoundError(f"Organiser terrain file not found: {path}")

    df = pd.read_csv(path)
    n_raw = len(df)
    df = df.drop_duplicates(subset=["cell_id"], keep="first").copy()
    duplicates_removed = n_raw - len(df)

    unit_col = df["elevation_unit"].astype(str).str.strip().str.lower()
    is_ft = unit_col == "ft"
    ft_rows_converted = int(is_ft.sum())
    elev = df["elevation"].astype(float).to_numpy().copy()
    elev[is_ft.to_numpy()] *= FT_TO_M

    fuel = df["fuel_density"].astype(float).to_numpy().copy()
    bad_fuel = (fuel <= SENTINEL_VALUE + 1.0) | ~np.isfinite(fuel)
    fuel_sentinels_imputed = int(bad_fuel.sum())
    valid_fuel = fuel[~bad_fuel]
    fuel_median = float(np.median(valid_fuel)) if len(valid_fuel) > 0 else 0.5
    fuel[bad_fuel] = fuel_median
    fuel = np.clip(fuel, 0.0, 1.0)

    moist = df["fuel_moisture"].astype(float).to_numpy().copy()
    bad_moist = (moist <= SENTINEL_VALUE + 1.0) | ~np.isfinite(moist)
    valid_moist = moist[~bad_moist]
    moist_median = float(np.median(valid_moist)) if len(valid_moist) > 0 else 0.25
    moist[bad_moist] = moist_median
    moist = np.clip(moist, 0.0, 1.0)

    elev_grid = np.full((GRID_H, GRID_W), float(np.nanmedian(elev)), dtype=np.float32)
    fuel_grid = np.full((GRID_H, GRID_W), fuel_median, dtype=np.float32)
    moist_grid = np.full((GRID_H, GRID_W), moist_median, dtype=np.float32)
    cover_grid = np.full((GRID_H, GRID_W), "unknown", dtype=object)

    for i, cell_id in enumerate(df["cell_id"].astype(str)):
        r, c = cell_id_to_rc(cell_id)
        elev_grid[r, c] = float(elev[i])
        fuel_grid[r, c] = float(fuel[i])
        moist_grid[r, c] = float(moist[i])
        cover_grid[r, c] = str(df["land_cover"].iloc[i]).strip().lower()
    # CAL01 truth marks exactly the rock cells as not burnable.
    fuel_grid[cover_grid == "rock"] = 0.0

    return OrganiserTerrain(
        elevation_m=elev_grid,
        fuel_density=fuel_grid,
        fuel_moisture=moist_grid,
        land_cover=cover_grid,
        duplicates_removed=duplicates_removed,
        fuel_sentinels_imputed=fuel_sentinels_imputed,
        ft_rows_converted=ft_rows_converted,
    )


def load_organiser_weather(
    raw_dir: Path = DEFAULT_RAW_DIR,
    step: int = 0,
) -> OrganiserWeatherSummary:
    """Load and clean ``core_reference/weather.csv`` for the hour matching ``step``."""
    path = raw_dir / CORE_REF_SUBDIR / "weather.csv"
    if not path.exists():
        raise FileNotFoundError(f"Organiser weather file not found: {path}")

    df = pd.read_csv(path)
    unit_col = df["speed_unit"].astype(str).str.strip().str.lower()
    is_kmh = unit_col.isin({"km/h", "kmh", "kph"})
    kmh_rows_converted = int(is_kmh.sum())
    wind_mps = df["wind_speed"].astype(float).to_numpy().copy()
    wind_mps[is_kmh.to_numpy()] *= KMH_TO_MPS
    df = df.assign(wind_speed_mps=wind_mps)

    hour = int((step * STEP_MINUTES) // 60) % 24
    sub = df[df["hour"] == hour]
    if sub.empty:
        sub = df

    rad = np.deg2rad(sub["wind_from_deg"].astype(float).to_numpy())
    mean_sin = float(np.nanmean(np.sin(rad)))
    mean_cos = float(np.nanmean(np.cos(rad)))
    mean_dir = float((np.rad2deg(np.arctan2(mean_sin, mean_cos)) + 360.0) % 360.0)

    return OrganiserWeatherSummary(
        hour=hour,
        wind_speed_mps=round(float(np.nanmean(sub["wind_speed_mps"])), 3),
        wind_from_deg=round(mean_dir, 2),
        temp_c=round(float(np.nanmean(sub["temp_c"])), 2),
        humidity_frac=round(float(np.nanmean(sub["humidity_pct"])) / 100.0, 4),
        kmh_rows_converted=kmh_rows_converted,
        n_rows=len(sub),
    )
