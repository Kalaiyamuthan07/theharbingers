"""Procedural terrain, fuel, moisture, and wind generator (fully offline)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter

from fireline.config import (
    DEFAULT_FUEL_CONFIG,
    DEFAULT_GRID_CONFIG,
    DEFAULT_SCENARIO_CONFIG,
    FuelModel,
    GridContract,
    load_fuel_models,
    load_grid_contract,
    load_scenario,
)
from fireline.data.preprocess import compute_slope_deg


@dataclass
class SyntheticLandscape:
    """Generated static landscape + initial conditions matching the internal schema."""

    elevation_m: np.ndarray
    slope_deg: np.ndarray
    fuel_type: np.ndarray  # int32 class ids from config/fuel_models.yaml
    fuel_density: np.ndarray
    fuel_moisture: np.ndarray
    wind_u_mps: np.ndarray
    wind_v_mps: np.ndarray
    prior_fire_mask: np.ndarray
    ignition_risk: np.ndarray
    fuel_models: dict[int, FuelModel]
    contract: GridContract
    seed: int

    def as_tensor_dict(self) -> dict[str, np.ndarray]:
        return {
            "elevation_m": self.elevation_m,
            "slope_deg": self.slope_deg,
            "fuel_density": self.fuel_density,
            "fuel_moisture": self.fuel_moisture,
            "wind_u_mps": self.wind_u_mps,
            "wind_v_mps": self.wind_v_mps,
            "prior_fire_mask": self.prior_fire_mask,
            "ignition_risk": self.ignition_risk,
        }


def _fbm_noise(rng: np.random.Generator, shape: tuple[int, int]) -> np.ndarray:
    """Smooth multi-octave value noise using Gaussian-filtered white noise (no external deps)."""
    acc = np.zeros(shape, dtype=np.float32)
    amp = 1.0
    total_amp = 0.0
    for sigma in (10.0, 5.0, 2.5, 1.2):
        layer = gaussian_filter(rng.standard_normal(shape).astype(np.float32), sigma=sigma)
        layer = (layer - layer.mean()) / (layer.std() + 1e-6)
        acc += amp * layer
        total_amp += amp
        amp *= 0.55
    acc /= total_amp
    lo, hi = float(acc.min()), float(acc.max())
    return (acc - lo) / max(hi - lo, 1e-6)


def met_wind_to_uv(speed_mps: float, dir_from_deg: float) -> tuple[float, float]:
    """Convert meteorological wind (direction FROM which wind blows, deg CW from N) to (u, v).

    +u = east (+col), +v = north (-row).
    """
    to_rad = np.radians((dir_from_deg + 180.0) % 360.0)
    u = float(speed_mps * np.sin(to_rad))
    v = float(speed_mps * np.cos(to_rad))
    return u, v


def generate_scenario(
    scenario_cfg: dict[str, Any] | None = None,
    seed: int | None = None,
    contract: GridContract | None = None,
    fuel_models: dict[int, FuelModel] | None = None,
) -> SyntheticLandscape:
    """Generate a deterministic, hilly wildfire landscape with realistic patches and firebreak."""
    if scenario_cfg is None:
        scenario_cfg = load_scenario(DEFAULT_SCENARIO_CONFIG)
    if contract is None:
        grid_path = scenario_cfg.get("grid_config", DEFAULT_GRID_CONFIG)
        contract = load_grid_contract(grid_path)
    if fuel_models is None:
        fuel_path = scenario_cfg.get("fuel_config", DEFAULT_FUEL_CONFIG)
        fuel_models = load_fuel_models(fuel_path)

    use_seed = int(scenario_cfg.get("seed", 42) if seed is None else seed)
    rng = np.random.default_rng(use_seed)
    h, w = contract.shape

    # 1. Elevation: diagonal ridge + multi-octave noise (Ooty-inspired 1600-2400 m elevation)
    rr, cc = np.meshgrid(np.linspace(0, 1, h), np.linspace(0, 1, w), indexing="ij")
    ridge = np.exp(-((rr - (0.72 - 0.45 * cc)) ** 2) / 0.085)
    elev_norm = 0.55 * _fbm_noise(rng, (h, w)) + 0.45 * ridge
    elevation_m = (1600.0 + 750.0 * elev_norm).astype(np.float32)
    slope_deg = compute_slope_deg(elevation_m, contract.cell_size_m)

    # 2. Fuel classes via vegetation noise + elevation bands + a winding stream/road firebreak
    veg_noise = _fbm_noise(rng, (h, w))
    fuel_type = np.zeros((h, w), dtype=np.int32)
    fuel_type[veg_noise >= 0.14] = 5  # agricultural buffer
    fuel_type[veg_noise >= 0.28] = 1  # short grass
    fuel_type[veg_noise >= 0.44] = 2  # shrubland
    fuel_type[veg_noise >= 0.62] = 3  # timber understory
    fuel_type[(veg_noise >= 0.74) & (elev_norm >= 0.48)] = 4  # dense conifer / shola

    # Natural stream / valley road break near NE quadrant (adds tactical geography)
    stream_center = (0.28 * w + 0.55 * np.arange(h) + 2.5 * np.sin(np.arange(h) / 6.0)).astype(int)
    for r in range(h):
        c0 = stream_center[r]
        if 0 <= c0 < w and r < int(0.62 * h):
            fuel_type[r, max(0, c0 - 1) : min(w, c0 + 1)] = 0

    # Derive fuel_density from fuel_models with subtle local variation
    base_density = np.zeros((h, w), dtype=np.float32)
    for fid, fm in fuel_models.items():
        base_density[fuel_type == fid] = fm.fuel_density
    local_var = 0.88 + 0.24 * _fbm_noise(rng, (h, w))
    fuel_density = np.clip(base_density * local_var, 0.0, 1.0).astype(np.float32)
    fuel_density[fuel_type == 0] = 0.0

    # 3. Moisture: drier on sunny/high-temp low-RH slopes, wetter near stream & low hollows
    weather_cfg = scenario_cfg.get("weather", {})
    rh = float(weather_cfg.get("relative_humidity_pct", 28.0))
    base_moisture = np.clip(0.06 + (rh / 100.0) * 0.28, 0.05, 0.35)
    moisture_noise = _fbm_noise(rng, (h, w))
    fuel_moisture = np.clip(
        base_moisture + 0.14 * (moisture_noise - 0.5) - 0.04 * (elev_norm - 0.5), 0.04, 0.45
    ).astype(np.float32)
    # Wet margin adjacent to non-burnable stream
    stream_wet = gaussian_filter((fuel_type == 0).astype(np.float32), sigma=1.6)
    fuel_moisture = np.clip(fuel_moisture + 0.14 * stream_wet, 0.04, 0.55).astype(np.float32)

    # 4. Initial wind field (slight spatial curl over uniform baseline)
    w_speed = float(weather_cfg.get("initial_wind_speed_mps", 6.0))
    w_dir = float(weather_cfg.get("initial_wind_dir_deg", 225.0))
    u0, v0 = met_wind_to_uv(w_speed, w_dir)
    wind_u = (u0 + 0.6 * (_fbm_noise(rng, (h, w)) - 0.5)).astype(np.float32)
    wind_v = (v0 + 0.6 * (_fbm_noise(rng, (h, w)) - 0.5)).astype(np.float32)

    # 5. Initial ignition mask (ensure ignition cells are burnable)
    prior_fire_mask = np.zeros((h, w), dtype=np.float32)
    for r, c in scenario_cfg.get("ignitions", [[40, 20], [36, 26]]):
        ri = int(np.clip(r, 0, h - 1))
        ci = int(np.clip(c, 0, w - 1))
        if fuel_type[ri, ci] == 0:
            fuel_type[ri, ci] = 2
            fuel_density[ri, ci] = max(fuel_models[2].fuel_density, 0.7)
        prior_fire_mask[ri, ci] = 1.0

    # 6. Static ignition-risk prior (combines fuel load, dryness, and slope)
    dryness = np.clip(1.0 - fuel_moisture / 0.38, 0.0, 1.0)
    slope_norm = np.clip(slope_deg / 35.0, 0.0, 1.0)
    ignition_risk = np.clip(
        0.45 * fuel_density + 0.40 * dryness + 0.15 * slope_norm, 0.0, 1.0
    ).astype(np.float32)
    ignition_risk[fuel_type == 0] = 0.0

    return SyntheticLandscape(
        elevation_m=elevation_m,
        slope_deg=slope_deg,
        fuel_type=fuel_type,
        fuel_density=fuel_density,
        fuel_moisture=fuel_moisture,
        wind_u_mps=wind_u,
        wind_v_mps=wind_v,
        prior_fire_mask=prior_fire_mask,
        ignition_risk=ignition_risk,
        fuel_models=fuel_models,
        contract=contract,
        seed=use_seed,
    )
