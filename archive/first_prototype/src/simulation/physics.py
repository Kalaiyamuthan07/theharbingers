"""Vectorised cellular-automata wildfire propagation engine (NumPy, offline)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Cell fire states (uint8)
UNBURNED = 0
BURNING = 1
BURNED = 2
CONTAINED = 3

# 8-connected neighbour offsets: (dr, dc, distance_multiplier)
_NEIGHBOURS: tuple[tuple[int, int, float], ...] = (
    (-1, 0, 1.0),
    (1, 0, 1.0),
    (0, -1, 1.0),
    (0, 1, 1.0),
    (-1, -1, float(np.sqrt(2.0))),
    (-1, 1, float(np.sqrt(2.0))),
    (1, -1, float(np.sqrt(2.0))),
    (1, 1, float(np.sqrt(2.0))),
)


@dataclass(frozen=True)
class PhysicsParams:
    """Parameters governing the Rothermel-inspired CA spread kernel."""

    base_ignition_prob: float = 0.24
    wind_coeff: float = 0.20  # exponential alignment boost per m/s
    slope_coeff: float = 2.6  # exponential slope boost
    max_single_prob: float = 0.96
    cell_size_m: float = 100.0
    default_burn_duration: int = 10
    default_moisture_extinction: float = 0.30


def _shift_2d(arr: np.ndarray, dr: int, dc: int, fill: float = 0.0) -> np.ndarray:
    """Shift a 2D array by (dr, dc) WITHOUT wrap-around so target[r, c] = source[r - dr, c - dc]."""
    h, w = arr.shape
    out = np.full((h, w), fill, dtype=arr.dtype)
    src_r0 = max(0, -dr)
    src_r1 = min(h, h - dr)
    src_c0 = max(0, -dc)
    src_c1 = min(w, w - dc)
    dst_r0 = max(0, dr)
    dst_r1 = min(h, h + dr)
    dst_c0 = max(0, dc)
    dst_c1 = min(w, w + dc)
    if src_r1 > src_r0 and src_c1 > src_c0:
        out[dst_r0:dst_r1, dst_c0:dst_c1] = arr[src_r0:src_r1, src_c0:src_c1]
    return out


def compute_spread_probabilities(
    state: np.ndarray,
    intensity: np.ndarray,
    elevation_m: np.ndarray,
    fuel_density: np.ndarray,
    fuel_moisture: np.ndarray,
    wind_u_mps: np.ndarray,
    wind_v_mps: np.ndarray,
    base_spread_rate: np.ndarray | None = None,
    moisture_extinction: np.ndarray | None = None,
    params: PhysicsParams | None = None,
) -> np.ndarray:
    """Compute per-cell probability of igniting on the next 10-min step."""
    p = params or PhysicsParams()
    h, w = state.shape

    burning_mask = (state == BURNING).astype(np.float32)
    if not np.any(burning_mask):
        return np.zeros((h, w), dtype=np.float32)

    unburned_burnable = (state == UNBURNED) & (fuel_density > 0.01)

    if base_spread_rate is None:
        base_rate = np.where(fuel_density > 0.01, 0.8, 0.0).astype(np.float32)
    else:
        base_rate = np.asarray(base_spread_rate, dtype=np.float32)

    if moisture_extinction is None:
        m_ext = np.full((h, w), p.default_moisture_extinction, dtype=np.float32)
    else:
        m_ext = np.maximum(np.asarray(moisture_extinction, dtype=np.float32), 0.01)

    # Target cell fuel & moisture susceptibility
    fuel_factor = base_rate * (0.4 + 0.6 * np.clip(fuel_density, 0.0, 1.0))
    m_ratio = np.clip(fuel_moisture / m_ext, 0.0, 1.5)
    moisture_factor = np.maximum(0.0, 1.0 - m_ratio**2)
    target_susceptibility = fuel_factor * moisture_factor

    # Convert wind (u=+east/+col, v=+north/-row) to grid vector (w_r, w_c)
    w_r = -wind_v_mps
    w_c = wind_u_mps
    w_speed = np.sqrt(w_r**2 + w_c**2)

    # Accumulate log(1 - p_ij) for numerical stability
    no_ignite_prob = np.ones((h, w), dtype=np.float32)

    for dr, dc, dist_mult in _NEIGHBOURS:
        # Source burning cell is at (r - dr, c - dc), propagating in direction (dr, dc)
        src_burning = _shift_2d(burning_mask, dr, dc, fill=0.0)
        if not np.any(src_burning):
            continue
        src_intensity = _shift_2d(intensity, dr, dc, fill=0.0)
        src_elev = _shift_2d(elevation_m, dr, dc, fill=0.0)

        # Unit propagation vector (dr/dist, dc/dist)
        ur = dr / dist_mult
        uc = dc / dist_mult

        # Wind alignment factor using source cell wind
        src_wr = _shift_2d(w_r, dr, dc, fill=0.0)
        src_wc = _shift_2d(w_c, dr, dc, fill=0.0)
        src_spd = _shift_2d(w_speed, dr, dc, fill=0.0)
        cos_theta = (src_wr * ur + src_wc * uc) / np.maximum(src_spd, 1e-4)
        cos_theta = np.where(src_spd > 1e-4, cos_theta, 0.0)
        wind_factor = np.exp(
            np.clip(p.wind_coeff * src_spd * np.maximum(cos_theta, -0.5), -1.5, 2.2)
        )

        # Slope factor: positive when propagating upslope (elev_target > elev_source)
        dist_m = p.cell_size_m * dist_mult
        slope = (elevation_m - src_elev) / dist_m
        slope_factor = np.exp(np.clip(p.slope_coeff * np.clip(slope, -0.6, 0.8), -1.2, 1.8))

        diag_weight = 1.0 / dist_mult
        p_ij = (
            p.base_ignition_prob
            * target_susceptibility
            * wind_factor
            * slope_factor
            * diag_weight
            * np.clip(src_intensity, 0.0, 1.5)
        )
        p_ij = np.clip(p_ij, 0.0, p.max_single_prob) * src_burning
        no_ignite_prob *= 1.0 - p_ij

    p_ignite = np.where(unburned_burnable, 1.0 - no_ignite_prob, 0.0)
    return np.clip(p_ignite, 0.0, 1.0).astype(np.float32)


def step_spread(
    state: np.ndarray,
    intensity: np.ndarray,
    burn_age: np.ndarray,
    elevation_m: np.ndarray,
    fuel_density: np.ndarray,
    fuel_moisture: np.ndarray,
    wind_u_mps: np.ndarray,
    wind_v_mps: np.ndarray,
    rng: np.random.Generator,
    base_spread_rate: np.ndarray | None = None,
    moisture_extinction: np.ndarray | None = None,
    burn_duration: np.ndarray | None = None,
    params: PhysicsParams | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Advance the fire grid by one 10-minute step.

    Returns (next_state, next_intensity, next_burn_age, ignite_prob_map).
    """
    p = params or PhysicsParams()
    next_state = state.copy()
    next_intensity = intensity.copy()
    next_age = burn_age.copy()

    ignite_prob = compute_spread_probabilities(
        state=state,
        intensity=intensity,
        elevation_m=elevation_m,
        fuel_density=fuel_density,
        fuel_moisture=fuel_moisture,
        wind_u_mps=wind_u_mps,
        wind_v_mps=wind_v_mps,
        base_spread_rate=base_spread_rate,
        moisture_extinction=moisture_extinction,
        params=p,
    )

    # Stochastic ignition with fixed RNG seed for reproducibility
    draws = rng.random(state.shape, dtype=np.float32)
    newly_ignited = (state == UNBURNED) & (draws < ignite_prob)
    next_state[newly_ignited] = BURNING
    next_intensity[newly_ignited] = np.clip(0.55 + 0.45 * fuel_density[newly_ignited], 0.3, 1.0)
    next_age[newly_ignited] = 0

    # Age existing burning cells and burn them out once fuel is exhausted
    was_burning = state == BURNING
    next_age[was_burning] += 1
    if burn_duration is None:
        dur = np.full(state.shape, p.default_burn_duration, dtype=np.int32)
    else:
        dur = np.maximum(burn_duration.astype(np.int32), 1)

    exhausted = was_burning & ((next_age >= dur) | (next_intensity <= 0.05))
    next_state[exhausted] = BURNED
    next_intensity[exhausted] = 0.0

    # Mild decay on active cells as fuel consumes
    still_burning = was_burning & (~exhausted)
    next_intensity[still_burning] = np.maximum(next_intensity[still_burning] * 0.96, 0.1)

    return next_state, next_intensity, next_age, ignite_prob
