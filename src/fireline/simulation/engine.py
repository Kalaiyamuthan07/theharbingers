"""Vectorised PyTorch FireSim cellular automaton engine (64x64, 100 m, 10 min steps).

All state is batched tensors `[B, 64, 64]` with seeded `torch.Generator`.
Zero Python loops over cells; zero network calls.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
import yaml

UNBURNED = 0
BURNING = 1
BURNED = 2
SUPPRESSED = 3
FIREBREAK = 4
NONFUEL = 5

# 8-neighbourhood shifts: (dr, dc, dist_mult)
_NEIGHBOURS: tuple[tuple[int, int, float], ...] = (
    (-1, 0, 1.0),
    (1, 0, 1.0),
    (0, -1, 1.0),
    (0, 1, 1.0),
    (-1, -1, 1.4142135),
    (-1, 1, 1.4142135),
    (1, -1, 1.4142135),
    (1, 1, 1.4142135),
)


def load_sim_config(path: str | Path = "configs/sim.yaml") -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _shift(t: torch.Tensor, dr: int, dc: int, fill: float = 0.0) -> torch.Tensor:
    """Shift `[B, H, W]` without wrap-around: out[:, r, c] = t[:, r - dr, c - dc]."""
    padded = F.pad(t, (1, 1, 1, 1), mode="constant", value=fill)
    _, h, w = t.shape
    r0 = 1 - dr
    c0 = 1 - dc
    return padded[:, r0 : r0 + h, c0 : c0 + w]


def make_fractal_terrain(
    batch_size: int,
    h: int,
    w: int,
    base_elev: float,
    elev_range: float,
    octaves: int,
    persistence: float,
    generator: torch.Generator,
    device: torch.device,
) -> torch.Tensor:
    """Generate smooth fractal elevation rasters `[B, H, W]` using bilinear upsampling."""
    acc = torch.zeros((batch_size, 1, h, w), device=device, dtype=torch.float32)
    amp = 1.0
    total = 0.0
    for i in range(octaves):
        freq = max(2, 2 ** (i + 1))
        noise = torch.randn((batch_size, 1, freq, freq), generator=generator, device=device)
        up = F.interpolate(noise, size=(h, w), mode="bilinear", align_corners=False)
        acc = acc + amp * up
        total += amp
        amp *= persistence
    acc = acc / max(total, 1e-6)
    flat = acc.view(batch_size, -1)
    lo = flat.min(dim=1, keepdim=True).values.view(batch_size, 1, 1, 1)
    hi = flat.max(dim=1, keepdim=True).values.view(batch_size, 1, 1, 1)
    norm = (acc - lo) / (hi - lo).clamp_min(1e-6)
    return (base_elev + elev_range * norm).squeeze(1)


@dataclass
class SimBatchState:
    """Batched state tensors `[B, 64, 64]`."""

    state: torch.Tensor  # int64
    burn_age: torch.Tensor  # int64
    elevation: torch.Tensor  # float32 (m)
    fuel_density: torch.Tensor  # float32 [0, 1]
    fuel_moisture: torch.Tensor  # float32 fraction
    wind_speed: torch.Tensor  # float32 (m/s)
    wind_dir_from: torch.Tensor  # float32 degrees CW from N (FROM)
    suppression_timer: torch.Tensor  # int64 remaining steps
    spread_multiplier: torch.Tensor | None = None  # optional per-member [B], [B,1,1], or [B,H,W]


class FireSim:
    """Config-driven vectorised PyTorch cellular-automaton wildfire simulator."""

    def __init__(self, cfg: dict[str, Any] | None = None, device: str = "cpu") -> None:
        self.cfg = cfg or load_sim_config()
        self.device = torch.device(device)
        g = self.cfg["grid"]
        p = self.cfg["physics"]
        self.h = int(g["height"])
        self.w = int(g["width"])
        self.cell_size_m = float(g["cell_size_m"])
        self.dt_min = float(g["dt_minutes"])
        self.base_r0 = float(p["base_r0_m_per_min"])
        self.wind_coeff = float(p["wind_coeff"])
        self.wind_exp = float(p["wind_speed_exponent"])
        self.slope_coeff = float(p["slope_coeff"])
        self.slope_min = float(p["slope_clamp_min"])
        self.slope_max = float(p["slope_clamp_max"])
        self.m_ext = float(p["moisture_extinction_default"])
        self.m_pow = float(p["moisture_damping_power"])
        self.burn_dur = int(p["default_burn_duration_steps"])
        self.supp_mult = float(p["suppression_multiplier"])

    def compute_ignition_probs(self, batch: SimBatchState) -> torch.Tensor:
        """Compute per-cell next-step ignition probability `[B, H, W]`."""
        burning = (batch.state == BURNING).float()
        eligible = (batch.state == UNBURNED) & (batch.fuel_density > 0.01)

        # Base rate damped to zero at moisture of extinction
        m_ratio = (batch.fuel_moisture / max(self.m_ext, 1e-4)).clamp(0.0, 1.5)
        moisture_damp = (1.0 - m_ratio.pow(self.m_pow)).clamp_min(0.0)
        r0 = self.base_r0 * (0.4 + 0.6 * batch.fuel_density.clamp(0.0, 1.0)) * moisture_damp
        if batch.spread_multiplier is not None:
            sm = batch.spread_multiplier.to(device=r0.device, dtype=r0.dtype)
            if sm.ndim == 1:
                sm = sm.view(-1, 1, 1)
            r0 = r0 * sm.clamp_min(0.0)

        # Wind vector pointing TOWARDS in grid coords (y_m = r * 100: +r = north, +c = east)
        to_rad = torch.deg2rad((batch.wind_dir_from + 180.0) % 360.0)
        w_c = batch.wind_speed * torch.sin(to_rad)
        w_r = batch.wind_speed * torch.cos(to_rad)
        w_spd = batch.wind_speed.clamp_min(1e-4)

        no_ignite = torch.ones_like(burning)
        for dr, dc, dist_mult in _NEIGHBOURS:
            src_burn = _shift(burning, dr, dc, 0.0)
            src_elev = _shift(batch.elevation, dr, dc, 0.0)
            src_wr = _shift(w_r, dr, dc, 0.0)
            src_wc = _shift(w_c, dr, dc, 0.0)
            src_spd = _shift(w_spd, dr, dc, 0.0)

            ur = dr / dist_mult
            uc = dc / dist_mult
            cos_theta = (src_wr * ur + src_wc * uc) / src_spd.clamp_min(1e-4)
            phi_wind = self.wind_coeff * (src_spd.pow(self.wind_exp)) * cos_theta.clamp(-0.5, 1.0)

            dist_m = self.cell_size_m * dist_mult
            slope = ((batch.elevation - src_elev) / dist_m).clamp(self.slope_min, self.slope_max)
            phi_slope = self.slope_coeff * slope

            r_dir = r0 * (1.0 + phi_wind + phi_slope).clamp_min(0.0)
            p_ij = (1.0 - torch.exp(-r_dir * self.dt_min / dist_m)).clamp(0.0, 0.98) * src_burn
            no_ignite = no_ignite * (1.0 - p_ij)

        probs = torch.where(eligible, 1.0 - no_ignite, torch.zeros_like(no_ignite))
        # Apply active suppression multiplier
        supp_mask = batch.suppression_timer > 0
        probs = torch.where(supp_mask, probs * self.supp_mult, probs)
        return probs.clamp(0.0, 1.0)

    def step(
        self, batch: SimBatchState, generator: torch.Generator
    ) -> tuple[SimBatchState, torch.Tensor]:
        """Advance batched state by 10 minutes. Returns (next_batch, probs)."""
        probs = self.compute_ignition_probs(batch)
        draws = torch.rand(probs.shape, generator=generator, device=self.device, dtype=probs.dtype)
        ignite = (batch.state == UNBURNED) & (draws < probs)

        next_state = batch.state.clone()
        next_age = batch.burn_age.clone()
        next_supp = (batch.suppression_timer - 1).clamp_min(0)

        was_burning = batch.state == BURNING
        next_age[was_burning] += 1
        exhausted = was_burning & (next_age >= self.burn_dur)
        next_state[exhausted] = BURNED
        next_state[ignite] = BURNING
        next_age[ignite] = 0

        return (
            SimBatchState(
                state=next_state,
                burn_age=next_age,
                elevation=batch.elevation,
                fuel_density=batch.fuel_density,
                fuel_moisture=batch.fuel_moisture,
                wind_speed=batch.wind_speed,
                wind_dir_from=batch.wind_dir_from,
                suppression_timer=next_supp,
                spread_multiplier=batch.spread_multiplier,
            ),
            probs,
        )

    def step_batched(
        self,
        batch: SimBatchState,
        generator: torch.Generator,
        spread_multiplier: torch.Tensor | None = None,
    ) -> tuple[SimBatchState, torch.Tensor]:
        """Advance an ``[N, 64, 64]`` ensemble batch with optional per-member multipliers."""
        if spread_multiplier is not None:
            batch = SimBatchState(
                state=batch.state,
                burn_age=batch.burn_age,
                elevation=batch.elevation,
                fuel_density=batch.fuel_density,
                fuel_moisture=batch.fuel_moisture,
                wind_speed=batch.wind_speed,
                wind_dir_from=batch.wind_dir_from,
                suppression_timer=batch.suppression_timer,
                spread_multiplier=spread_multiplier,
            )
        return self.step(batch, generator)

    def random_batch(self, batch_size: int, seed: int) -> SimBatchState:
        """Create a seeded random synthetic batch `[B, 64, 64]` with varied conditions."""
        gen = torch.Generator(device=self.device).manual_seed(seed)
        t_cfg = self.cfg["terrain"]
        elev = make_fractal_terrain(
            batch_size,
            self.h,
            self.w,
            float(t_cfg["base_elevation_m"]),
            float(t_cfg["elevation_range_m"]),
            int(t_cfg["fractal_octaves"]),
            float(t_cfg["fractal_persistence"]),
            gen,
            self.device,
        )
        fuel = 0.35 + 0.65 * torch.rand(
            (batch_size, self.h, self.w), generator=gen, device=self.device
        )
        moisture = (
            (0.05 + 0.22 * torch.rand((batch_size, 1, 1), generator=gen, device=self.device))
            .expand(batch_size, self.h, self.w)
            .clone()
        )
        w_spd = (
            (1.5 + 10.5 * torch.rand((batch_size, 1, 1), generator=gen, device=self.device))
            .expand(batch_size, self.h, self.w)
            .clone()
        )
        w_dir = (
            (360.0 * torch.rand((batch_size, 1, 1), generator=gen, device=self.device))
            .expand(batch_size, self.h, self.w)
            .clone()
        )

        state = torch.full(
            (batch_size, self.h, self.w), UNBURNED, dtype=torch.long, device=self.device
        )
        ir = torch.randint(16, self.h - 16, (batch_size,), generator=gen, device=self.device)
        ic = torch.randint(16, self.w - 16, (batch_size,), generator=gen, device=self.device)
        for b in range(batch_size):
            r, c = int(ir[b].item()), int(ic[b].item())
            state[b, r : r + 2, c : c + 2] = BURNING

        return SimBatchState(
            state=state,
            burn_age=torch.zeros_like(state),
            elevation=elev,
            fuel_density=fuel,
            fuel_moisture=moisture,
            wind_speed=w_spd,
            wind_dir_from=w_dir,
            suppression_timer=torch.zeros_like(state),
        )
