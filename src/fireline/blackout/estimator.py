"""Phase 3: Tempered ensemble particle filter over batched FireSim (`[N, 64, 64]`).

Always reads observations exclusively through ``visible_packets(stream, checkpoint)``
and replays from step 0 to ``checkpoint``, applying each visible packet at its
``event_step``. Logs Effective Sample Size (ESS) at every step.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from fireline.blackout.packets import (
    PacketStream,
    ThermalPacket,
    WeatherPacket,
    cell_id_to_rc,
    visible_packets,
)
from fireline.blackout.reliability import SourceStats, default_equal_reliability, summarize_flags
from fireline.simulation.engine import (
    BURNED,
    BURNING,
    NONFUEL,
    UNBURNED,
    FireSim,
    SimBatchState,
)


@dataclass
class EnsembleEstimate:
    """Weighted particle-filter state at a checkpoint."""

    scenario_id: str
    checkpoint: int
    n_members: int
    batch: SimBatchState
    weights: torch.Tensor  # [N], sums to 1
    ess_log: list[dict[str, float]]  # per-step ESS and resampling flag
    observed_count: np.ndarray  # [64, 64] count of valid visible thermal obs
    last_seen_step: np.ndarray  # [64, 64] most recent event_step (-1 if never)
    flag_summary: dict[str, Any]
    packet_ids_used: list[str]
    source_stats: dict[str, SourceStats]
    variant: str = "A4"


def _systematic_resample(weights: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Systematic resampling returning ancestor indices `[N]`."""
    n = weights.shape[0]
    cdf = torch.cumsum(weights, dim=0)
    cdf[-1] = 1.0
    u0 = torch.rand(1, generator=gen, device=weights.device).item() / n
    positions = u0 + torch.arange(n, device=weights.device, dtype=weights.dtype) / n
    return torch.searchsorted(cdf, positions).clamp(0, n - 1)


def _wind_estimate_at_step(
    weather: list[WeatherPacket],
    step: int,
    fallback_ws: float,
    fallback_wd: float,
) -> tuple[float, float]:
    recent = [p for p in weather if p.event_step <= step and p.has_valid_wind]
    if not recent:
        return fallback_ws, fallback_wd
    # Prefer packets closest in event_step
    latest_ev = max(p.event_step for p in recent)
    window = [p for p in recent if p.event_step >= latest_ev - 6]
    ws = float(np.median([p.wind_speed_mps for p in window if p.wind_speed_mps is not None]))
    wds = [p.wind_from_deg for p in window if p.wind_from_deg is not None]
    rad = np.deg2rad(wds)
    wd = float(np.rad2deg(np.arctan2(np.mean(np.sin(rad)), np.mean(np.cos(rad)))) % 360.0)
    return ws, wd


def _init_ensemble_batch(
    n_members: int,
    terrain: dict[str, Any],
    ignition_cell: str,
    init_ws: float,
    init_wd: float,
    gen: torch.Generator,
    device: torch.device,
) -> tuple[SimBatchState, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Initialize `[N, 64, 64]` particles with parameter spread around terrain/weather priors."""
    ir, ic = cell_id_to_rc(ignition_cell)
    elev = (
        torch.from_numpy(terrain["elevation_m"])
        .to(device)
        .unsqueeze(0)
        .expand(n_members, -1, -1)
        .clone()
    )
    fuel = (
        torch.from_numpy(terrain["fuel_density"])
        .to(device)
        .unsqueeze(0)
        .expand(n_members, -1, -1)
        .clone()
    )
    base_moist = (
        torch.from_numpy(terrain["fuel_moisture"])
        .to(device)
        .unsqueeze(0)
        .expand(n_members, -1, -1)
        .clone()
    )
    burnable = (
        torch.from_numpy(terrain["burnable"]).to(device).unsqueeze(0).expand(n_members, -1, -1)
    )

    state = torch.full((n_members, 64, 64), UNBURNED, dtype=torch.long, device=device)
    state[~burnable] = NONFUEL
    state[:, ir, ic] = BURNING

    # Per-member parameter diversity
    spread_mult = (0.70 + 0.60 * torch.rand(n_members, generator=gen, device=device)).clamp(
        0.4, 1.8
    )
    moist_scale = 0.85 + 0.30 * torch.rand((n_members, 1, 1), generator=gen, device=device)
    fuel_moisture = (base_moist * moist_scale).clamp(0.03, 0.45)
    ws_jitter = torch.randn((n_members, 1, 1), generator=gen, device=device) * 1.2
    wd_jitter = torch.randn((n_members, 1, 1), generator=gen, device=device) * 12.0
    wind_speed = (init_ws + ws_jitter).clamp(0.5, 25.0).expand(n_members, 64, 64).clone()
    wind_dir = ((init_wd + wd_jitter) % 360.0).expand(n_members, 64, 64).clone()

    batch = SimBatchState(
        state=state,
        burn_age=torch.zeros_like(state),
        elevation=elev,
        fuel_density=fuel,
        fuel_moisture=fuel_moisture,
        wind_speed=wind_speed,
        wind_dir_from=wind_dir,
        suppression_timer=torch.zeros_like(state),
        spread_multiplier=spread_mult,
    )
    return batch, spread_mult, ws_jitter, wd_jitter


def run_ensemble_estimator(
    *,
    sim: FireSim,
    stream: PacketStream,
    terrain: dict[str, Any],
    checkpoint: int,
    ignition_cell: str = "C2015",
    n_members: int = 128,
    source_stats: dict[str, SourceStats] | None = None,
    use_observations: bool = True,
    temper: float = 0.08,
    neg_weight: float = 0.25,
    thermal_threshold: float = 0.5,
    seed: int = 42,
    variant: str = "A4",
) -> EnsembleEstimate:
    """Replay from step 0 to ``checkpoint`` using ONLY ``visible_packets(stream, checkpoint)``."""
    vis_t, vis_w = visible_packets(stream, checkpoint)
    flag_summary = summarize_flags(vis_t)
    packet_ids_used = [p.packet_id for p in vis_t] + [p.packet_id for p in vis_w]

    if source_stats is None:
        source_stats = default_equal_reliability()
    stats_fallback = SourceStats(
        "DEFAULT", false_alarm_rate=0.12, miss_rate=0.18, n_obs=0, flagged_count=0
    )

    # Group valid thermal packets by event_step (ignore packets beyond checkpoint)
    by_step: dict[int, list[ThermalPacket]] = {}
    observed_count = np.zeros((64, 64), dtype=np.int32)
    last_seen_step = np.full((64, 64), -1, dtype=np.int32)
    for p in vis_t:
        if p.event_step <= checkpoint and p.is_valid_value and p.thermal_value is not None:
            by_step.setdefault(p.event_step, []).append(p)
            observed_count[p.row, p.col] += 1
            if p.event_step > last_seen_step[p.row, p.col]:
                last_seen_step[p.row, p.col] = p.event_step

    gen = torch.Generator(device=sim.device).manual_seed(seed)
    init_ws, init_wd = _wind_estimate_at_step(vis_w, 0, fallback_ws=6.0, fallback_wd=90.0)
    batch, spread_mult, ws_bias, wd_bias = _init_ensemble_batch(
        n_members=n_members,
        terrain=terrain,
        ignition_cell=ignition_cell,
        init_ws=init_ws,
        init_wd=init_wd,
        gen=gen,
        device=sim.device,
    )
    burnable_mask = torch.from_numpy(terrain["burnable"]).to(sim.device)
    weights = torch.full((n_members,), 1.0 / n_members, dtype=torch.float32, device=sim.device)
    ess_log: list[dict[str, float]] = []

    for step in range(checkpoint + 1):
        # Update wind from causal visible weather packets
        ws, wd = _wind_estimate_at_step(vis_w, step, fallback_ws=init_ws, fallback_wd=init_wd)
        batch.wind_speed = (ws + ws_bias).clamp(0.5, 25.0).expand(n_members, 64, 64).clone()
        batch.wind_dir_from = ((wd + wd_bias) % 360.0).expand(n_members, 64, 64).clone()

        if step > 0:
            batch, _ = sim.step_batched(batch, gen, spread_multiplier=spread_mult)

        step_pkts = by_step.get(step, []) if use_observations else []
        resampled = 0.0
        if step_pkts:
            log_w = torch.log(weights.clamp_min(1e-30))
            log_lik = torch.zeros(n_members, dtype=torch.float32, device=sim.device)
            active_grid = (batch.state == BURNING) | (batch.state == BURNED)
            burning_grid = batch.state == BURNING

            for p in step_pkts:
                st = source_stats.get(p.source_id, stats_fallback)
                fa = max(min(st.false_alarm_rate, 0.90), 0.01)
                miss = max(min(st.miss_rate, 0.90), 0.01)
                obs_pos = (p.thermal_value or 0.0) >= thermal_threshold
                pred_pos = burning_grid[:, p.row, p.col]

                # Recovery: only inject fire adjacent to fire some particles already have,
                # so isolated sensor false positives cannot seed speckle fires across the map.
                if (
                    obs_pos
                    and (p.thermal_value or 0.0) >= 0.70
                    and p.quality_hint >= 0.75
                    and burnable_mask[p.row, p.col]
                ):
                    own = float(active_grid[:, p.row, p.col].float().mean())
                    if own < 0.10:
                        rows = slice(max(0, p.row - 2), p.row + 3)
                        cols = slice(max(0, p.col - 2), p.col + 3)
                        near = float(active_grid[:, rows, cols].flatten(1).any(1).float().mean())
                        if near > 0.25:
                            k_ignite = max(1, n_members // 4)
                            idx_ig = torch.randperm(n_members, generator=gen, device=sim.device)[
                                :k_ignite
                            ]
                            batch.state[idx_ig, p.row, p.col] = BURNING
                            batch.burn_age[idx_ig, p.row, p.col] = 0
                            burning_grid = batch.state == BURNING
                            active_grid = (batch.state == BURNING) | (batch.state == BURNED)
                            pred_pos = burning_grid[:, p.row, p.col]

                # Tempered likelihood prevents single-particle weight collapse on 4,096 cells;
                # neg_weight offsets the ~9:1 negative-to-positive thermal observation ratio.
                obs_w = 1.0 if obs_pos else float(neg_weight)
                scale = temper * obs_w * max(0.25, p.quality_hint)
                if obs_pos:
                    log_hit = float(np.log(1.0 - miss))
                    log_miss = float(np.log(fa))
                else:
                    log_hit = float(np.log(miss))
                    log_miss = float(np.log(1.0 - fa))
                log_lik.add_(torch.where(pred_pos, log_hit, log_miss), alpha=scale)

            log_w = log_w + log_lik
            log_w = log_w - torch.logsumexp(log_w, dim=0)
            weights = torch.exp(log_w)

            ess = float(1.0 / torch.sum(weights * weights).clamp_min(1e-12).item())
            if ess < 0.5 * n_members:
                idx = _systematic_resample(weights, gen)
                m_jitter = torch.randn((n_members, 1, 1), generator=gen, device=sim.device) * 0.008
                sm_jitter = torch.randn(n_members, generator=gen, device=sim.device) * 0.04
                batch = SimBatchState(
                    state=batch.state[idx].clone(),
                    burn_age=batch.burn_age[idx].clone(),
                    elevation=batch.elevation[idx].clone(),
                    fuel_density=batch.fuel_density[idx].clone(),
                    fuel_moisture=(batch.fuel_moisture[idx] + m_jitter).clamp(0.03, 0.45),
                    wind_speed=batch.wind_speed[idx].clone(),
                    wind_dir_from=batch.wind_dir_from[idx].clone(),
                    suppression_timer=batch.suppression_timer[idx].clone(),
                    spread_multiplier=(spread_mult[idx] * (1.0 + sm_jitter)).clamp(0.35, 2.0),
                )
                spread_mult = batch.spread_multiplier
                ws_j = torch.randn((n_members, 1, 1), generator=gen, device=sim.device) * 0.25
                wd_j = torch.randn((n_members, 1, 1), generator=gen, device=sim.device) * 3.0
                ws_bias = ws_bias[idx] + ws_j
                wd_bias = wd_bias[idx] + wd_j
                weights = torch.full(
                    (n_members,), 1.0 / n_members, dtype=torch.float32, device=sim.device
                )
                resampled = 1.0
        else:
            ess = float(1.0 / torch.sum(weights * weights).clamp_min(1e-12).item())

        ess_log.append(
            {
                "step": float(step),
                "ess": round(ess, 2),
                "n_obs": float(len(step_pkts)),
                "resampled": resampled,
            }
        )

    return EnsembleEstimate(
        scenario_id=stream.scenario_id,
        checkpoint=checkpoint,
        n_members=n_members,
        batch=batch,
        weights=weights,
        ess_log=ess_log,
        observed_count=observed_count,
        last_seen_step=last_seen_step,
        flag_summary=flag_summary,
        packet_ids_used=packet_ids_used,
        source_stats=source_stats,
        variant=variant,
    )
