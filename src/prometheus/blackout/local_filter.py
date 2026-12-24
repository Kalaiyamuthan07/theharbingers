"""Local particle filter for the hidden fire state (variant A6).

A global filter keeps or drops whole simulated fires, so with hundreds of readings per step a few
members win everywhere and diversity collapses. Here every map tile weighs and resamples members
using nearby readings only. Members that survive keep their slot, so neighbouring tiles mostly share
ancestors and the stitched fires stay coherent. Wind error and spread rate are resampled with the
state, which lets them differ across the map.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from prometheus.blackout.estimator import (
    EnsembleEstimate,
    _init_ensemble_batch,
    _recover_missed_fire,
    estimate_wind,
)
from prometheus.blackout.packets import PacketStream, ThermalPacket, visible_packets
from prometheus.blackout.reliability import summarize_flags
from prometheus.blackout.sensors import SensorModel, reading_log_likelihood, source_offset
from prometheus.simulation.engine import BURNED, BURNING, SUPPRESSED, FireSim

GRID = 64


def _local_ancestors(log_w: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Systematic resampling per tile ``[N, T]`` where surviving members keep their own slot."""
    n, tiles = log_w.shape
    cdf = torch.cumsum(torch.softmax(log_w, dim=0), dim=0)
    cdf[-1] = 1.0
    # One shared offset for all tiles keeps ancestor choices alike in tiles with alike weights.
    u = (torch.rand(1, generator=gen) + torch.arange(n)) / n
    picks = torch.searchsorted(cdf.T.contiguous(), u.expand(tiles, n).contiguous())
    picks = picks.clamp(0, n - 1)
    counts = torch.zeros((tiles, n), dtype=torch.long).scatter_add_(
        1, picks, torch.ones_like(picks)
    )
    out = torch.arange(n).expand(tiles, n).clone()
    for t in range(tiles):
        empty = torch.nonzero(counts[t] == 0).flatten()
        surplus = torch.repeat_interleave(torch.arange(n), (counts[t] - 1).clamp_min(0))
        out[t, empty] = surplus
    return out.T


def run_local_filter(
    *,
    sim: FireSim,
    stream: PacketStream,
    terrain: dict[str, Any],
    checkpoint: int,
    sensor_model: SensorModel,
    ignition_cell: str = "C2015",
    n_members: int = 256,
    seed: int = 42,
    temper: float = 0.5,
    radius: float = 4.0,
    tile: int = 4,
    ess_fraction: float = 0.5,
    recovery: bool = False,
    interventions: dict[int, list[tuple[int, int]]] | None = None,
    trusted: dict[str, tuple[float, float]] | None = None,
    variant: str = "A6",
) -> EnsembleEstimate:
    """Replay from step 0 to ``checkpoint`` using only packets that had arrived by then."""
    vis_t, vis_w = visible_packets(stream, checkpoint)
    by_step: dict[int, list[ThermalPacket]] = {}
    observed_count = np.zeros((GRID, GRID), dtype=np.int32)
    last_seen = np.full((GRID, GRID), -1, dtype=np.int32)
    for p in vis_t:
        if p.event_step <= checkpoint and p.is_valid_value and p.thermal_value is not None:
            by_step.setdefault(p.event_step, []).append(p)
            observed_count[p.row, p.col] += 1
            last_seen[p.row, p.col] = max(last_seen[p.row, p.col], p.event_step)
    usable = [p for pkts in by_step.values() for p in pkts]

    gen = torch.Generator().manual_seed(seed)
    ws0, wd0 = estimate_wind(vis_w, 0, 6.0, 90.0)
    batch, mult, ws_err, wd_err = _init_ensemble_batch(
        n_members, terrain, ignition_cell, ws0, wd0, gen, sim.device
    )
    shape = (n_members, GRID, GRID)
    batch.spread_multiplier = mult.view(-1, 1, 1).expand(shape).clone()
    ws_err, wd_err = ws_err.expand(shape).clone(), wd_err.expand(shape).clone()
    burnable = torch.from_numpy(terrain["burnable"])

    per_side = GRID // tile
    centre = torch.arange(per_side, dtype=torch.float32) * tile + (tile - 1) / 2
    tile_rc = torch.cartesian_prod(centre, centre)
    log_w = torch.zeros((n_members, per_side * per_side))

    def to_cells(x: torch.Tensor) -> torch.Tensor:
        """Expand ``[N, tiles]`` to ``[N, 64, 64]``."""
        grid = x.view(-1, per_side, per_side)
        return grid.repeat_interleave(tile, dim=1).repeat_interleave(tile, dim=2)

    ess_log: list[dict[str, float]] = []
    offsets: dict[str, float] = {}  # latest reading offset per source
    for step in range(checkpoint + 1):
        # Crews know which burning cells they put out (keyed by the step they acted in).
        for row, col in (interventions or {}).get(step - 1, []):
            batch.state[:, row, col] = SUPPRESSED
        ws, wd = estimate_wind(vis_w, step, ws0, wd0)
        batch.wind_speed = (ws + ws_err).clamp(0.5, 25.0)
        batch.wind_dir_from = (wd + wd_err) % 360.0
        if step > 0:
            batch, _ = sim.step(batch, gen)

        packets = by_step.get(step, [])
        if packets:
            if recovery:
                _recover_missed_fire(batch, packets, burnable, 0.5, gen)
            burning = batch.state == BURNING
            out = (batch.state == BURNED) | (batch.state == SUPPRESSED)
            p_affected = (to_cells(torch.softmax(log_w, 0)) * (burning | out)).sum(0).numpy()
            offsets |= {
                sid: source_offset(usable, sid, step, p_affected, sensor_model.clear_median)
                for sid in {p.source_id for p in packets} - set(trusted or {})
            }
            ll = reading_log_likelihood(
                sensor_model, burning.long() + 2 * out.long(), packets, offsets, trusted
            )
            rc = torch.tensor([[p.row, p.col] for p in packets], dtype=torch.float32)
            influence = torch.exp(-torch.cdist(rc, tile_rc).square() / (2 * radius**2))
            log_w += temper * (ll @ influence)

        weights = torch.softmax(log_w, dim=0)
        ess = 1.0 / weights.square().sum(0)
        poor = ess < ess_fraction * n_members
        if bool(poor.any()):
            anc = torch.arange(n_members)[:, None].expand_as(log_w).clone()
            anc[:, poor] = _local_ancestors(log_w[:, poor], gen)
            idx = to_cells(anc)
            log_w[:, poor] = 0.0
            batch.state = batch.state.gather(0, idx)
            batch.burn_age = batch.burn_age.gather(0, idx)

            def noise(scale: float) -> torch.Tensor:
                per_member = torch.randn((n_members, 1, 1), generator=gen)
                return per_member * scale * to_cells(poor[None].float())

            batch.spread_multiplier = (
                batch.spread_multiplier.gather(0, idx) * (1.0 + noise(0.04))
            ).clamp(0.35, 2.0)
            ws_err = ws_err.gather(0, idx) + noise(0.25)
            wd_err = wd_err.gather(0, idx) + noise(3.0)
        ess_log.append(
            {
                "step": float(step),
                "ess": round(float(ess.mean()), 2),
                "n_obs": float(len(packets)),
                "resampled": round(float(poor.float().mean()), 3),
            }
        )

    return EnsembleEstimate(
        scenario_id=stream.scenario_id,
        checkpoint=checkpoint,
        n_members=n_members,
        batch=batch,
        weights=torch.full((n_members,), 1.0 / n_members),
        ess_log=ess_log,
        observed_count=observed_count,
        last_seen_step=last_seen,
        flag_summary=summarize_flags(vis_t),
        packet_ids_used=[p.packet_id for p in vis_t] + [p.packet_id for p in vis_w],
        source_stats={},
        variant=variant,
        source_offsets=offsets,
        cell_weights=to_cells(torch.softmax(log_w, dim=0)),
    )
