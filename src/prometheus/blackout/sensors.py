"""Heat-sensor model: reading densities per fire state and label-free source fault tracking."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from prometheus.blackout.packets import PacketStream, ThermalPacket

UNAFFECTED, ACTIVE, BURNED_OUT = 0, 1, 2
N_BINS = 10
FAULT_WINDOW = 3
MIN_CLEAR_READINGS = 10


@dataclass(frozen=True)
class SensorModel:
    """``log_density[state, bin]`` of a reading, plus the normal reading on unburned ground."""

    log_density: np.ndarray
    clear_median: float

    def bins(self, values: np.ndarray) -> np.ndarray:
        return np.clip((values * N_BINS).astype(np.int64), 0, N_BINS - 1)


def _known_state(
    p: ThermalPacket, truth: dict[int, dict[str, np.ndarray]], cutoffs: tuple[int, ...]
) -> int | None:
    """Fire state when the reading was taken, where labels at the fit cutoffs settle it.

    Ground unaffected at a cutoff was unaffected before it; ground burned out at a cutoff stays so.
    """
    for c in sorted(cutoffs):
        affected = truth[c]["affected_now"][p.row, p.col] > 0.5
        active = truth[c]["burning_now"][p.row, p.col] > 0.5
        if p.event_step == c:
            return ACTIVE if active else (BURNED_OUT if affected else UNAFFECTED)
        if not affected and p.event_step < c:
            return UNAFFECTED
        if affected and not active and p.event_step > c:
            return BURNED_OUT
    return None


def fit_sensor_model(
    stream: PacketStream,
    truth: dict[int, dict[str, np.ndarray]],
    cutoffs: tuple[int, ...] = (18, 30, 42),
) -> SensorModel:
    """Fit reading densities from packets measured no later than the last fit cutoff."""
    values: dict[int, list[float]] = {UNAFFECTED: [], ACTIVE: [], BURNED_OUT: []}
    labelled = []
    for p in stream.thermal:
        if p.is_valid_value and p.available_step <= max(cutoffs) and p.thermal_value is not None:
            state = _known_state(p, truth, cutoffs)
            if state is not None:
                labelled.append((p, state))
    clear_median = float(np.median([p.thermal_value for p, s in labelled if s == UNAFFECTED]))
    offsets = _offsets(
        [p for p, _ in labelled],
        np.array([s == UNAFFECTED for _, s in labelled]),
        clear_median,
    )
    for p, state in labelled:
        values[state].append(float(p.thermal_value or 0.0) - offsets.get(_key(p), 0.0))
    log_density = np.zeros((3, N_BINS), dtype=np.float32)
    for state, vals in values.items():
        counts = np.histogram(np.clip(vals, 0.0, 0.999), bins=np.linspace(0, 1, N_BINS + 1))[0]
        log_density[state] = np.log((counts + 1.0) / (counts.sum() + N_BINS))
    return SensorModel(log_density=log_density, clear_median=clear_median)


def _key(p: ThermalPacket) -> tuple[str, int]:
    return p.source_id, p.event_step


def _offsets(
    packets: list[ThermalPacket], is_clear: np.ndarray, clear_median: float
) -> dict[tuple[str, int], float]:
    by_source: dict[str, list[tuple[int, float]]] = {}
    for p, clear in zip(packets, is_clear):
        if clear and p.thermal_value is not None:
            by_source.setdefault(p.source_id, []).append((p.event_step, p.thermal_value))
    out: dict[tuple[str, int], float] = {}
    for key in {_key(p) for p in packets}:
        source, step = key
        near = [v for s, v in by_source.get(source, []) if abs(s - step) <= FAULT_WINDOW]
        if len(near) >= MIN_CLEAR_READINGS:
            shrink = len(near) / (len(near) + MIN_CLEAR_READINGS)
            out[key] = shrink * (float(np.median(near)) - clear_median)
    return out


def source_offset(
    packets: list[ThermalPacket],
    source_id: str,
    step: int,
    p_affected: np.ndarray,
    clear_median: float,
    max_affected: float = 0.05,
) -> float:
    """How far a source currently reads from normal, using ground the estimate calls clear.

    Needs no labels, so it works on BLIND scenarios. ``packets`` must already be availability gated.
    """
    near = [
        p.thermal_value
        for p in packets
        if p.source_id == source_id
        and p.thermal_value is not None
        and abs(p.event_step - step) <= FAULT_WINDOW
        and p_affected[p.row, p.col] <= max_affected
    ]
    if len(near) < MIN_CLEAR_READINGS:
        return 0.0
    shrink = len(near) / (len(near) + MIN_CLEAR_READINGS)
    return shrink * (float(np.median(near)) - clear_median)


def reading_log_likelihood(
    model: SensorModel,
    member_state: torch.Tensor,
    packets: list[ThermalPacket],
    offsets: dict[str, float],
    trusted: dict[str, tuple[float, float]] | None = None,
) -> torch.Tensor:
    """``[N, P]`` log-likelihood; ``member_state`` holds 0 clear, 1 burning, 2 burned out.

    ``trusted`` gives ``(false_alarm, miss)`` rates for sources that report fire or no fire, such as
    operator-confirmed field reports, instead of a heat reading.
    """
    dev = member_state.device
    rows = torch.tensor([p.row for p in packets], device=dev)
    cols = torch.tensor([p.col for p in packets], device=dev)
    vals = np.array([(p.thermal_value or 0.0) - offsets.get(p.source_id, 0.0) for p in packets])
    bins = torch.from_numpy(model.bins(np.clip(vals, 0.0, 0.999))).to(dev)
    table = torch.from_numpy(model.log_density).to(dev)
    states = member_state[:, rows, cols]
    ll = table[states, bins]
    for j, p in enumerate(packets):
        if trusted and p.source_id in trusted:
            false_alarm, miss = trusted[p.source_id]
            saw_fire = (p.thermal_value or 0.0) >= 0.5
            if_fire = 1.0 - miss if saw_fire else miss
            if_clear = false_alarm if saw_fire else 1.0 - false_alarm
            burning = states[:, j] == ACTIVE
            ll[:, j] = torch.where(burning, float(np.log(if_fire)), float(np.log(if_clear)))
    return ll
