"""Tests for the local particle filter, sensor fault tracking and crew route safety."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
import torch

from prometheus.blackout.local_filter import _local_ancestors, run_local_filter
from prometheus.blackout.packets import (
    DEFAULT_RAW_DIR,
    PacketStream,
    ThermalPacket,
    load_calibration_truth,
    load_packet_stream,
    load_terrain,
)
from prometheus.blackout.sensors import SensorModel, reading_log_likelihood, source_offset
from prometheus.services.dispatch import route_risk
from prometheus.simulation.engine import FireSim, load_sim_config

needs_data = pytest.mark.skipif(
    not (DEFAULT_RAW_DIR / "thermal_packets.csv").exists(),
    reason="Organiser data/01_raw/ not present",
)


def _packet(source: str, step: int, row: int, col: int, value: float) -> ThermalPacket:
    return ThermalPacket(
        packet_id=f"{source}{step}{row}{col}",
        scenario_id="T",
        source_id=source,
        cell_id=f"C{row * 64 + col:04d}",
        row=row,
        col=col,
        event_step=step,
        available_step=step,
        thermal_value=value,
        quality_hint=0.9,
        raw_unit="fraction",
    )


def test_local_ancestors_keep_survivors_in_place_and_drop_bad_members() -> None:
    log_w = torch.zeros((8, 2))
    log_w[3, 0] = -50.0
    anc = _local_ancestors(log_w, torch.Generator().manual_seed(0))
    assert 3 not in anc[:, 0].tolist()
    assert (anc[:, 0] != torch.arange(8)).sum() == 1
    assert torch.equal(anc[:, 1], torch.arange(8))


def test_source_offset_finds_a_hot_source_from_clear_ground_only() -> None:
    clear = np.zeros((64, 64))
    clear[0, :] = 1.0  # row 0 is on fire and must not count as a fault
    packets = [_packet("DRONE_B", 5, 10, c, 0.30) for c in range(40)]
    packets += [_packet("DRONE_B", 5, 0, c, 0.95) for c in range(40)]
    packets += [_packet("DRONE_A", 5, 11, c, 0.15) for c in range(40)]
    assert source_offset(packets, "DRONE_B", 5, clear, 0.15) == pytest.approx(0.12, abs=0.01)
    assert source_offset(packets, "DRONE_A", 5, clear, 0.15) == 0.0
    assert source_offset(packets, "DRONE_B", 30, clear, 0.15) == 0.0


def test_trusted_reports_use_error_rates_not_heat() -> None:
    model = SensorModel(log_density=np.zeros((3, 10), dtype=np.float32), clear_median=0.15)
    states = torch.zeros((2, 64, 64), dtype=torch.long)
    states[1, 4, 4] = 1
    ll = reading_log_likelihood(
        model, states, [_packet("FIELD", 1, 4, 4, 0.95)], {}, {"FIELD": (0.05, 0.05)}
    )
    assert float(ll[1, 0] - ll[0, 0]) == pytest.approx(np.log(0.95 / 0.05), rel=1e-4)


def test_route_risk_uses_the_arrival_time_forecast() -> None:
    active = np.zeros((3, 64, 64), dtype=np.float32)
    path = [(0, c) for c in range(21)]
    active[2, 0, 12] = 0.8  # fire reaches this cell only after an hour
    assert route_risk(path, active, cells_per_step=9.0) < 0.05
    assert route_risk(path, active, cells_per_step=2.0) == pytest.approx(0.8, abs=0.01)
    active[:, 0, 19:] = 1.0  # working next to the target fire is expected
    assert route_risk(path, active, cells_per_step=9.0) < 0.05


@needs_data
def test_local_filter_ignores_future_packets_and_is_deterministic() -> None:
    from prometheus.services.blackout import sensor_model

    sim = FireSim(load_sim_config("configs/cal01_fit.yaml"), device="cpu")
    stream = load_packet_stream("CAL01", DEFAULT_RAW_DIR)
    late = replace(_packet("SAT_A", 5, 1, 36, 0.99), available_step=19)
    tampered = PacketStream("CAL01", stream.thermal + (late,), stream.weather)
    out = [
        run_local_filter(
            sim=sim,
            stream=s,
            terrain=load_terrain(DEFAULT_RAW_DIR),
            checkpoint=18,
            sensor_model=sensor_model(),
            n_members=24,
            seed=7,
        )
        for s in (stream, tampered)
    ]
    assert torch.equal(out[0].batch.state, out[1].batch.state)
    assert out[0].cell_weights is not None and out[1].cell_weights is not None
    assert torch.equal(out[0].cell_weights, out[1].cell_weights)


@needs_data
def test_shipped_forecast_quality_and_live_fault_detection() -> None:
    from prometheus.services.blackout import compute_forecast

    fc = compute_forecast("CAL01", 42, n_members=96)
    truth = load_calibration_truth(DEFAULT_RAW_DIR, "CAL01")[42]
    assert float(np.mean((fc.p_active_now - truth["burning_now"]) ** 2)) < 0.050
    assert fc.source_offsets["DRONE_B"] > 0.06  # reads hot
    assert fc.source_offsets["GROUND_A"] < -0.06  # reads cold
    assert abs(fc.source_offsets["DRONE_A"]) < 0.06
    assert fc.verify_identities()


def test_o4_prefers_likely_fire_over_an_equal_guess() -> None:
    from prometheus.agents.units import AgentUnit
    from prometheus.optimisation.strategies import StrategyContext, make_strategy
    from prometheus.simulation.engine import BURNING, SimBatchState

    sim = FireSim(load_sim_config("configs/cal01_fit.yaml"), device="cpu")
    state = torch.zeros((1, 64, 64), dtype=torch.int64)
    state[0, 32, 28] = state[0, 32, 36] = BURNING
    full = torch.ones((1, 64, 64))
    batch = SimBatchState(
        state=state,
        burn_age=torch.zeros_like(state),
        elevation=full * 1800.0,
        fuel_density=full * 0.6,
        fuel_moisture=full * 0.2,
        wind_speed=full,
        wind_dir_from=full * 0.0,
        suppression_timer=torch.zeros_like(state),
    )
    p = np.zeros((64, 64), dtype=np.float32)
    p[32, 28], p[32, 36] = 0.1, 0.9
    unit = AgentUnit("U1", "crew", 32.0, 32.0, 9.0, 9.0, 8, 1, 3, 3, False, False)
    ctx = StrategyContext(0, sim, batch, [unit], np.zeros((64, 64)), 0.0, 0, p_active=p)
    action = make_strategy("O4").act(ctx)[0]
    assert (action.target_row, action.target_col) == (32, 36)
