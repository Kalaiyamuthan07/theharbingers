"""Phase 3 tests: Blackout estimator, forecast identities, ESS log, and no-leakage."""

from __future__ import annotations

import numpy as np

from fireline.blackout.estimator import run_ensemble_estimator
from fireline.blackout.forecast import generate_forecast
from fireline.blackout.packets import (
    DEFAULT_RAW_DIR,
    PacketStream,
    ThermalPacket,
    load_packet_stream,
    load_terrain,
)
from fireline.simulation.engine import FireSim, load_sim_config


def test_forecast_identities_monotonicity_and_ess() -> None:
    sim = FireSim(load_sim_config("configs/cal01_fit.yaml"), device="cpu")
    terr = load_terrain(DEFAULT_RAW_DIR)
    stream = load_packet_stream("CAL01", DEFAULT_RAW_DIR)

    est = run_ensemble_estimator(
        sim=sim,
        stream=stream,
        terrain=terr,
        checkpoint=18,
        n_members=32,
        seed=42,
    )
    assert len(est.ess_log) == 19  # steps 0..18
    assert all(e["ess"] >= 1.0 for e in est.ess_log)

    fc = generate_forecast(sim, est, seed=100)
    assert fc.verify_identities()
    assert np.allclose(fc.p_new_30, fc.p_affected_30 - fc.p_affected_now, atol=1e-5)
    assert np.allclose(fc.p_new_60, fc.p_affected_60 - fc.p_affected_now, atol=1e-5)
    assert np.all(fc.p_affected_now <= fc.p_affected_30 + 1e-5)
    assert np.all(fc.p_affected_30 <= fc.p_affected_60 + 1e-5)

    # Regions with no observations retain non-zero forecast probability where fire spreads
    unobs_mask = fc.observed_count == 0
    assert unobs_mask.any()
    assert float(fc.p_affected_60[unobs_mask].sum()) > 0.0


def test_estimator_output_unchanged_by_future_packets() -> None:
    sim = FireSim(load_sim_config("configs/cal01_fit.yaml"), device="cpu")
    terr = load_terrain(DEFAULT_RAW_DIR)
    stream = load_packet_stream("CAL01", DEFAULT_RAW_DIR)

    est_base = run_ensemble_estimator(
        sim=sim, stream=stream, terrain=terr, checkpoint=18, n_members=24, seed=7
    )
    fc_base = generate_forecast(sim, est_base, seed=55)

    # Inject dramatic fake future packet (event_step=5, available_step=19 > 18)
    fake_future = ThermalPacket(
        packet_id="FAKE-EST-FUTURE",
        scenario_id="CAL01",
        source_id="GROUND_A",
        cell_id="C0100",
        row=1,
        col=36,
        event_step=5,
        available_step=19,
        thermal_value=0.99,
        quality_hint=1.0,
        raw_unit="fraction",
        flags=(),
    )
    aug_stream = PacketStream(
        scenario_id=stream.scenario_id,
        thermal=stream.thermal + (fake_future,),
        weather=stream.weather,
        duplicates_removed=stream.duplicates_removed,
    )
    est_aug = run_ensemble_estimator(
        sim=sim, stream=aug_stream, terrain=terr, checkpoint=18, n_members=24, seed=7
    )
    fc_aug = generate_forecast(sim, est_aug, seed=55)

    assert np.array_equal(fc_base.p_affected_now, fc_aug.p_affected_now)
    assert np.array_equal(fc_base.p_new_60, fc_aug.p_new_60)
    assert fc_base.packet_ids_used == fc_aug.packet_ids_used
