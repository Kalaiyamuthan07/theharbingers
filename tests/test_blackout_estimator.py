"""Phase 3 tests: Blackout estimator, forecast identities, ESS log, and no-leakage."""

from __future__ import annotations

import numpy as np
import pytest

from prometheus.blackout.estimator import run_ensemble_estimator
from prometheus.blackout.forecast import generate_forecast
from prometheus.blackout.packets import (
    DEFAULT_RAW_DIR,
    PacketStream,
    ThermalPacket,
    load_packet_stream,
    load_terrain,
)
from prometheus.simulation.engine import FireSim, load_sim_config

pytestmark = pytest.mark.skipif(
    not (DEFAULT_RAW_DIR / "thermal_packets.csv").exists(),
    reason="Organiser data/01_raw/ not present",
)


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


def test_isolated_false_positive_does_not_ignite_far_cell() -> None:
    """Task 1 regression: an isolated confident report far from fire must ignite nothing."""
    from prometheus.blackout.packets import rc_to_cell_id

    sim = FireSim(load_sim_config("configs/cal01_fit.yaml"), device="cpu")
    terr = load_terrain(DEFAULT_RAW_DIR)
    far_r, far_c = 4, 4
    fp = ThermalPacket(
        packet_id="ISOLATED-FP",
        scenario_id="TEST",
        source_id="DRONE_B",
        cell_id=rc_to_cell_id(far_r, far_c),
        row=far_r,
        col=far_c,
        event_step=1,
        available_step=1,
        thermal_value=0.98,
        quality_hint=0.99,
        raw_unit="fraction",
        flags=(),
    )
    stream = PacketStream(scenario_id="TEST", thermal=(fp,), weather=(), duplicates_removed={})
    est = run_ensemble_estimator(
        sim=sim, stream=stream, terrain=terr, checkpoint=2, n_members=32, seed=42
    )
    fc = generate_forecast(sim, est, seed=100, prob_floor=0.0)
    assert float(fc.p_affected_now[far_r, far_c]) == 0.0


def test_cal01_fit_affected_iou_at_least_065() -> None:
    """Regression gate: affected IoU on CAL01 fit cutoffs (18, 30, 42) must stay >= 0.65."""
    from prometheus.blackout.packets import load_calibration_truth
    from prometheus.blackout.reliability import default_equal_reliability

    sim = FireSim(load_sim_config("configs/cal01_fit.yaml"), device="cpu")
    terr = load_terrain(DEFAULT_RAW_DIR)
    truth = load_calibration_truth(DEFAULT_RAW_DIR, "CAL01")
    stream = load_packet_stream("CAL01", DEFAULT_RAW_DIR)
    eq = default_equal_reliability()

    ious = []
    for ck in (18, 30, 42):
        est = run_ensemble_estimator(
            sim=sim,
            stream=stream,
            terrain=terr,
            checkpoint=ck,
            n_members=96,
            source_stats=eq,
            seed=42,
            variant="A3",
        )
        fc = generate_forecast(sim, est, seed=1042)
        pred = (fc.p_affected_now >= 0.5).astype(np.float32)
        y = truth[ck]["affected_now"]
        inter = float((pred * y).sum())
        union = float(((pred + y) > 0).sum())
        ious.append(inter / max(union, 1.0))
    assert float(np.mean(ious)) >= 0.65, f"Expected fit IoU >= 0.65, got {np.mean(ious):.4f}"


def test_probability_floor_preserves_identities_and_bounds() -> None:
    """Task 2 regression: floor keeps probs strictly inside [eps, 1-eps] and identities intact."""
    sim = FireSim(load_sim_config("configs/cal01_fit.yaml"), device="cpu")
    terr = load_terrain(DEFAULT_RAW_DIR)
    stream = load_packet_stream("CAL01", DEFAULT_RAW_DIR)
    est = run_ensemble_estimator(
        sim=sim, stream=stream, terrain=terr, checkpoint=18, n_members=24, seed=42
    )
    eps = 0.01
    fc = generate_forecast(sim, est, seed=100, prob_floor=eps)
    assert fc.verify_identities()
    assert float(fc.p_affected_now.min()) >= eps - 1e-6
    assert float(fc.p_affected_60.max()) <= 1.0 - eps + 1e-6
    assert float(fc.p_active_now.min()) >= eps - 1e-6


def test_pr_auc_numpy_constant_prediction_equals_base_rate() -> None:
    from prometheus.blackout.evaluate import _pr_auc_numpy

    y = np.zeros(100, dtype=np.float32)
    y[40:50] = 1.0  # middle block so row-major order would bias naive PR-AUC
    const = np.full_like(y, 0.1)
    assert np.isclose(_pr_auc_numpy(const, y), 0.10, atol=1e-6)
