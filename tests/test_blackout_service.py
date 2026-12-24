"""Tests for the learned spread kernel, localised weights, scenario wind and field reports."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from prometheus.agents.units import AgentUnit
from prometheus.api import app as api_app
from prometheus.blackout.estimator import _localised_weights
from prometheus.blackout.packets import DEFAULT_RAW_DIR
from prometheus.optimisation.strategies import StrategyContext, make_strategy
from prometheus.services.blackout import (
    FieldReport,
    compute_forecast,
    load_confirmed_reports,
    scenario_wind,
)
from prometheus.services.dispatch import plan_organiser_dispatch, recommend_recon
from prometheus.simulation.engine import BURNING, FireSim, SimBatchState, load_sim_config

needs_data = pytest.mark.skipif(
    not (DEFAULT_RAW_DIR / "thermal_packets.csv").exists(),
    reason="Organiser data/01_raw/ not present",
)


def _uniform_batch(wind_from: float = 180.0, moisture: float = 0.2) -> SimBatchState:
    state = torch.zeros((1, 64, 64), dtype=torch.int64)
    state[0, 32, 32] = BURNING
    full = torch.ones((1, 64, 64))
    return SimBatchState(
        state=state,
        burn_age=torch.zeros_like(state),
        elevation=full * 1800.0,
        fuel_density=full * 0.6,
        fuel_moisture=full * moisture,
        wind_speed=full * 8.0,
        wind_dir_from=full * wind_from,
        suppression_timer=torch.zeros_like(state),
    )


def test_learned_kernel_spreads_downwind_and_only_beside_fire() -> None:
    sim = FireSim(load_sim_config("configs/cal01_fit.yaml"), device="cpu")
    assert sim.kernel is not None
    # Wind FROM the south pushes fire north, and +row is north.
    p = sim.compute_ignition_probs(_uniform_batch(wind_from=180.0))[0]
    assert p[33, 32] > p[31, 32] > 0.0
    assert int((p > 0).sum()) == 8
    dry = sim.compute_ignition_probs(_uniform_batch(moisture=0.1))[0]
    assert dry[33, 32] > p[33, 32]


def test_learned_kernel_respects_edges_nonfuel_and_empty_fire() -> None:
    sim = FireSim(load_sim_config("configs/cal01_fit.yaml"), device="cpu")
    batch = _uniform_batch()
    batch.state[0, 32, 32] = 0
    assert float(sim.compute_ignition_probs(batch).sum()) == 0.0
    batch.state[0, 0, 0] = BURNING
    batch.fuel_density[0, 0, 1] = 0.0
    p = sim.compute_ignition_probs(batch)[0]
    assert p[0, 1] == 0.0
    assert int((p > 0).sum()) == 2


@pytest.mark.parametrize("config", ["configs/cal01_fit.yaml", "configs/sim.yaml"])
def test_spread_potential_matches_simulator_for_a_single_fire(config: str) -> None:
    sim = FireSim(load_sim_config(config), device="cpu")
    batch = _uniform_batch(wind_from=225.0)
    potential = sim.spread_potential(batch)[0]
    assert float(potential[32, 32]) == pytest.approx(
        float(sim.compute_ignition_probs(batch).sum()), rel=1e-4
    )


def test_o4_targets_the_cell_that_would_spread_most() -> None:
    sim = FireSim(load_sim_config("configs/cal01_fit.yaml"), device="cpu")
    batch = _uniform_batch()
    batch.state[0, 32, 40] = BURNING
    batch.fuel_density[0, 31:34, 39:42] = 0.05  # little left to burn around this one
    unit = AgentUnit("U1", "crew", 32.0, 36.0, 9.0, 9.0, 8, 1, 3, 3, False, False)
    ctx = StrategyContext(0, sim, batch, [unit], np.zeros((64, 64)), 180.0, 0)
    action = make_strategy("O4").act(ctx)[0]
    assert (action.target_row, action.target_col) == (32, 32)


def test_localised_weights_act_near_the_observation_only() -> None:
    weights = torch.tensor([0.5, 0.5])
    log_lik = torch.tensor([[0.0], [-3.0]])  # member 0 agrees with a packet at (10, 10)
    w = _localised_weights(weights, [(log_lik, torch.tensor([[10.0, 10.0]]))], 5.0, 1.0)
    assert w is not None
    assert torch.allclose(w.sum(dim=0), torch.ones(64, 64))
    assert float(w[0, 10, 10]) > 0.9
    assert float(w[0, 60, 60]) == pytest.approx(0.5, abs=1e-3)


def test_recon_targets_skip_certain_and_unburnable_cells() -> None:
    unc = np.zeros((64, 64), dtype=np.float32)
    unc[20:25, 20:25] = 0.25
    unc[50:55, 50:55] = 0.25
    burnable = np.ones((64, 64), dtype=bool)
    burnable[45:60, 45:60] = False
    targets = recommend_recon(unc, np.zeros_like(unc), burnable)
    assert len(targets) == 1
    assert targets[0]["target"] == [22, 22]


@needs_data
def test_planner_uses_scenario_wind_not_reference_weather() -> None:
    """Regression: weather.csv stays near 80 degrees while BLIND02 swings to about 320."""
    wind = scenario_wind("BLIND02", 30)
    assert wind is not None and 300.0 < wind.wind_from_deg < 340.0
    plan = plan_organiser_dispatch("BLIND02", 30)
    assert plan["data_source"]["weather_cleaned"]["wind_from_deg"] == wind.wind_from_deg
    assert all(o["path"] for o in plan["orders"] if o["reachable"])


@needs_data
def test_confirmed_report_raises_fire_probability_near_the_cell() -> None:
    base = compute_forecast("BLIND01", 18, n_members=64)
    unsure = np.abs(base.p_active_now - 0.35)
    cell = int(np.argmin(unsure))
    r, c = divmod(cell, 64)
    rep = FieldReport(cell_id=f"C{cell:04d}", state="burning", event_step=18, confidence=0.9)
    seen = compute_forecast("BLIND01", 18, n_members=64, reports=(rep,))
    assert seen.p_active_now[r, c] > base.p_active_now[r, c]
    assert seen.verify_identities()


def test_confirmed_reports_never_leak_backwards_or_across_scenarios(tmp_path: Path) -> None:
    log = tmp_path / "log.jsonl"
    base = {"cell_id": "C2015", "state": "burning", "operator_confirmed": True}
    rows = [
        {**base, "scenario_id": "BLIND01", "event_step": 30},
        {**base, "scenario_id": "BLIND02", "event_step": 10},
        {**base, "scenario_id": "BLIND01", "event_step": 10, "operator_confirmed": False},
    ]
    log.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    assert load_confirmed_reports(log, "BLIND01", 18) == ()
    assert len(load_confirmed_reports(log, "BLIND01", 30)) == 1


def test_confirm_and_clear_report_api(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(api_app, "REPORTS_DIR", tmp_path)
    client = TestClient(api_app.app)
    body = {"scenario_id": "BLIND01", "raw_text": "x", "cell_id": "C2015", "state": "burning"}
    assert client.post("/reports/confirm", json=body).status_code == 400  # no event_step
    for bad in ({"cell_id": "C9999"}, {"state": "exploding"}, {"event_step": 500}):
        res = client.post("/reports/confirm", json={"event_step": 18, **body, **bad})
        assert res.status_code in (400, 422), bad
    assert client.post("/reports/confirm", json={**body, "event_step": 18}).status_code == 200
    cleared = client.post("/reports/clear?scenario_id=BLIND01").json()
    assert cleared["removed"] == 1


@needs_data
def test_burned_area_never_shrinks_during_an_episode() -> None:
    """Regression: suppressed cells used to vanish from the burned-area total."""
    body = TestClient(api_app.app).post("/simulate?strategy=O4&seed=2001&max_steps=20").json()
    series = body["burned_series"]
    assert body["world"] == "organiser"
    assert all(b >= a for a, b in zip(series, series[1:]))
    assert body["burned_area_ha"] == series[-1]
