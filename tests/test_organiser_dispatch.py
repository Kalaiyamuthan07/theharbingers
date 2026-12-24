"""Task 7 tests: organiser resources/terrain/weather dispatch service (CLI + API)."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from prometheus.api.app import app
from prometheus.data.organiser import (
    load_organiser_resources,
    load_organiser_terrain,
    load_organiser_weather,
)
from prometheus.services.dispatch import plan_organiser_dispatch

_HAS_RAW = (Path("data/01_raw/core_reference") / "resources.csv").exists()
_HAS_BLIND01 = (Path("reports/blind/BLIND01") / "BLIND01_step42_forecast.npz").exists()

pytestmark = pytest.mark.skipif(not _HAS_RAW, reason="Organiser core_reference CSVs not present")


def test_organiser_loaders_clean_units_and_sentinels() -> None:
    units = load_organiser_resources()
    assert [u.unit_id for u in units] == ["U1", "U2", "U3", "U4", "U5", "U6"]
    assert units[0].capacity == 8
    assert units[0].speed_offroad == pytest.approx(9.0)
    assert units[0].cooldown_steps == 3

    terr = load_organiser_terrain()
    assert terr.elevation_m.shape == (64, 64)
    assert terr.ft_rows_converted > 0
    assert terr.fuel_sentinels_imputed > 0
    assert terr.duplicates_removed > 0
    assert float(terr.fuel_density.min()) >= 0.0
    assert float(terr.fuel_density.max()) <= 1.0

    wx = load_organiser_weather(step=18)
    assert wx.kmh_rows_converted > 0
    assert 0.0 <= wx.wind_from_deg < 360.0
    assert wx.wind_speed_mps > 0.0


def test_unknown_scenario_rejected_in_service_api_and_cli() -> None:
    with pytest.raises(ValueError, match="Unknown scenario"):
        plan_organiser_dispatch("NO_SUCH_SCENARIO", 42)

    client = TestClient(app)
    res = client.get("/blackout/plan/NO_SUCH_SCENARIO/42")
    assert res.status_code == 404
    assert "Unknown scenario" in res.json()["detail"]

    proc = subprocess.run(
        [
            sys.executable,
            "prometheus.py",
            "plan",
            "--scenario",
            "NO_SUCH_SCENARIO",
            "--step",
            "42",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0
    assert "Unknown scenario" in proc.stdout


@pytest.mark.skipif(not _HAS_BLIND01, reason="Frozen BLIND01 forecast not present")
def test_plan_uses_organiser_units_and_blackout_probs() -> None:
    plan = plan_organiser_dispatch("BLIND01", 42, strategy="O4")
    assert plan["scenario"] == "BLIND01"
    assert plan["n_units"] == 6
    assert len(plan["orders"]) == 6
    assert [o["unit_id"] for o in plan["orders"]] == ["U1", "U2", "U3", "U4", "U5", "U6"]
    assert "BLIND01_step42_forecast.npz" in plan["data_source"]["forecast_probs"]

    client = TestClient(app)
    api_res = client.get("/blackout/plan/BLIND01/42")
    assert api_res.status_code == 200
    assert api_res.json()["orders"] == plan["orders"]

    cli_res = subprocess.run(
        [
            sys.executable,
            "prometheus.py",
            "plan",
            "--scenario",
            "BLIND01",
            "--step",
            "42",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert cli_res.returncode == 0, cli_res.stderr
    assert json.loads(cli_res.stdout)["orders"] == plan["orders"]


@pytest.mark.skipif(not _HAS_BLIND01, reason="Frozen BLIND01 forecast not present")
def test_repeat_plans_come_from_memory_and_cannot_be_corrupted() -> None:
    first = plan_organiser_dispatch("BLIND01", 42)
    expected = first["orders"][0]["target_cell"]
    first["orders"][0]["target_cell"] = "changed by a caller"
    start = time.perf_counter()
    again = plan_organiser_dispatch("BLIND01", 42)
    assert time.perf_counter() - start < 0.2
    assert again["orders"][0]["target_cell"] == expected
