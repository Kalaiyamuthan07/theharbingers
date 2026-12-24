"""Tests for live PyTorch inference endpoints and dual-evaluation API."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from prometheus.api.app import app

client = TestClient(app)


def test_health_endpoint() -> None:
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json()["offline_ready"] is True


@pytest.mark.skipif(
    not Path("reports/ignition_mlp.pt").exists(),
    reason="Local reports/ignition_mlp.pt checkpoint not present",
)
def test_predict_ignition_live() -> None:
    high_risk = client.post(
        "/predict/ignition",
        json={
            "temp_c": 41.0,
            "humidity": 0.14,
            "wind_speed": 14.0,
            "fuel_moisture": 0.06,
            "ndvi": 0.80,
            "slope": 28.0,
            "dist_road": 0.3,
            "pop": 0.75,
        },
    )
    low_risk = client.post(
        "/predict/ignition",
        json={
            "temp_c": 16.0,
            "humidity": 0.85,
            "wind_speed": 1.5,
            "fuel_moisture": 0.38,
            "ndvi": 0.25,
            "slope": 4.0,
            "dist_road": 4.0,
            "pop": 0.05,
        },
    )
    assert high_risk.status_code == 200
    assert low_risk.status_code == 200
    hi = high_risk.json()
    lo = low_risk.json()
    assert hi["probability"] > lo["probability"]
    assert hi["prediction"] == 1
    assert lo["prediction"] == 0
    assert len(hi["contributions"]) > 0


@pytest.mark.skipif(
    not Path("reports/spread_residual_unet.pt").exists(),
    reason="Local reports/spread_residual_unet.pt checkpoint not present",
)
def test_predict_spread_live() -> None:
    res = client.post(
        "/predict/spread",
        json={
            "wind_speed_mps": 7.0,
            "wind_dir_from_deg": 225.0,
            "fuel_moisture": 0.11,
            "mc_samples": 3,
        },
    )
    assert res.status_code == 200
    body = res.json()
    assert "horizons" in body
    assert set(["1h", "3h", "6h"]).issubset(body["horizons"].keys())
    h6 = body["horizons"]["6h"]
    assert len(h6["prob_grid"]) == 32
    assert len(h6["prob_grid"][0]) == 32


def test_evaluate_suite_and_robustness() -> None:
    suite = client.get("/evaluate/suite")
    assert suite.status_code == 200
    data = suite.json()
    assert "accuracy_eval" in data
    assert "scenario_benchmark" in data
    assert "robustness" in data

    rob = client.get("/robustness")
    assert rob.status_code == 200


def test_simulate_returns_series_and_units() -> None:
    res = client.post("/simulate?strategy=O1&seed=42&max_steps=6")
    assert res.status_code == 200
    body = res.json()
    assert len(body["frames"]) == 7
    assert len(body["burning_series"]) == 7
    assert len(body["burned_series"]) == 7
    assert len(body["unit_frames"]) == 7
