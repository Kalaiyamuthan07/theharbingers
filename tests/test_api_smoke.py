"""Smoke tests for Prometheus FastAPI endpoints (100% offline)."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from prometheus.api import app as api_app
from prometheus.api.app import app

client = TestClient(app)


def test_health_endpoint():
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["offline_ready"] is True


def test_mission_upload_and_run_flow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    reports_dir = tmp_path / "reports"
    mission_dir = tmp_path / "missions"
    monkeypatch.setattr(api_app, "REPORTS_DIR", reports_dir)
    monkeypatch.setattr(api_app, "MISSION_DIR", mission_dir)
    monkeypatch.setattr(api_app, "MISSION_YAML", tmp_path / "last_run.yaml")
    csv_bytes = (
        b"obs_time,iy,ix,ELEV_FT,WSPD_KMH,wind_towards,TEMP_F,RH_PCT,fuel_class\n"
        b"2026-12-19 08:00:00,10,12,5249.34,18.0,45.0,86.0,40.0,2\n"
        b"2026-12-19 08:10:00,10,13,,21.6,50.0,89.6,35.0,2\n"
        b"2026-12-19 08:10:00,10,13,5300.0,21.6,50.0,89.6,150.0,2\n"
    )
    up = client.post(
        "/mission/upload",
        files={"file": ("smoke_organizer.csv", csv_bytes, "text/csv")},
    )
    assert up.status_code == 200
    up_body = up.json()
    assert "mappings" in up_body
    src_path = up_body["source_file"]

    run_resp = client.post(
        "/mission/run",
        json={
            "source_file": src_path,
            "mission_id": "smoke_test",
            "n_ensemble": 2,
            "n_seeds": 1,
            "max_steps": 12,
        },
    )
    assert run_resp.status_code == 200
    run_body = run_resp.json()
    assert "B0" in run_body["strategy_kpis"]
    assert "O3" in run_body["strategy_kpis"]
    assert run_body["data_quality"]["duplicates_removed"] == 1

    rep = client.get("/reports/mission_report")
    assert rep.status_code == 200
    assert "Prometheus Mission Report" in rep.text


def test_whatif_deterministic_replay_and_standout_endpoints():
    payload = {
        "wind_speed_mps": 6.5,
        "wind_dir_from_deg": 225.0,
        "fuel_moisture": 0.12,
        "ignition_row": 38,
        "ignition_col": 24,
        "wind_shift_step": 6,
        "n_ensemble": 3,
        "max_steps": 12,
        "seed": 99,
    }
    r1 = client.post("/whatif", json=payload)
    r2 = client.post("/whatif", json=payload)
    assert r1.status_code == 200
    assert r2.status_code == 200
    b1, b2 = r1.json(), r2.json()
    assert b1["config_hash"] == b2["config_hash"]
    assert b1["burned_area_ci"] == b2["burned_area_ci"]
    assert b1["replan_marker_step"] == 6
    assert "unit_explanations" in b1
    assert "firebreak_cells" in b1

    pareto = client.get("/pareto")
    assert pareto.status_code == 200
    assert len(pareto.json()["curve"]) == 6

    explain = client.get("/explain/ignition")
    assert explain.status_code == 200

    quality = client.get("/data/quality")
    assert quality.status_code == 200
    blind = quality.json()["scenarios"]["BLIND01"]
    assert blind["drift_vs_cal01"]["features"]["wind_from_deg"]["status"] == "high"
