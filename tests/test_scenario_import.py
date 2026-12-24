"""Regression tests for Scenario Import (adapter, drift check, safety limits, API)."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from prometheus.api import app as api_app
from prometheus.api.app import app
from prometheus.scenarios.adapter import UnsafeUploadError, validate_upload_safety
from prometheus.scenarios.importer import import_scenario_pipeline

client = TestClient(app)

FOREIGN_CSV = (
    b"obs_time,iy,ix,ELEV_FT,WSPD_KMH,wind_towards,TEMP_F,RH_PCT,fuel_class,fuel_kg_m2,ndvi\n"
    b"2026-12-19 08:00:00,10,12,5249.34,21.6,45.0,86.0,32.0,2,1.4,0.65\n"
    b"2026-12-19 08:10:00,10,13,,25.2,50.0,89.6,28.0,2,,0.70\n"
    b"2026-12-19 08:10:00,10,13,5300.0,25.2,50.0,89.6,150.0,2,1.6,0.72\n"
    b"2026-12-19 08:20:00,11,14,5400.0,28.8,55.0,91.4,24.0,3,2.5,0.82\n"
)


def test_unsafe_upload_rejected():
    with pytest.raises(UnsafeUploadError):
        validate_upload_safety("malware.exe", 128)
    with pytest.raises(UnsafeUploadError):
        validate_upload_safety("huge.csv", 100 * 1024 * 1024)


def test_importer_pipeline_foreign_dataset(tmp_path: Path):
    src = tmp_path / "foreign_region_demo.csv"
    src.write_bytes(FOREIGN_CSV)
    res = import_scenario_pipeline(
        source_file=src,
        scenario_id="foreign_demo_test",
        n_ensemble=2,
        n_seeds=1,
        max_steps=12,
        out_dir=tmp_path / "reports",
        scenarios_dir=tmp_path / "scenarios",
    )
    assert res["scenario_id"] == "foreign_demo_test"
    assert res["data_quality"]["duplicates_removed"] == 1
    assert res["data_quality"]["outliers_nulled"]["humidity"] == 1
    assert res["drift"]["method"] == "PSI"
    assert Path(res["scenario_yaml"]).exists()
    assert Path(res["exports"]["html_report"]).exists()
    assert Path(res["exports"]["kpis_csv"]).exists()
    assert Path(res["exports"]["plan_json"]).exists()
    assert Path(res["exports"]["prob_npy"]).exists()
    assert Path(res["exports"]["assumptions_md"]).exists()


def test_scenario_import_api_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(api_app, "IMPORTS_DIR", tmp_path / "imports")
    monkeypatch.setattr(api_app, "REPORTS_DIR", tmp_path / "reports")
    monkeypatch.setattr(api_app, "SCENARIOS_DIR", tmp_path / "scenarios")
    bad = client.post(
        "/scenarios/import",
        files={"file": ("script.py", b"print('nope')", "text/plain")},
    )
    assert bad.status_code == 400

    up = client.post(
        "/scenarios/import",
        files={"file": ("foreign_api_demo.csv", FOREIGN_CSV, "text/csv")},
    )
    assert up.status_code == 200
    body = up.json()
    sid = body["scenario_id"]
    assert len(body["mappings"]) >= 8

    conf = client.post(f"/scenarios/{sid}/confirm")
    assert conf.status_code == 200

    ana = client.post(f"/scenarios/{sid}/analyse?n_ensemble=2&n_seeds=1")
    assert ana.status_code == 200
    a_body = ana.json()
    assert "B0" in a_body["strategy_kpis"]
    assert "O3" in a_body["strategy_kpis"]
    assert "drift" in a_body

    listing = client.get("/scenarios")
    assert listing.status_code == 200
    ids = {s["scenario_id"] for s in listing.json()["scenarios"]}
    assert sid in ids
