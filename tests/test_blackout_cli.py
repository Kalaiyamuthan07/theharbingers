"""Phase 4 tests: prometheus.py blackout CLI output files and manifest integrity."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

_HAS_RAW_DATA = (Path("data/01_raw") / "thermal_packets.csv").exists()
_HAS_BLIND01 = (Path("reports/blind/BLIND01") / "BLIND01_step42_forecast.npz").exists()


@pytest.mark.skipif(not _HAS_RAW_DATA, reason="Organiser data/01_raw/ not present")
def test_blackout_cli_writes_forecasts_and_manifest(tmp_path: Path) -> None:
    out_dir = tmp_path / "blind_out"
    cmd = [
        sys.executable,
        "prometheus.py",
        "blackout",
        "--scenario",
        "CAL01",
        "--checkpoints",
        "18",
        "--n-members",
        "16",
        "--out-dir",
        str(out_dir),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr

    scen_dir = out_dir / "CAL01"
    manifest_path = scen_dir / "manifest.json"
    assert manifest_path.exists()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["scenario_id"] == "CAL01"
    assert manifest["cutoffs"] == [18]
    assert "git_commit" in manifest
    assert manifest["checkpoints"]["18"]["identities_hold"] is True

    npz = np.load(scen_dir / "CAL01_step18_forecast.npz")
    for key in (
        "p_active_now",
        "p_affected_now",
        "p_active_30",
        "p_active_60",
        "p_affected_30",
        "p_affected_60",
        "p_new_30",
        "p_new_60",
    ):
        assert key in npz
        assert npz[key].shape == (64, 64)
    assert (scen_dir / "CAL01_step18_forecast.csv").exists()


@pytest.mark.skipif(not _HAS_BLIND01, reason="Frozen BLIND01 forecast not present")
def test_blackout_geojson_export_endpoint() -> None:
    from fastapi.testclient import TestClient

    from prometheus.api.app import app

    client = TestClient(app)
    res = client.get("/blackout/export/BLIND01/42/geojson?min_prob=0.5")
    assert res.status_code == 200
    body = res.json()
    assert body["type"] == "FeatureCollection"
    assert len(body["features"]) > 0
    feat = body["features"][0]
    assert feat["geometry"]["type"] == "Polygon"
    assert "cell_id" in feat["properties"]


@pytest.mark.skipif(not _HAS_RAW_DATA, reason="Organiser data/01_raw/ not present")
def test_blackout_cli_is_deterministic_and_records_config_hash(tmp_path: Path) -> None:
    """Task 3 regression: re-running reproduces identical arrays and saves config_hash."""
    out1 = tmp_path / "run1"
    out2 = tmp_path / "run2"
    base = [
        sys.executable,
        "prometheus.py",
        "blackout",
        "--scenario",
        "CAL01",
        "--checkpoints",
        "18",
        "--n-members",
        "16",
        "--seed",
        "42",
    ]
    r1 = subprocess.run(base + ["--out-dir", str(out1)], capture_output=True, text=True)
    r2 = subprocess.run(base + ["--out-dir", str(out2)], capture_output=True, text=True)
    assert r1.returncode == 0, r1.stderr
    assert r2.returncode == 0, r2.stderr

    m1 = json.loads((out1 / "CAL01" / "manifest.json").read_text(encoding="utf-8"))
    assert "config_hash" in m1 and len(m1["config_hash"]) >= 8
    assert m1["n_members"] == 16
    assert m1["variant"] == "A6"

    a1 = np.load(out1 / "CAL01" / "CAL01_step18_forecast.npz")
    a2 = np.load(out2 / "CAL01" / "CAL01_step18_forecast.npz")
    for k in ("p_active_now", "p_affected_now", "p_new_30", "p_new_60"):
        assert np.array_equal(a1[k], a2[k]), f"Non-deterministic array: {k}"
