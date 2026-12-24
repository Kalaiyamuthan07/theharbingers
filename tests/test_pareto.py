"""Task 4 regression test: GET /pareto must serve real saved runs, never scaling formulas."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from prometheus.api.app import app

client = TestClient(app)


@pytest.mark.skipif(
    not Path("reports/pareto_results.json").exists(),
    reason="Local reports/pareto_results.json not present",
)
def test_pareto_serves_saved_real_runs_without_scaling_proxy() -> None:
    app_src = Path("src/prometheus/api/app.py").read_text(encoding="utf-8")
    assert "** 0.72" not in app_src

    pareto_p = Path("reports/pareto_results.json")
    assert pareto_p.exists(), "Missing reports/pareto_results.json"
    saved = json.loads(pareto_p.read_text(encoding="utf-8"))

    res = client.get("/pareto")
    assert res.status_code == 200
    body = res.json()
    assert body == saved
    assert [p["n_units"] for p in body["curve"]] == [1, 2, 3, 4, 5, 6]
    assert body["n_seeds"] >= 10
    assert body["is_synthetic"] is True
