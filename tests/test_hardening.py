"""Task 11 tests: CORS restriction, /mission/run path guard, and docker-compose hygiene."""

from __future__ import annotations

from pathlib import Path

import yaml
from fastapi.testclient import TestClient

from prometheus.api.app import ALLOWED_ORIGINS, app

client = TestClient(app)


def test_cors_disallows_wildcard_and_untrusted_origin() -> None:
    assert "*" not in ALLOWED_ORIGINS
    res = client.get("/health", headers={"Origin": "https://evil.example"})
    assert res.status_code == 200
    assert res.headers.get("access-control-allow-origin") != "*"
    assert res.headers.get("access-control-allow-origin") != "https://evil.example"

    ok = client.get("/health", headers={"Origin": "http://127.0.0.1:8000"})
    assert ok.headers.get("access-control-allow-origin") == "http://127.0.0.1:8000"


def test_mission_run_rejects_paths_outside_data_dir() -> None:
    for bad_path in ("../README.md", "pyproject.toml", "/etc/passwd"):
        res = client.post(
            "/mission/run",
            json={
                "source_file": bad_path,
                "mission_id": "traversal_check",
                "n_ensemble": 1,
                "n_seeds": 1,
                "max_steps": 6,
            },
        )
        assert res.status_code == 400, f"Expected 400 for {bad_path}, got {res.status_code}"


def test_docker_compose_does_not_combine_ports_with_network_mode_none() -> None:
    cfg = yaml.safe_load(Path("docker-compose.yml").read_text(encoding="utf-8"))
    api = cfg["services"]["api"]
    # Docker cannot publish ports from an isolated network, so the app would be unreachable.
    assert api["ports"] == ["127.0.0.1:8000:8000"]
    assert api.get("network_mode") != "none"
    assert not any((n or {}).get("internal") for n in cfg.get("networks", {}).values())


def test_run_sizes_and_steps_are_bounded() -> None:
    assert client.get("/blackout/forecast/CAL01/99999").status_code == 422
    assert client.get("/blackout/plan/BLIND01/-1").status_code == 422
    assert client.post("/simulate?max_steps=100000").status_code == 422
    assert client.post("/whatif", json={"n_ensemble": 100000}).status_code == 422
    assert client.post("/predict/spread", json={"ignition_row": 400}).status_code == 422


def test_mission_upload_rejects_unexpected_file_types() -> None:
    res = client.post("/mission/upload", files={"file": ("x.exe", b"MZ", "text/plain")})
    assert res.status_code == 400


def test_damaged_report_log_does_not_stop_forecasts(tmp_path: Path) -> None:
    from prometheus.services.blackout import load_confirmed_reports

    log = tmp_path / "log.jsonl"
    log.write_text(
        '{"cell_id": "C9999", "state": "burning", "scenario_id": "CAL01", "event_step": 1, '
        '"operator_confirmed": true}\nnot json\n',
        encoding="utf-8",
    )
    assert load_confirmed_reports(log, "CAL01", 30) == ()
