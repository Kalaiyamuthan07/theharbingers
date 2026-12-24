"""Tests for unified CLI (`src/prometheus/cli.py`) and offline rules report reader."""

from __future__ import annotations

import json
import subprocess
import sys

from prometheus.reports_reader import parse_report_rules


def test_rules_parser_extracts_known_fields_and_requires_confirmation() -> None:
    r = parse_report_rules(
        "DRONE_B reports active flames at C2015 step 18 moving NE, 90% confidence"
    )
    assert r.cell_id == "C2015"
    assert r.state == "burning"
    assert r.source_id == "DRONE_B"
    assert r.direction == "NE"
    assert r.event_step == 18
    assert r.confidence == 0.90
    assert r.needs_confirmation is True
    assert r.missing_fields == ()


def test_rules_parser_leaves_unknown_location_blank() -> None:
    r = parse_report_rules("smoke seen north of the tea factory, unconfirmed")
    assert r.cell_id is None
    assert "cell_id" in r.missing_fields
    assert r.state == "burning"
    assert r.direction == "N"
    assert r.confidence == 0.45
    assert r.needs_confirmation is True


def test_cli_doctor_and_evaluate_json() -> None:
    doc = subprocess.run(
        [sys.executable, "prometheus.py", "doctor", "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    body = json.loads(doc.stdout)
    assert "ok" in body
    assert "fixes" in body
    if doc.returncode != 0:
        assert body["ok"] is False
        assert len(body["fixes"]) > 0
    else:
        assert body["ok"] is True

    ev = subprocess.run(
        [sys.executable, "prometheus.py", "evaluate", "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert ev.returncode == 0, ev.stderr
    ev_body = json.loads(ev.stdout)
    assert "cal01_eval" in ev_body
    assert "benchmark_organiser" in ev_body


def test_cli_parse_report_json() -> None:
    res = subprocess.run(
        [
            sys.executable,
            "prometheus.py",
            "parse-report",
            "Ground crew confirms no fire at C0042",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    data = json.loads(res.stdout)
    assert data["cell_id"] == "C0042"
    assert data["state"] == "unburned"
    assert data["source_id"] == "GROUND_A"
    assert data["needs_confirmation"] is True


def test_api_parse_and_confirm_report() -> None:
    from fastapi.testclient import TestClient

    from prometheus.api.app import app

    client = TestClient(app)
    r = client.post("/reports/parse", json={"text": "DRONE_A sees fire at C2015 moving E, 85%"})
    assert r.status_code == 200
    body = r.json()
    assert body["cell_id"] == "C2015"
    assert body["state"] == "burning"
    assert body["needs_confirmation"] is True

    # Missing cell_id must be rejected on confirm
    bad = client.post("/reports/confirm", json={"raw_text": "smoke north", "state": "burning"})
    assert bad.status_code == 400


def test_rules_parser_negation_rowcol_multicell_and_unknown() -> None:
    # Regression: "south" / "scout" must never match "out" as unburned.
    r1 = parse_report_rules("Scout sees active flames south of C2015")
    assert r1.state == "burning"
    assert r1.direction == "S"
    assert r1.cell_id == "C2015"

    # Negations
    assert parse_report_rules("DRONE_A reports C1000 is not burning").state == "unburned"
    assert parse_report_rules("C1000 no longer burning, all clear").state == "unburned"
    assert parse_report_rules("C1000 not contained yet").state == "burning"

    # row/col syntax -> Cxxxx
    r_rc = parse_report_rules("Ranger checks row 12 col 34, flames visible")
    assert r_rc.cell_id == f"C{12 * 64 + 34:04d}"
    assert r_rc.state == "burning"

    # Multiple cells preserved
    r_multi = parse_report_rules("DRONE_B sees smoke at C1000 and C1001 moving NW")
    assert r_multi.cell_ids == ("C1000", "C1001")
    assert r_multi.cell_id == "C1000"

    # Ambiguous message -> explicit "unknown"
    r_unk = parse_report_rules("Radio static, standing by near ridge")
    assert r_unk.state == "unknown"
    assert "state" in r_unk.missing_fields
    assert r_unk.needs_confirmation is True


def test_package_imports_from_repo_root_despite_launcher_name() -> None:
    """Regression: prometheus.py used to shadow the package for uvicorn and python -m."""
    res = subprocess.run(
        [sys.executable, "-c", "import prometheus.api.app as a; print(a.app.title)"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    assert "Prometheus API" in res.stdout


def test_api_loads_blackout_modules_at_startup() -> None:
    """Regression: two first requests importing these lazily at once could deadlock (HTTP 500)."""
    code = (
        "import sys, prometheus.api.app; "
        "print(all(f'prometheus.services.{m}' in sys.modules for m in ('blackout', 'dispatch')))"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert res.stdout.strip() == "True", res.stderr
