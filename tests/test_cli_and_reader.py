"""Tests for unified CLI (`src/fireline/cli.py`) and offline rules report reader."""

from __future__ import annotations

import json
import subprocess
import sys

from fireline.reports_reader import parse_report_rules


def test_rules_parser_extracts_known_fields_and_requires_confirmation() -> None:
    r = parse_report_rules("DRONE_B reports active flames at C2015 step 18 moving NE, 90% confidence")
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
        [sys.executable, "fireline.py", "doctor", "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert doc.returncode == 0, doc.stderr
    body = json.loads(doc.stdout)
    assert body["ok"] is True

    ev = subprocess.run(
        [sys.executable, "fireline.py", "evaluate", "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert ev.returncode == 0, ev.stderr
    ev_body = json.loads(ev.stdout)
    assert "cal01_eval" in ev_body
    assert "benchmark_100" in ev_body


def test_cli_parse_report_json() -> None:
    res = subprocess.run(
        [sys.executable, "fireline.py", "parse-report", "Ground crew confirms no fire at C0042", "--json"],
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

    from fireline.api.app import app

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
