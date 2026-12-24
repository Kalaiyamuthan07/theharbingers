"""Tests for Adaption Labs SDK wrapper safety guards and synthetic reader dataset."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from prometheus.integrations.adaption.client import AdaptionClient, _assert_safe_upload_path
from prometheus.reports_reader import parse_report_rules


def test_adaption_disabled_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ADAPTION_ENABLED", raising=False)
    monkeypatch.delenv("ADAPTION_API_KEY", raising=False)
    client = AdaptionClient()
    with pytest.raises(RuntimeError, match="disabled"):
        client.list_datasets()


def test_adaption_blocks_organiser_and_blind_uploads() -> None:
    for forbidden in (
        "data/01_raw/thermal_packets.csv",
        "data/01_raw/calibration_truth.csv",
        "reports/blind/BLIND01/manifest.json",
        "reports/blind/BLIND02/manifest.json",
    ):
        with pytest.raises(ValueError, match="Refusing to upload"):
            _assert_safe_upload_path(forbidden)


@pytest.mark.skipif(
    not Path("data/processed/report_reader_synthetic.csv").exists(),
    reason="Generated synthetic report reader CSV not present",
)
def test_synthetic_report_reader_csv_matches_rules_parser() -> None:
    csv_path = Path("data/processed/report_reader_synthetic.csv")
    assert csv_path.exists(), "Run scripts/build_report_reader_data.py first"
    with open(csv_path, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) >= 1000
    exact = 0
    sample = rows[:200]
    for row in sample:
        gold = json.loads(row["completion"])
        pred = parse_report_rules(row["prompt"])
        if (
            pred.cell_id == gold["cell_id"]
            and pred.state == gold["state"]
            and pred.source_id == gold["source_id"]
        ):
            exact += 1
    assert exact / len(sample) >= 0.95
