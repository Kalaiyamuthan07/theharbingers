"""Phase 6 tests: Scenario-grouped training on organiser historical_transitions.csv."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

_HAS_GIVEN_ARTIFACTS = (
    Path("reports/ignition_given_metrics.json").exists()
    and Path("reports/ignition_given_mlp.pt").exists()
)


@pytest.mark.skipif(
    not _HAS_GIVEN_ARTIFACTS,
    reason="Local organiser ignition artifacts not present",
)
def test_ignition_given_metrics_and_checkpoint() -> None:
    metrics_p = Path("reports/ignition_given_metrics.json")
    ckpt_p = Path("reports/ignition_given_mlp.pt")
    assert metrics_p.exists(), "Run scripts/train_ignition_given.py first"
    assert ckpt_p.exists(), "Missing reports/ignition_given_mlp.pt"

    m = json.loads(metrics_p.read_text(encoding="utf-8"))
    assert m["is_synthetic_holdout"] is False
    assert m["split"]["method"] == "grouped_by_scenario_id"
    tr_hi = m["split"]["train_scenario_range"][1]
    va_lo, va_hi = m["split"]["val_scenario_range"]
    te_lo = m["split"]["test_scenario_range"][0]
    assert tr_hi < va_lo and va_hi < te_lo  # zero scenario overlap

    assert m["test_metrics"]["pytorch_ignition_mlp"]["auroc"] > 0.75
    payload = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    assert payload["data_sha256"] == m["data_sha256"]
    assert len(payload["feature_names"]) == 5
