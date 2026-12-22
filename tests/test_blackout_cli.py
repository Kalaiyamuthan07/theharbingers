"""Phase 4 tests: fireline.py blackout CLI output files and manifest integrity."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np


def test_blackout_cli_writes_forecasts_and_manifest(tmp_path: Path) -> None:
    out_dir = tmp_path / "blind_out"
    cmd = [
        sys.executable,
        "fireline.py",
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
