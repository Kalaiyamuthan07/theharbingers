"""Built-in and imported scenario registry (`configs/scenarios/*.yaml`)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

BUILTIN_SCENARIOS: list[dict[str, Any]] = [
    {
        "scenario_id": "synthetic_ridge",
        "name": "Synthetic Ridge (Default)",
        "source": "builtin",
        "description": "64x64 procedural fractal terrain with constant fuel and wind.",
    },
    {
        "scenario_id": "nilgiris_proxy",
        "name": "Nilgiris Elevation Proxy (1600–2300 m)",
        "source": "builtin",
        "description": "Offline terrain proxy inspired by Ooty ridge elevation band.",
    },
]


def list_scenarios(scenarios_dir: str | Path = "configs/scenarios") -> list[dict[str, Any]]:
    """Return built-in demo scenarios plus every imported YAML scenario."""
    out = list(BUILTIN_SCENARIOS)
    sdir = Path(scenarios_dir)
    if sdir.exists():
        for yp in sorted(sdir.glob("*.yaml")):
            try:
                cfg = yaml.safe_load(yp.read_text(encoding="utf-8")) or {}
            except Exception:
                cfg = {}
            out.append(
                {
                    "scenario_id": str(cfg.get("scenario_id", yp.stem)),
                    "name": str(cfg.get("name", yp.stem)),
                    "source": "imported",
                    "yaml_path": str(yp),
                    "description": str(cfg.get("description", "Imported scenario.")),
                }
            )
    return out
