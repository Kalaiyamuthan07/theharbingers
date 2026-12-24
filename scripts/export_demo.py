"""Record API responses into web/public/demo so a static host shows real saved runs."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from prometheus.api.app import app
from prometheus.blackout.packets import load_checkpoints

OUT = Path("web/public/demo")


def main() -> None:
    client = TestClient(app)
    targets = {
        "eval_suite.json": "/evaluate/suite",
        "pareto.json": "/pareto",
        "explain.json": "/explain/ignition",
        "data_quality.json": "/data/quality",
    }
    for row in load_checkpoints().itertuples():
        key = f"{row.scenario_id}/{row.cutoff_step}"
        stem = f"blackout/{row.scenario_id}_{row.cutoff_step}"
        targets[f"{stem}_forecast.json"] = f"/blackout/forecast/{key}?include_reports=false"
        targets[f"{stem}_plan.json"] = f"/blackout/plan/{key}"
    for name, url in targets.items():
        res = client.get(url)
        res.raise_for_status()
        path = OUT / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(res.json(), separators=(",", ":")), encoding="utf-8")
    print(f"Recorded {len(targets)} responses in {OUT}")


if __name__ == "__main__":
    main()
