"""Multi-format exporter for imported scenario reports and artifacts."""

from __future__ import annotations

import csv
import html
import json
from pathlib import Path
from typing import Any

import numpy as np


def _build_html_report(data: dict[str, Any]) -> str:
    sid = html.escape(str(data.get("scenario_id", "scenario")))
    ts = html.escape(str(data.get("generated_at_utc", "")))
    drift = data.get("drift", {})
    pred = data.get("prediction", {})
    kpis: dict[str, dict[str, Any]] = data.get("strategy_kpis", {})
    mappings: list[dict[str, Any]] = data.get("mappings", [])
    logs: list[str] = data.get("timestamped_log", [])

    kpi_rows = "\n".join(
        f"<tr><td><b>{html.escape(k)}</b></td><td>{v.get('mean_burned_ha', '')}</td>"
        f"<td>{v.get('contained_rate', '')}</td><td>{v.get('mean_drops', '')}</td>"
        f"<td>{v.get('mean_travel_m', '')}</td><td>{v.get('reduction_vs_B0_pct', '')}%</td></tr>"
        for k, v in kpis.items()
    )
    map_rows = "\n".join(
        f"<tr><td>{html.escape(str(m.get('raw_column', '')))}</td>"
        f"<td>{html.escape(str(m.get('canonical_name', 'unmapped')))}</td>"
        f"<td>{m.get('confidence', '')}</td>"
        f"<td>{html.escape(str(m.get('detected_unit', '')))}</td>"
        f"<td>{'YES' if m.get('needs_confirmation') else 'ok'}</td></tr>"
        for m in mappings
    )
    log_items = "\n".join(f"<li>{html.escape(line)}</li>" for line in logs)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Prometheus Scenario Report — {sid}</title>
<style>
  body {{ font-family: system-ui, sans-serif; margin: 2rem; background:#0f172a; color:#e2e8f0; }}
  h1, h2 {{ color:#fb923c; }}
  table {{ border-collapse: collapse; width: 100%; margin: 1rem 0; }}
  th, td {{ border: 1px solid #334155; padding: 0.5rem 0.7rem; text-align: left; }}
  th {{ background: #1e293b; }}
  .badge {{ display:inline-block; padding:0.2rem 0.6rem; border-radius:4px;
            background:#065f46; color:#d1fae5; font-size:0.85rem; }}
  .card {{ background:#1e293b; padding:1rem; border-radius:8px; margin:1rem 0; }}
</style>
</head>
<body>
  <h1>Prometheus Scenario Report: {sid}</h1>
  <p><span class="badge">OFFLINE OK</span> &nbsp; Generated: {ts}</p>
  <div class="card">
    <h2>Prediction &amp; Drift Summary</h2>
    <p>Expected +6h burned area: <b>{pred.get("expected_burned_ha_6h", 0):.1f} ha</b>
       (P10–P90: {pred.get("p10_burned_ha_6h", 0):.1f}–{pred.get("p90_burned_ha_6h", 0):.1f} ha)
       &nbsp;|&nbsp; Drift status: <b>{html.escape(str(drift.get("overall_status", "n/a")))}</b>
       (max PSI={drift.get("max_psi", 0)})</p>
  </div>
  <h2>Paired Strategy Comparison</h2>
  <table>
    <thead><tr><th>Strategy</th><th>Mean Burned (ha)</th><th>Contained</th>
    <th>Mean Drops</th><th>Mean Travel (m)</th><th>vs B0</th></tr></thead>
    <tbody>{kpi_rows}</tbody>
  </table>
  <h2>Schema Mapping</h2>
  <table>
    <thead><tr><th>Raw Column</th><th>Canonical</th><th>Confidence</th>
    <th>Unit</th><th>Needs Review</th></tr></thead>
    <tbody>{map_rows}</tbody>
  </table>
  <h2>Timestamped Log</h2>
  <ul>{log_items}</ul>
</body>
</html>"""


def export_scenario_outputs(
    report_data: dict[str, Any],
    prob_map_6h: np.ndarray,
    out_dir: str | Path = "reports",
) -> dict[str, str]:
    """Write HTML report, CSV KPIs, JSON plan, .npy probability raster, and assumptions note."""
    sid = str(report_data.get("scenario_id", "imported_scenario"))
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    html_path = out_p / f"{sid}_report.html"
    html_path.write_text(_build_html_report(report_data), encoding="utf-8")

    csv_path = out_p / f"{sid}_kpis.csv"
    kpis = report_data.get("strategy_kpis", {})
    if kpis:
        first = next(iter(kpis.values()))
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["strategy", *list(first.keys())])
            writer.writeheader()
            for k, v in kpis.items():
                writer.writerow({"strategy": k, **v})

    json_path = out_p / f"{sid}_plan.json"
    json_path.write_text(json.dumps(report_data, indent=2), encoding="utf-8")

    npy_path = out_p / f"{sid}_pred_prob.npy"
    np.save(npy_path, prob_map_6h.astype(np.float32))

    assumptions_path = out_p / f"{sid}_assumptions.md"
    assumptions_path.write_text(
        "\n".join(
            [
                f"# Scenario Import Assumptions — {sid}",
                "",
                f"- Generated UTC: `{report_data.get('generated_at_utc', '')}`",
                f"- Source file: `{report_data.get('source_file', '')}`",
                f"- Low-confidence columns: `{report_data.get('low_confidence_columns', [])}`",
                f"- Drift status (PSI): `{report_data.get('drift', {}).get('overall_status')}`",
                "- Missing raster cells imputed via nearest valid neighbour; weather via time.",
                "- Wind direction canonicalised to meteorological FROM degrees.",
                "- Core simulation and reporting executed fully offline.",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    return {
        "html_report": str(html_path),
        "kpis_csv": str(csv_path),
        "plan_json": str(json_path),
        "prob_npy": str(npy_path),
        "assumptions_md": str(assumptions_path),
    }
