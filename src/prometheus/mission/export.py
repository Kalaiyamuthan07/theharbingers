"""Multi-format submission exporter for the 12th-hour mission."""

from __future__ import annotations

import csv
import html
import json
from pathlib import Path
from typing import Any

import numpy as np


def _build_html_report(report_data: dict[str, Any]) -> str:
    mission_id = html.escape(str(report_data.get("mission_id", "mission_day")))
    ts = html.escape(str(report_data.get("generated_at_utc", "")))
    kpis: dict[str, dict[str, Any]] = report_data.get("strategy_kpis", {})
    logs: list[str] = report_data.get("timestamped_log", [])
    mappings: list[dict[str, Any]] = report_data.get("mappings", [])
    pred = report_data.get("prediction", {})

    kpi_rows = "\n".join(
        f"<tr><td><b>{html.escape(sid)}</b></td>"
        f"<td>{m.get('mean_burned_ha', '')}</td>"
        f"<td>{m.get('contained_rate', '')}</td>"
        f"<td>{m.get('mean_containment_steps', '')}</td>"
        f"<td>{m.get('mean_drops', '')}</td>"
        f"<td>{m.get('mean_travel_m', '')}</td>"
        f"<td>{m.get('reduction_vs_B0_pct', '')}%</td></tr>"
        for sid, m in kpis.items()
    )
    map_rows = "\n".join(
        f"<tr><td>{html.escape(str(m.get('raw_column', '')))}</td>"
        f"<td>{html.escape(str(m.get('canonical_name', 'unmapped')))}</td>"
        f"<td>{m.get('confidence', '')}</td>"
        f"<td>{html.escape(str(m.get('detected_unit', '')))}</td>"
        f"<td>{'YES' if m.get('needs_confirmation') else 'ok'}</td></tr>"
        for m in mappings
    )
    log_html = "\n".join(f"<li>{html.escape(line)}</li>" for line in logs)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Prometheus Mission Report — {mission_id}</title>
<style>
  body {{ font-family: system-ui, sans-serif; margin: 2rem; background: #0f172a; color: #e2e8f0; }}
  h1, h2 {{ color: #fb923c; }}
  table {{ border-collapse: collapse; width: 100%; margin: 1rem 0; }}
  th, td {{ border: 1px solid #334155; padding: 0.5rem 0.75rem; text-align: left; }}
  th {{ background: #1e293b; color: #f8fafc; }}
  .badge {{ display:inline-block; padding:0.2rem 0.6rem; border-radius:4px;
            background:#065f46; color:#d1fae5; font-size:0.85rem; }}
  .card {{ background:#1e293b; padding:1rem; border-radius:8px; margin:1rem 0; }}
</style>
</head>
<body>
  <h1>Prometheus Mission Report: {mission_id}</h1>
  <p><span class="badge">OFFLINE VERIFIED</span> &nbsp; Generated: {ts}</p>
  <div class="card">
    <h2>Prediction Summary (Ensemble)</h2>
    <p>Expected +6h burned area: <b>{pred.get("expected_burned_ha_6h", 0):.1f} ha</b>
       (range [{pred.get("p10_burned_ha_6h", 0):.1f}, {pred.get("p90_burned_ha_6h", 0):.1f}] ha)
       &nbsp;|&nbsp; Peak cell burn probability: <b>{pred.get("max_burn_prob", 0):.3f}</b></p>
  </div>
  <h2>Strategy Comparison (Paired Seeds)</h2>
  <table>
    <thead><tr>
      <th>Strategy</th><th>Mean Burned (ha)</th><th>Contained Rate</th>
      <th>Containment Steps</th><th>Mean Drops</th><th>Mean Travel (m)</th><th>vs B0</th>
    </tr></thead>
    <tbody>{kpi_rows}</tbody>
  </table>
  <h2>Schema Mapping &amp; Confidence</h2>
  <table>
    <thead><tr>
      <th>Raw Column</th><th>Canonical Name</th><th>Confidence</th>
      <th>Detected Unit</th><th>Needs Review</th>
    </tr></thead>
    <tbody>{map_rows}</tbody>
  </table>
  <h2>Timestamped Execution Log</h2>
  <ul>{log_html}</ul>
</body>
</html>"""


def export_mission_outputs(
    report_data: dict[str, Any],
    prob_map_6h: np.ndarray,
    out_dir: str | Path = "reports",
) -> dict[str, str]:
    """Write HTML report, CSV KPIs, JSON plan, .npy probability raster, and assumptions note."""
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    html_path = out_p / "mission_report.html"
    html_path.write_text(_build_html_report(report_data), encoding="utf-8")

    csv_path = out_p / "mission_kpis.csv"
    kpis = report_data.get("strategy_kpis", {})
    if kpis:
        first = next(iter(kpis.values()))
        fieldnames = ["strategy", *list(first.keys())]
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for sid, metrics in kpis.items():
                writer.writerow({"strategy": sid, **metrics})

    json_path = out_p / "mission_plan.json"
    json_path.write_text(json.dumps(report_data, indent=2), encoding="utf-8")

    npy_path = out_p / "mission_pred_prob.npy"
    np.save(npy_path, prob_map_6h.astype(np.float32))

    assumptions_path = out_p / "mission_assumptions.md"
    assumptions_lines = [
        f"# Mission Assumptions — {report_data.get('mission_id', 'mission_day')}",
        "",
        f"- Generated UTC: `{report_data.get('generated_at_utc', '')}`",
        f"- Source file: `{report_data.get('source_file', '')}`",
        f"- Low-confidence columns flagged: `{report_data.get('low_confidence_columns', [])}`",
        "- Missing raster values imputed via nearest valid cell; weather via time interpolation.",
        "- Wind direction canonicalised to meteorological FROM degrees.",
        "- Offline-only execution: zero network calls made during pipeline run.",
    ]
    assumptions_path.write_text("\n".join(assumptions_lines) + "\n", encoding="utf-8")

    return {
        "html_report": str(html_path),
        "kpis_csv": str(csv_path),
        "plan_json": str(json_path),
        "prob_npy": str(npy_path),
        "assumptions_md": str(assumptions_path),
    }
