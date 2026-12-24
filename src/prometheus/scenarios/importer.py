"""One-call Scenario Import pipeline: profile -> clean -> drift -> predict -> respond -> export."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from prometheus.data.clean import clean_dataframe
from prometheus.data.grid import tabular_to_grid
from prometheus.data.validate import validate_cleaned_dataframe, write_data_quality_report
from prometheus.evaluation.robustness import run_episode
from prometheus.monitoring.drift import compute_drift_report
from prometheus.scenarios.adapter import profile_scenario_file, sanitize_scenario_id
from prometheus.scenarios.export import export_scenario_outputs
from prometheus.simulation.engine import BURNED, BURNING, FireSim, load_sim_config


def _now_tag() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _run_drift_check(cleaned_df: Any | None) -> dict[str, Any]:
    synth_p = Path("data/processed/synthetic/ignition_tabular.npz")
    if cleaned_df is None or not synth_p.exists():
        return {"method": "PSI", "overall_status": "skipped", "max_psi": 0.0, "features": {}}
    synth = np.load(synth_p)
    X = synth["X"]
    ref_map = {
        "temperature": X[:, 0],
        "humidity": X[:, 1],
        "wind_speed": X[:, 2],
        "fuel_moisture": X[:, 3],
    }
    cur_map = {
        col: cleaned_df[col].to_numpy(dtype=np.float64)
        for col in ref_map
        if col in cleaned_df.columns
    }
    if not cur_map:
        return {"method": "PSI", "overall_status": "skipped", "max_psi": 0.0, "features": {}}
    return compute_drift_report(ref_map, cur_map)


def import_scenario_pipeline(
    source_file: str | Path,
    scenario_id: str | None = None,
    n_ensemble: int = 6,
    n_seeds: int = 4,
    max_steps: int = 36,
    out_dir: str | Path = "reports",
    scenarios_dir: str | Path = "configs/scenarios",
) -> dict[str, Any]:
    """Execute the full reusable Scenario Import workflow on an unseen dataset."""
    log: list[str] = []
    profile = profile_scenario_file(source_file, scenario_id=scenario_id)
    sid = sanitize_scenario_id(profile.scenario_id)
    log.append(f"[{_now_tag()}] Step 1: Profiled {source_file} -> scenario_id='{sid}'")

    dq_summary: dict[str, Any] = {"valid": True, "duplicates_removed": 0}
    rasters: dict[str, np.ndarray] = {}
    cleaned_df = None
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    if profile.kind == "tabular" and profile.raw_df is not None:
        log.append(f"[{_now_tag()}] Step 2: Cleaning & validating tabular input")
        cleaned = clean_dataframe(profile.raw_df, mappings=profile.mappings)
        cleaned_df = cleaned.dataframe
        val = validate_cleaned_dataframe(cleaned_df)
        cleaned.save_log(out_p / f"{sid}_cleaning_log.json")
        write_data_quality_report(cleaned.log, val, out_p / f"{sid}_quality_report.json")
        dq_summary = {
            "valid": val["valid"],
            "rows_in": cleaned.log["before"]["rows"],
            "rows_out": cleaned.log["after"]["rows"],
            "duplicates_removed": cleaned.log["duplicates_removed"],
            "outliers_nulled": cleaned.log["outliers_flagged_and_nulled"],
            "imputed_counts": cleaned.log["imputed_counts"],
        }
        if {"row", "col"}.issubset(cleaned_df.columns):
            rasters, _ = tabular_to_grid(cleaned_df, height=64, width=64)
        mean_wspd = float(cleaned_df["wind_speed"].mean()) if "wind_speed" in cleaned_df else 5.0
        mean_wdir = float(cleaned_df["wind_dir"].mean()) if "wind_dir" in cleaned_df else 225.0
        mean_rh = float(cleaned_df["humidity"].mean()) if "humidity" in cleaned_df else 0.30
    else:
        log.append(f"[{_now_tag()}] Step 2: Raster input detected")
        mean_wspd, mean_wdir, mean_rh = 5.0, 225.0, 0.30

    # Step 3: PSI drift check against training baseline
    drift = _run_drift_check(cleaned_df)
    log.append(
        f"[{_now_tag()}] Step 3: Drift check complete -> status={drift['overall_status']} "
        f"(max PSI={drift['max_psi']})"
    )

    # Step 4: Write configs/scenarios/<sid>.yaml
    scenario_cfg = {
        "scenario_id": sid,
        "name": sid.replace("_", " ").title(),
        "source_file": str(source_file),
        "generated_at_utc": _now_tag(),
        "description": f"Imported scenario from {Path(source_file).name}",
        "max_steps": max_steps,
        "ignitions": [[38, 24]],
        "wind": {"speed_mps": round(mean_wspd, 2), "dir_from_deg": round(mean_wdir, 1)},
        "fuel_moisture": round(float(np.clip(0.05 + 0.25 * mean_rh, 0.05, 0.35)), 3),
        "drift_status": drift["overall_status"],
    }
    sdir = Path(scenarios_dir)
    sdir.mkdir(parents=True, exist_ok=True)
    yaml_path = sdir / f"{sid}.yaml"
    yaml_path.write_text(yaml.safe_dump(scenario_cfg, sort_keys=False), encoding="utf-8")
    log.append(f"[{_now_tag()}] Step 4: Wrote scenario config {yaml_path}")

    # Step 5: Ensemble prediction (+6h)
    sim = FireSim(load_sim_config("configs/sim.yaml"), device="cpu")
    base = sim.random_batch(1, seed=42)
    base.wind_speed.fill_(mean_wspd)
    base.wind_dir_from.fill_(mean_wdir)
    base.fuel_moisture.fill_(float(scenario_cfg["fuel_moisture"]))
    if "elevation" in rasters and float(np.std(rasters["elevation"])) > 1.0:
        base.elevation[0] = torch.from_numpy(rasters["elevation"])

    prob_acc = np.zeros((sim.h, sim.w), dtype=np.float32)
    ens_burned: list[float] = []
    for k in range(max(1, n_ensemble)):
        gen = torch.Generator(device=sim.device).manual_seed(800 + k)
        cur = base
        for _ in range(max_steps):
            cur, _ = sim.step(cur, gen)
        mask = ((cur.state[0] == BURNING) | (cur.state[0] == BURNED)).float().cpu().numpy()
        prob_acc += mask / max(1, n_ensemble)
        ens_burned.append(float(mask.sum()))

    prediction = {
        "expected_burned_ha_6h": round(float(np.mean(ens_burned)), 2),
        "p10_burned_ha_6h": round(float(np.percentile(ens_burned, 10)), 2),
        "p90_burned_ha_6h": round(float(np.percentile(ens_burned, 90)), 2),
        "max_burn_prob": round(float(prob_acc.max()), 4),
    }
    log.append(f"[{_now_tag()}] Step 5: Ensemble prediction ({n_ensemble} members) complete")

    # Step 6: Paired response (B0, B2, O3)
    strategy_kpis: dict[str, dict[str, Any]] = {}
    for strat_id in ("B0", "B2", "O3"):
        eps = [
            run_episode(strat_id, "nominal", 4000 + i, max_steps=max_steps)
            for i in range(max(1, n_seeds))
        ]
        strategy_kpis[strat_id] = {
            "mean_burned_ha": round(float(np.mean([e["burned_area_ha"] for e in eps])), 2),
            "contained_rate": round(float(np.mean([e["contained"] for e in eps])), 3),
            "mean_drops": round(float(np.mean([e["drops_used"] for e in eps])), 2),
            "mean_travel_m": round(float(np.mean([e["travel_distance_m"] for e in eps])), 1),
        }
    b0_mean = max(strategy_kpis["B0"]["mean_burned_ha"], 1e-6)
    for m in strategy_kpis.values():
        m["reduction_vs_B0_pct"] = round(100.0 * (b0_mean - m["mean_burned_ha"]) / b0_mean, 2)
    log.append(f"[{_now_tag()}] Step 6: Paired response (B0, B2, O3) complete")

    report_data: dict[str, Any] = {
        "scenario_id": sid,
        "generated_at_utc": _now_tag(),
        "source_file": str(source_file),
        "scenario_yaml": str(yaml_path),
        "data_quality": dq_summary,
        "drift": drift,
        "mappings": [m.to_dict() for m in profile.mappings],
        "low_confidence_columns": profile.low_confidence_columns,
        "prediction": prediction,
        "strategy_kpis": strategy_kpis,
        "prob_grid_downsampled": prob_acc[::2, ::2].round(3).tolist(),
        "timestamped_log": log,
    }
    exports = export_scenario_outputs(report_data, prob_acc, out_dir=out_p)
    report_data["exports"] = exports
    return report_data
