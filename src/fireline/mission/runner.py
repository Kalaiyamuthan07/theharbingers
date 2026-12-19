"""One-call 12th-hour mission runner (profile -> clean -> predict -> respond -> export)."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from fireline.data.clean import clean_dataframe
from fireline.data.grid import tabular_to_grid
from fireline.data.validate import validate_cleaned_dataframe, write_data_quality_report
from fireline.evaluation.robustness import run_episode
from fireline.mission.adapter import profile_mission_file
from fireline.mission.export import export_mission_outputs
from fireline.simulation.engine import BURNED, BURNING, FireSim, load_sim_config


def _now_tag() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def run_mission_pipeline(
    source_file: str | Path,
    mission_id: str = "mission_day_rehearsal",
    n_ensemble: int = 8,
    n_seeds: int = 4,
    max_steps: int = 36,
    out_dir: str | Path = "reports",
    mission_yaml_path: str | Path = "configs/missions/mission_day.yaml",
) -> dict[str, Any]:
    """Execute the full offline mission-day playbook on an organizer file."""
    log: list[str] = []
    log.append(f"[{_now_tag()}] Step 1: Profiling {source_file}")
    profile = profile_mission_file(source_file)

    mappings_dict = [m.to_dict() for m in profile.mappings]
    dq_summary: dict[str, Any] = {"valid": True, "duplicates_removed": 0}
    rasters: dict[str, np.ndarray] = {}

    if profile.kind == "tabular" and profile.raw_df is not None:
        log.append(f"[{_now_tag()}] Step 2: Cleaning & validating tabular data")
        cleaned = clean_dataframe(profile.raw_df, mappings=profile.mappings)
        val_summary = validate_cleaned_dataframe(cleaned.dataframe)
        out_p = Path(out_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        cleaned.save_log(out_p / "mission_cleaning_log.json")
        write_data_quality_report(cleaned.log, val_summary, out_p / "mission_quality_report.json")
        dq_summary = {
            "valid": val_summary["valid"],
            "rows_in": cleaned.log["before"]["rows"],
            "rows_out": cleaned.log["after"]["rows"],
            "duplicates_removed": cleaned.log["duplicates_removed"],
            "outliers_nulled": cleaned.log["outliers_flagged_and_nulled"],
            "imputed_counts": cleaned.log["imputed_counts"],
        }
        if {"row", "col"}.issubset(cleaned.dataframe.columns):
            rasters, _ = tabular_to_grid(cleaned.dataframe, height=64, width=64)
        mean_wspd = (
            float(cleaned.dataframe["wind_speed"].mean())
            if "wind_speed" in cleaned.dataframe
            else 5.0
        )
        mean_wdir = (
            float(cleaned.dataframe["wind_dir"].mean())
            if "wind_dir" in cleaned.dataframe
            else 225.0
        )
        mean_rh = (
            float(cleaned.dataframe["humidity"].mean())
            if "humidity" in cleaned.dataframe
            else 0.30
        )
    else:
        log.append(f"[{_now_tag()}] Step 2: Raster input detected — skipping tabular cleaning")
        mean_wspd, mean_wdir, mean_rh = 5.0, 225.0, 0.30

    # Step 3: Save mission scenario YAML
    log.append(f"[{_now_tag()}] Step 3: Writing {mission_yaml_path}")
    scenario_cfg = {
        "mission_id": mission_id,
        "source_file": str(source_file),
        "generated_at_utc": _now_tag(),
        "max_steps": max_steps,
        "ignitions": [[38, 24]],
        "wind": {"speed_mps": round(mean_wspd, 2), "dir_from_deg": round(mean_wdir, 1)},
        "fuel_moisture": round(float(np.clip(0.05 + 0.25 * mean_rh, 0.05, 0.35)), 3),
    }
    my_p = Path(mission_yaml_path)
    my_p.parent.mkdir(parents=True, exist_ok=True)
    my_p.write_text(yaml.safe_dump(scenario_cfg, sort_keys=False), encoding="utf-8")

    # Step 4: Predict ensemble burn probability map (+6h)
    log.append(f"[{_now_tag()}] Step 4: Running {n_ensemble}-member ensemble prediction (+6h)")
    sim_cfg = load_sim_config("configs/sim.yaml")
    sim = FireSim(sim_cfg, device="cpu")
    base_batch = sim.random_batch(1, seed=42)
    base_batch.wind_speed.fill_(mean_wspd)
    base_batch.wind_dir_from.fill_(mean_wdir)
    base_batch.fuel_moisture.fill_(float(scenario_cfg["fuel_moisture"]))
    if "elevation" in rasters and float(np.std(rasters["elevation"])) > 1.0:
        base_batch.elevation[0] = torch.from_numpy(rasters["elevation"])

    prob_acc = np.zeros((sim.h, sim.w), dtype=np.float32)
    ens_burned: list[float] = []
    for k in range(n_ensemble):
        gen = torch.Generator(device=sim.device).manual_seed(700 + k)
        cur = base_batch
        for _ in range(max_steps):
            cur, _ = sim.step(cur, gen)
        mask = ((cur.state[0] == BURNING) | (cur.state[0] == BURNED)).float().cpu().numpy()
        prob_acc += mask / n_ensemble
        ens_burned.append(float(mask.sum()))

    prediction = {
        "expected_burned_ha_6h": round(float(np.mean(ens_burned)), 2),
        "p10_burned_ha_6h": round(float(np.percentile(ens_burned, 10)), 2),
        "p90_burned_ha_6h": round(float(np.percentile(ens_burned, 90)), 2),
        "max_burn_prob": round(float(prob_acc.max()), 4),
    }

    # Step 5: Respond — paired comparison B0 vs B2 vs O3
    log.append(f"[{_now_tag()}] Step 5: Running paired response (B0, B2, O3 x {n_seeds} seeds)")
    strategy_kpis: dict[str, dict[str, Any]] = {}
    for sid in ("B0", "B2", "O3"):
        eps = [run_episode(sid, "nominal", 3000 + i, max_steps=max_steps) for i in range(n_seeds)]
        strategy_kpis[sid] = {
            "mean_burned_ha": round(float(np.mean([e["burned_area_ha"] for e in eps])), 2),
            "contained_rate": round(float(np.mean([e["contained"] for e in eps])), 3),
            "mean_containment_steps": round(
                float(np.mean([e["containment_step"] for e in eps])), 2
            ),
            "mean_drops": round(float(np.mean([e["drops_used"] for e in eps])), 2),
            "mean_travel_m": round(float(np.mean([e["travel_distance_m"] for e in eps])), 1),
        }
    b0_mean = max(strategy_kpis["B0"]["mean_burned_ha"], 1e-6)
    for sid, m in strategy_kpis.items():
        m["reduction_vs_B0_pct"] = round(100.0 * (b0_mean - m["mean_burned_ha"]) / b0_mean, 2)

    # Step 6: Export multi-format submission artifacts
    log.append(f"[{_now_tag()}] Step 6: Exporting HTML report, CSV, JSON, .npy, assumptions")
    report_data: dict[str, Any] = {
        "mission_id": mission_id,
        "generated_at_utc": _now_tag(),
        "source_file": str(source_file),
        "data_quality": dq_summary,
        "mappings": mappings_dict,
        "low_confidence_columns": profile.low_confidence_columns,
        "prediction": prediction,
        "strategy_kpis": strategy_kpis,
        "prob_grid_downsampled": prob_acc[::2, ::2].round(3).tolist(),
        "timestamped_log": log,
    }
    exports = export_mission_outputs(report_data, prob_acc, out_dir=out_dir)
    report_data["exports"] = exports
    return report_data
