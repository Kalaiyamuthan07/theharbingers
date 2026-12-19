"""Hour-12 adaptation runbook ('the fog descends' surprise dataset drop).

Drops any .npz/.npy/.csv in data/05_hour12_dropzone/ through the DatasetAdapter,
runs schema alignment + data quality check, quick-finetunes the PyTorch FireUNet
checkpoint (never retraining from scratch), and writes an updated scorecard.
"""

from __future__ import annotations

import json
from pathlib import Path

from fireline.agents.coordinator import GreedyCoordinator
from fireline.config import DEFAULT_SCENARIO_CONFIG, REPO_ROOT, load_scenario
from fireline.data.loaders import get_adapter
from fireline.data.synthetic import generate_scenario
from fireline.evaluation.metrics import evaluate_comparison, save_scorecard
from fireline.predictive.train import quick_finetune
from fireline.simulation.grid import run_simulation


def main() -> None:
    dropzone = REPO_ROOT / "data" / "05_hour12_dropzone"
    candidates = [
        p for p in sorted(dropzone.iterdir())
        if p.is_file() and p.suffix.lower() in {".npz", ".npy", ".csv"}
    ]
    if not candidates:
        print(f"[hour12] No dataset files found in {dropzone}.")
        print("[hour12] Drop organiser .npz/.npy/.csv files there and re-run this script.")
        return

    src_file = candidates[0]
    print(f"[hour12] Adapting {src_file.name} via GenericTabularOrNumpyAdapter...")
    adapter = get_adapter("generic_dropzone")
    tensor_dict, dq_report = adapter.load(src_file)
    print(f"[hour12] Completeness: {dq_report['completeness_ratio']:.4f} | Imputed: {dq_report['total_imputed_cells']}")

    cfg = load_scenario(DEFAULT_SCENARIO_CONFIG)
    landscape = generate_scenario(cfg)
    # Apply adapted arrays onto landscape without touching simulation/model code
    landscape.elevation_m = tensor_dict["elevation_m"]
    landscape.slope_deg = tensor_dict["slope_deg"]
    landscape.fuel_density = tensor_dict["fuel_density"]
    landscape.fuel_moisture = tensor_dict["fuel_moisture"]
    landscape.wind_u_mps = tensor_dict["wind_u_mps"]
    landscape.wind_v_mps = tensor_dict["wind_v_mps"]
    if tensor_dict["prior_fire_mask"].sum() > 0:
        landscape.prior_fire_mask = tensor_dict["prior_fire_mask"]
    landscape.ignition_risk = tensor_dict["ignition_risk"]

    ckpt = REPO_ROOT / "data" / "04_predictions" / "fire_unet.pt"
    ft_report = quick_finetune(ckpt, tensor_dict, tensor_dict["ignition_risk"])
    print(f"[hour12] Quick-finetuned -> {ft_report['finetuned_checkpoint']} (loss {ft_report['loss_start']} -> {ft_report['loss_end']})")

    base_res = run_simulation(landscape, cfg, strategy="baseline")
    opt_res = run_simulation(landscape, cfg, strategy="greedy_optimised", coordinator=GreedyCoordinator())
    scorecard = evaluate_comparison(base_res, opt_res, predictive_metrics=ft_report, data_quality=dq_report)
    out = save_scorecard(scorecard, REPO_ROOT / "data" / "04_predictions" / "scorecard_hour12.json")
    print(f"[hour12] Updated scorecard saved -> {out}")
    print(json.dumps(scorecard["deltas"], indent=2))


if __name__ == "__main__":
    main()
