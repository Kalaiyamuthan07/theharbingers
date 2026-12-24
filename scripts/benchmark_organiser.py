"""Item 2 benchmark: paired 100-seed organiser dispatch with detection delay & travel time.

Units start at their organiser ``resources.csv`` positions (U1-U6), wait through
``detection_delay_steps`` before dispatch begins, and must physically travel cell-by-cell
at ``speed_m_per_min`` before applying suppression or cutting a firebreak.
"""

from __future__ import annotations

import argparse
import json
import sys
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from prometheus.data.organiser import (
    load_organiser_terrain,
    load_organiser_weather,
)
from prometheus.evaluation.organiser_episode import run_organiser_episode
from prometheus.evaluation.stats import bootstrap_ci
from prometheus.simulation.engine import FireSim, load_sim_config

CONDITIONS: dict[str, tuple[int, float] | None] = {
    "steady_wind": None,
    # Same size of turn as the CAL01 / BLIND shifts, arriving after crews are committed.
    "wind_shift_120deg": (12, 120.0),
    # Crews plan with the old hand-written formula while the fire follows the learned kernel.
    "wrong_planner_model": None,
}


def _job(job: tuple[str, str, int, int, int, int | None]) -> dict[str, object]:
    condition, strategy_id, seed, max_steps, delay, n_units = job
    torch.set_num_threads(1)
    terr = load_organiser_terrain()
    wx = load_organiser_weather(step=18)
    planner_sim = None
    if condition == "wrong_planner_model":
        cfg = load_sim_config("configs/cal01_fit.yaml")
        del cfg["physics"]["transition_kernel"]
        planner_sim = FireSim(cfg, device="cpu")
    res = run_organiser_episode(
        sim=FireSim(load_sim_config("configs/cal01_fit.yaml"), device="cpu"),
        terr_elev=terr.elevation_m,
        terr_fuel=terr.fuel_density,
        terr_moist=terr.fuel_moisture,
        wind_mps=wx.wind_speed_mps,
        wind_from_deg=wx.wind_from_deg,
        strategy_id=strategy_id,
        seed=seed,
        max_steps=max_steps,
        detection_delay_steps=delay,
        wind_shift=CONDITIONS[condition],
        planner_sim=planner_sim,
        n_units=n_units,
    )
    return {
        "condition": condition,
        "strategy": strategy_id,
        "seed": seed,
        "n_units": n_units,
        **res,
    }


def summarise(rows: list[dict[str, object]], strategies: list[str], seed: int) -> dict[str, object]:
    def col(sid: str, key: str) -> np.ndarray:
        mine = sorted((r for r in rows if r["strategy"] == sid), key=lambda r: r["seed"])
        return np.array([float(r[key]) for r in mine])

    b0, b2 = col("B0", "burned_area_ha"), col("B2", "burned_area_ha")
    summary: dict[str, object] = {}
    for sid in strategies:
        ba = col(sid, "burned_area_ha")
        entry: dict[str, object] = {
            "burned_area_ha": bootstrap_ci(ba, seed=seed),
            "burned_area_median_ha": round(float(np.median(ba)), 1),
            "containment_min": bootstrap_ci(col(sid, "containment_min"), seed=seed),
            "contained_rate": round(float(col(sid, "contained").mean()), 3),
            "drops_used": bootstrap_ci(col(sid, "drops_used"), seed=seed),
            "travel_km": bootstrap_ci(col(sid, "travel_km"), seed=seed),
            "reduction_vs_B0_pct": round(float((1 - ba.mean() / max(b0.mean(), 1e-6)) * 100), 2),
        }
        if sid != "B2":
            diff = ba - b2
            p_val = 1.0 if np.allclose(diff, 0.0) else float(wilcoxon(diff).pvalue)
            entry["diff_vs_B2_ha"] = bootstrap_ci(diff, seed=seed)
            entry["wilcoxon_p_vs_B2"] = float(f"{p_val:.3g}")
            entry["seeds_worse_than_B2"] = int((diff > 0).sum())
        summary[sid] = entry
    return summary


def write_fleet_curve(rows: list[dict[str, object]], args: argparse.Namespace) -> None:
    """Save burned area against crews available (U1..Un, strategy O4)."""
    curve = []
    for n in sorted({int(r["n_units"]) for r in rows}):
        mine = [r for r in rows if r["n_units"] == n]
        burned = [float(r["burned_area_ha"]) for r in mine]
        curve.append(
            {
                "n_units": n,
                "burned_area_ha": round(float(np.mean(burned)), 1),
                "burned_area_ci": bootstrap_ci(burned, seed=args.base_seed),
                "contained_rate": round(float(np.mean([float(r["contained"]) for r in mine])), 3),
            }
        )
    payload = {
        "curve": curve,
        "strategy": "O4",
        "n_seeds": args.n_seeds,
        "max_steps": args.max_steps,
        "is_synthetic": True,
        "note": "Generated ignitions on organiser terrain, weather and units U1..Un.",
    }
    Path(args.fleet_out).write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-seeds", type=int, default=100)
    parser.add_argument("--base-seed", type=int, default=2000)
    parser.add_argument("--max-steps", type=int, default=30)
    parser.add_argument("--detection-delay-steps", type=int, default=4)
    parser.add_argument("--strategies", default="B0,B2,O1,O2,O4")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--out", default="reports/benchmark_organiser.json")
    parser.add_argument("--fleet-out", default="reports/pareto_results.json")
    args = parser.parse_args()

    strategies = [s.strip().upper() for s in args.strategies.split(",") if s.strip()]
    seeds = [args.base_seed + i for i in range(args.n_seeds)]
    jobs = [
        (cond, sid, seed, args.max_steps, args.detection_delay_steps, None)
        for cond in CONDITIONS
        for sid in strategies
        for seed in seeds
    ]
    fleet_jobs = [
        ("steady_wind", "O4", seed, args.max_steps, args.detection_delay_steps, n)
        for n in range(1, 6)
        for seed in seeds
    ]
    with get_context("spawn").Pool(args.workers) as pool:
        rows = pool.map(_job, jobs + fleet_jobs, chunksize=5)
    fleet_rows, rows = rows[len(jobs) :], rows[: len(jobs)]
    full_fleet = [
        {**r, "n_units": 6}
        for r in rows
        if r["strategy"] == "O4" and r["condition"] == "steady_wind"
    ]
    write_fleet_curve(fleet_rows + full_fleet, args)

    by_condition = {
        cond: summarise([r for r in rows if r["condition"] == cond], strategies, args.base_seed)
        for cond in CONDITIONS
    }
    wx = load_organiser_weather(step=18)
    out = {
        "is_synthetic_ignition": True,
        "uses_organiser_resources_terrain_weather": True,
        "spread_model": "learned transition kernel (configs/cal01_fit.yaml)",
        "rock_cells_burnable": False,
        "detection_delay_steps": args.detection_delay_steps,
        "enforces_travel_time": True,
        "n_seeds": args.n_seeds,
        "base_seed": args.base_seed,
        "max_steps": args.max_steps,
        "strategies": strategies,
        "weather_used": {
            "hour": wx.hour,
            "wind_speed_mps": wx.wind_speed_mps,
            "wind_from_deg": wx.wind_from_deg,
        },
        "summary": by_condition["steady_wind"],
        "conditions": by_condition,
        "strategy_tuning_seeds": "O4 was designed on seeds 5000..5059, never on these seeds",
        "burned_area_definition": "every cell that ever burned, including suppressed cells",
        "note": "containment_min is censored at the horizon for runs that were never contained.",
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
