"""Item 2 benchmark: paired 100-seed organiser dispatch with detection delay & travel time.

Units start at their organiser ``resources.csv`` positions (U1-U6), wait through
``detection_delay_steps`` before dispatch begins, and must physically travel cell-by-cell
at ``speed_m_per_min`` before applying suppression or cutting a firebreak.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fireline.data.organiser import (
    load_organiser_resources,
    load_organiser_terrain,
    load_organiser_weather,
)
from fireline.evaluation.stats import bootstrap_ci
from fireline.optimisation.strategies import StrategyContext, make_strategy
from fireline.simulation.engine import BURNED, BURNING, FireSim, SimBatchState, load_sim_config


def run_organiser_episode(
    sim: FireSim,
    terr_elev: np.ndarray,
    terr_fuel: np.ndarray,
    terr_moist: np.ndarray,
    wind_mps: float,
    wind_from_deg: float,
    strategy_id: str,
    seed: int,
    max_steps: int,
    detection_delay_steps: int = 4,
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    h, w = sim.h, sim.w
    units = load_organiser_resources()
    state = torch.zeros((1, h, w), dtype=torch.int64, device=sim.device)
    ir = int(rng.integers(18, h - 18))
    ic = int(rng.integers(18, w - 18))
    state[0, ir : ir + 2, ic : ic + 2] = BURNING

    batch = SimBatchState(
        state=state,
        burn_age=torch.zeros((1, h, w), dtype=torch.int64, device=sim.device),
        elevation=torch.from_numpy(terr_elev).unsqueeze(0).to(sim.device),
        fuel_density=torch.from_numpy(terr_fuel).unsqueeze(0).to(sim.device),
        fuel_moisture=torch.from_numpy(terr_moist).unsqueeze(0).to(sim.device),
        wind_speed=torch.full((1, h, w), wind_mps, dtype=torch.float32, device=sim.device),
        wind_dir_from=torch.full((1, h, w), wind_from_deg, dtype=torch.float32, device=sim.device),
        suppression_timer=torch.zeros((1, h, w), dtype=torch.int64, device=sim.device),
    )

    asset_val = np.full((h, w), 0.5, dtype=np.float32)
    asset_val[20:44, 20:44] = 1.0
    strat = make_strategy(strategy_id)
    gen = torch.Generator(device=sim.device).manual_seed(seed + 1000)

    drops_used = 0
    total_travel_cells = 0.0
    for step in range(max_steps):
        if step >= detection_delay_steps:
            for u in units:
                u.tick()
            ctx = StrategyContext(
                step=step,
                sim=sim,
                batch=batch,
                units=units,
                asset_value=asset_val,
                last_wind_dir_deg=wind_from_deg,
                seed=seed,
            )
            actions = strat.act(ctx)
            for act in actions:
                u = next((x for x in units if x.unit_id == act.unit_id), None)
                if u is None or not u.is_available:
                    continue
                if act.action_type not in {"suppress", "firebreak"}:
                    continue
                tr, tc = act.target_row, act.target_col
                if not (0 <= tr < h and 0 <= tc < w):
                    continue
                # Enforce physical multi-step travel from unit's current position.
                dist = math.hypot(tr - u.row, tc - u.col)
                step_move = min(dist, max(u.speed_offroad, 0.1))
                if dist > 1e-6:
                    u.row += (tr - u.row) * (step_move / dist)
                    u.col += (tc - u.col) * (step_move / dist)
                    total_travel_cells += step_move
                remaining = math.hypot(tr - u.row, tc - u.col)
                if remaining > u.action_radius:
                    continue
                if act.action_type == "suppress":
                    batch.suppression_timer[0, tr, tc] = max(
                        int(batch.suppression_timer[0, tr, tc].item()), u.suppress_duration_steps
                    )
                    if int(batch.state[0, tr, tc].item()) == BURNING:
                        batch.state[0, tr, tc] = 3
                else:
                    batch.state[0, tr, tc] = 4
                u.record_action()
                drops_used += 1
        batch, _ = sim.step(batch, gen)

    st_np = batch.state[0].cpu().numpy()
    burned_ha = float(((st_np == BURNING) | (st_np == BURNED)).sum())
    return {
        "burned_area_ha": burned_ha,
        "drops_used": float(drops_used),
        "travel_km": round(total_travel_cells * 0.1, 3),
        "contained": 1.0 if int((st_np == BURNING).sum()) == 0 else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-seeds", type=int, default=100)
    parser.add_argument("--base-seed", type=int, default=2000)
    parser.add_argument("--max-steps", type=int, default=30)
    parser.add_argument("--detection-delay-steps", type=int, default=4)
    parser.add_argument("--strategies", default="B0,B2,O1")
    parser.add_argument("--out", default="reports/benchmark_organiser.json")
    args = parser.parse_args()

    sim = FireSim(load_sim_config("configs/cal01_fit.yaml"), device="cpu")
    terr = load_organiser_terrain()
    wx = load_organiser_weather(step=18)
    strategies = [s.strip().upper() for s in args.strategies.split(",") if s.strip()]
    seeds = [args.base_seed + i for i in range(args.n_seeds)]

    per_strat: dict[str, list[dict[str, float]]] = {}
    for sid in strategies:
        per_strat[sid] = [
            run_organiser_episode(
                sim=sim,
                terr_elev=terr.elevation_m,
                terr_fuel=terr.fuel_density,
                terr_moist=terr.fuel_moisture,
                wind_mps=wx.wind_speed_mps,
                wind_from_deg=wx.wind_from_deg,
                strategy_id=sid,
                seed=s,
                max_steps=args.max_steps,
                detection_delay_steps=args.detection_delay_steps,
            )
            for s in seeds
        ]

    b0_arr = np.array([r["burned_area_ha"] for r in per_strat["B0"]])
    b2_arr = np.array([r["burned_area_ha"] for r in per_strat["B2"]])
    summary: dict[str, dict[str, object]] = {}
    for sid in strategies:
        ba = np.array([r["burned_area_ha"] for r in per_strat[sid]])
        dr = np.array([r["drops_used"] for r in per_strat[sid]])
        tr = np.array([r["travel_km"] for r in per_strat[sid]])
        ct = np.array([r["contained"] for r in per_strat[sid]])
        entry: dict[str, object] = {
            "burned_area_ha": bootstrap_ci(ba.tolist(), seed=args.base_seed),
            "drops_used": bootstrap_ci(dr.tolist(), seed=args.base_seed),
            "travel_km": bootstrap_ci(tr.tolist(), seed=args.base_seed),
            "contained_rate": round(float(ct.mean()), 3),
            "reduction_vs_B0_pct": round(
                float((b0_arr.mean() - ba.mean()) / max(b0_arr.mean(), 1e-6) * 100), 2
            ),
        }
        if sid != "B2":
            diff = ba - b2_arr
            p_val = 1.0 if np.allclose(diff, 0.0) else float(wilcoxon(diff).pvalue)
            entry["diff_vs_B2_ha"] = bootstrap_ci(diff.tolist(), seed=args.base_seed)
            entry["wilcoxon_p_vs_B2"] = round(p_val, 6)
        summary[sid] = entry

    out = {
        "is_synthetic_ignition": True,
        "uses_organiser_resources_terrain_weather": True,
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
        "summary": summary,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
