"""Paired multi-seed robustness suite across environmental & fleet perturbations."""

from __future__ import annotations

import csv
import json
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np
import torch

from prometheus.agents.units import AgentUnit, load_fleet
from prometheus.optimisation.strategies import StrategyContext, make_strategy
from prometheus.simulation.engine import (
    BURNED,
    BURNING,
    FIREBREAK,
    UNBURNED,
    FireSim,
    SimBatchState,
    load_sim_config,
)

PERTURBATIONS: tuple[str, ...] = (
    "nominal",
    "wind_shift_90deg",
    "humidity_drop",
    "wind_spike",
    "second_ignition",
    "unit_loss",
)


def _apply_perturbation(
    perturbation: str,
    step: int,
    batch: SimBatchState,
    units: list[AgentUnit],
) -> None:
    if step != 10:
        return
    if perturbation == "wind_shift_90deg":
        batch.wind_dir_from = (batch.wind_dir_from + 90.0) % 360.0
    elif perturbation == "humidity_drop":
        batch.fuel_moisture = (batch.fuel_moisture * 0.5).clamp_min(0.03)
    elif perturbation == "wind_spike":
        batch.wind_speed = batch.wind_speed + 6.0
    elif perturbation == "second_ignition":
        if batch.state[0, 20, 44] == UNBURNED:
            batch.state[0, 20:22, 44:46] = BURNING
    elif perturbation == "unit_loss":
        for u in units:
            if not u.disabled and u.unit_type != "bulldozer":
                u.disabled = True
                break


def _move_and_apply(
    unit: AgentUnit,
    target_r: int,
    target_c: int,
    action_type: str,
    batch: SimBatchState,
    supp_duration: int,
) -> None:
    h, w = batch.state.shape[1], batch.state.shape[2]
    dr = target_r - unit.row
    dc = target_c - unit.col
    dist = float(np.hypot(dr, dc))
    speed = unit.speed_offroad
    if dist > 1e-6:
        step_d = min(dist, speed)
        nr = float(np.clip(unit.row + (dr / dist) * step_d, 0, h - 1))
        nc = float(np.clip(unit.col + (dc / dist) * step_d, 0, w - 1))
        # Units cannot enter burning cells
        if int(batch.state[0, int(round(nr)), int(round(nc))].item()) != BURNING:
            unit.row, unit.col = nr, nc
            unit.travel_cells += step_d

    if float(np.hypot(target_r - unit.row, target_c - unit.col)) <= max(1.5, unit.action_radius):
        rad = unit.action_radius
        r0, r1 = max(0, target_r - rad), min(h, target_r + rad + 1)
        c0, c1 = max(0, target_c - rad), min(w, target_c + rad + 1)
        if action_type == "firebreak":
            region = batch.state[0, r0:r1, c0:c1]
            region[region == UNBURNED] = FIREBREAK
            unit.record_action()
        elif action_type == "suppress":
            batch.suppression_timer[0, r0:r1, c0:c1] = supp_duration
            region = batch.state[0, r0:r1, c0:c1]
            # Direct knock-down on targeted burning cells
            region[region == BURNING] = BURNED
            unit.record_action()


def run_episode(
    strategy_id: str,
    perturbation: str,
    seed: int,
    max_steps: int = 36,
    sim_cfg_path: str | Path = "configs/sim.yaml",
    agents_cfg_path: str | Path = "configs/agents.yaml",
) -> dict[str, Any]:
    """Run one deterministic paired episode and return per-run KPIs."""
    sim_cfg = load_sim_config(sim_cfg_path)
    sim = FireSim(sim_cfg, device="cpu")
    gen = torch.Generator(device=sim.device).manual_seed(seed)
    batch = sim.random_batch(1, seed=seed)
    units = load_fleet(agents_cfg_path)
    strat = make_strategy(strategy_id)
    asset_value = np.full((sim.h, sim.w), 0.5, dtype=np.float32)
    asset_value[24:40, 24:40] = 1.0  # high-value settlement zone

    last_wdir = float(batch.wind_dir_from[0, 0, 0].item())
    supp_dur = int(sim_cfg["physics"]["suppression_duration_steps"])
    containment_step: int | None = None

    for step in range(max_steps):
        _apply_perturbation(perturbation, step, batch, units)
        for u in units:
            u.tick()

        ctx = StrategyContext(
            step=step,
            sim=sim,
            batch=batch,
            units=units,
            asset_value=asset_value,
            last_wind_dir_deg=last_wdir,
            seed=seed,
        )
        actions = strat.act(ctx)
        last_wdir = float(batch.wind_dir_from[0, 0, 0].item())
        by_id = {u.unit_id: u for u in units}
        for act in actions:
            u = by_id.get(act.unit_id)
            if u and u.is_available:
                _move_and_apply(u, act.target_row, act.target_col, act.action_type, batch, supp_dur)

        batch, _ = sim.step(batch, gen)
        if int((batch.state[0] == BURNING).sum().item()) == 0 and containment_step is None:
            containment_step = step + 1
            break

    final_state = batch.state[0].cpu().numpy()
    burned_mask = (final_state == BURNING) | (final_state == BURNED)
    burned_ha = float(burned_mask.sum())
    assets_lost = float(asset_value[burned_mask].sum())
    drops = sum(u.drops_used for u in units)
    travel_m = sum(u.travel_cells for u in units) * sim.cell_size_m
    return {
        "strategy": strategy_id,
        "perturbation": perturbation,
        "seed": seed,
        "burned_area_ha": burned_ha,
        "assets_lost": round(assets_lost, 2),
        "contained": containment_step is not None,
        "containment_step": containment_step if containment_step is not None else max_steps,
        "drops_used": drops,
        "travel_distance_m": round(travel_m, 1),
    }


def run_robustness_suite(
    strategies: tuple[str, ...] = ("B0", "B2", "O1", "O2", "O3", "O4"),
    perturbations: tuple[str, ...] = PERTURBATIONS,
    n_seeds: int = 8,
    base_seed: int = 2000,
    max_steps: int = 36,
    out_dir: str | Path = "reports",
    workers: int = 1,
) -> dict[str, Any]:
    """Run paired strategies across all perturbations and save JSON + CSV reports."""
    rows: list[dict[str, Any]] = []
    summary: dict[str, dict[str, Any]] = {}

    jobs = [
        (sid, pert, base_seed + i, max_steps)
        for pert in perturbations
        for sid in strategies
        for i in range(n_seeds)
    ]
    if workers > 1:
        with get_context("spawn").Pool(workers) as pool:
            results = pool.starmap(run_episode, jobs, chunksize=4)
    else:
        results = [run_episode(*job) for job in jobs]
    episodes = iter(results)

    for pert in perturbations:
        summary[pert] = {}
        for sid in strategies:
            ep_results = [next(episodes) for _ in range(n_seeds)]
            rows.extend(ep_results)
            b_arr = np.array([r["burned_area_ha"] for r in ep_results], dtype=np.float64)
            c_arr = np.array([r["containment_step"] for r in ep_results], dtype=np.float64)
            summary[pert][sid] = {
                "mean_burned_ha": round(float(b_arr.mean()), 2),
                "mean_containment_steps": round(float(c_arr.mean()), 2),
                "contained_rate": round(float(np.mean([r["contained"] for r in ep_results])), 3),
                "mean_drops": round(float(np.mean([r["drops_used"] for r in ep_results])), 2),
                "mean_travel_m": round(
                    float(np.mean([r["travel_distance_m"] for r in ep_results])), 1
                ),
            }

        b0_mean = max(summary[pert].get("B0", {}).get("mean_burned_ha", 1.0), 1e-6)
        for sid in strategies:
            mean_ha = summary[pert][sid]["mean_burned_ha"]
            summary[pert][sid]["reduction_vs_B0_pct"] = round(
                100.0 * (b0_mean - mean_ha) / b0_mean, 2
            )

    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    json_path = out_p / "robustness_results.json"
    csv_path = out_p / "robustness_results.csv"
    payload = {"is_synthetic": True, "n_seeds": n_seeds, "max_steps": max_steps, "summary": summary}
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    return payload
