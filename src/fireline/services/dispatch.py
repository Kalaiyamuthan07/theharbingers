"""Shared dispatch planning service used by both CLI ``plan`` and FastAPI."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

from fireline.blackout.packets import (
    DEFAULT_RAW_DIR,
    GRID_H,
    GRID_W,
    rc_to_cell_id,
)
from fireline.data.organiser import (
    load_organiser_resources,
    load_organiser_terrain,
    load_organiser_weather,
)
from fireline.optimisation.routing import a_star_path
from fireline.optimisation.strategies import _downwind_head_bonus

VALID_SCENARIOS = frozenset({"CAL01", "BLIND01", "BLIND02"})
DEFAULT_BLIND_DIR = Path("reports/blind")
UNREACHABLE_PENALTY = 1000.0


def _load_blackout_probs(
    scenario_id: str,
    checkpoint: int,
    raw_dir: Path,
    blind_dir: Path,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Return ``(p_active_now, p_new_60, prob_source)`` for the given scenario and step."""
    npz_path = blind_dir / scenario_id / f"{scenario_id}_step{checkpoint}_forecast.npz"
    if npz_path.exists():
        data = np.load(npz_path)
        return (
            np.asarray(data["p_active_now"], dtype=np.float32),
            np.asarray(data["p_new_60"], dtype=np.float32),
            str(npz_path.as_posix()),
        )

    if scenario_id == "CAL01":
        from fireline.blackout.estimator import run_ensemble_estimator
        from fireline.blackout.forecast import generate_forecast
        from fireline.blackout.packets import load_packet_stream, load_terrain
        from fireline.simulation.engine import FireSim, load_sim_config

        sim = FireSim(load_sim_config("configs/cal01_fit.yaml"), device="cpu")
        terr = load_terrain(raw_dir)
        stream = load_packet_stream("CAL01", raw_dir)
        est = run_ensemble_estimator(
            sim=sim,
            stream=stream,
            terrain=terr,
            checkpoint=checkpoint,
            n_members=64,
            seed=42,
        )
        fc = generate_forecast(sim, est, seed=1042)
        return fc.p_active_now, fc.p_new_60, "computed_cal01_replay"

    raise FileNotFoundError(
        f"Saved forecast not found for {scenario_id} step {checkpoint}: {npz_path}. "
        f"Run: python fireline.py blackout --scenario {scenario_id}"
    )


def _select_candidate_cells(
    score_grid: np.ndarray,
    k: int = 24,
    min_sep: int = 3,
) -> list[tuple[int, int, float]]:
    """Select up to ``k`` spatially separated high-score target cells."""
    flat_idx = np.argsort(score_grid.ravel())[::-1]
    selected: list[tuple[int, int, float]] = []
    for idx in flat_idx:
        r = int(idx // GRID_W)
        c = int(idx % GRID_W)
        s = float(score_grid[r, c])
        if s <= 1e-4:
            break
        if any(math.hypot(r - sr, c - sc) < min_sep for sr, sc, _ in selected):
            continue
        selected.append((r, c, s))
        if len(selected) >= k:
            break
    return selected


def plan_organiser_dispatch(
    scenario_id: str,
    checkpoint: int,
    strategy: str = "O1",
    raw_dir: Path = DEFAULT_RAW_DIR,
    blind_dir: Path = DEFAULT_BLIND_DIR,
) -> dict[str, Any]:
    """Generate dispatch orders for organiser fleet ``U1``..``U6``.

    Uses organiser ``resources.csv``, ``terrain.csv``, ``weather.csv``, and
    Blackout forecast probabilities (never synthetic random grids).
    """
    sid = str(scenario_id).strip().upper()
    if sid not in VALID_SCENARIOS:
        allowed = ", ".join(sorted(VALID_SCENARIOS))
        raise ValueError(f"Unknown scenario '{scenario_id}'. Valid scenarios: {allowed}.")
    if checkpoint < 0:
        raise ValueError(f"Checkpoint step must be >= 0, got {checkpoint}.")

    units = load_organiser_resources(raw_dir)
    terrain = load_organiser_terrain(raw_dir)
    weather = load_organiser_weather(raw_dir, step=checkpoint)
    p_act, p_new60, prob_source = _load_blackout_probs(sid, checkpoint, raw_dir, blind_dir)

    # Threat score blends active fire, +60 min expansion risk, cleaned fuel load,
    # and a downwind head bonus so O1/O2/O3 target reachable cells ahead of the front.
    base_threat = (0.55 * p_act + 0.45 * p_new60) * (0.5 + 0.5 * terrain.fuel_density)
    active_mask = (p_act >= 0.35) | (p_new60 >= 0.25)
    head_bonus = _downwind_head_bonus(active_mask, weather.wind_from_deg)
    strat = strategy.upper()
    if strat in {"O1", "O2", "O3"}:
        threat_grid = base_threat * (1.0 + 0.35 * head_bonus)
    else:
        threat_grid = base_threat
    candidates = _select_candidate_cells(threat_grid, k=max(24, len(units) * 4), min_sep=3)
    blocked = p_act >= 0.70

    orders: list[dict[str, Any]] = []
    if candidates and units:
        n_u = len(units)
        n_c = len(candidates)
        cost = np.zeros((n_u, n_c), dtype=np.float64)
        route_cache: dict[tuple[int, int], tuple[bool, float, float]] = {}
        for i, u in enumerate(units):
            start_rc = (int(round(u.row)), int(round(u.col)))
            for j, (tr, tc, th) in enumerate(candidates):
                route = a_star_path(
                    start=start_rc,
                    goal=(tr, tc),
                    blocked=blocked,
                    elevation_m=terrain.elevation_m,
                    cell_size_m=100.0,
                )
                if route is None:
                    route_cache[(i, j)] = (False, float("inf"), float("inf"))
                    cost[i, j] = UNREACHABLE_PENALTY
                    continue
                dist_cells = route.distance_m / 100.0
                eta_steps = dist_cells / max(u.speed_offroad, 0.1)
                route_cache[(i, j)] = (True, route.distance_m, route.cost)
                if strat == "B2":
                    cost[i, j] = dist_cells
                else:
                    cost[i, j] = 0.08 * eta_steps - th

        row_ind, col_ind = linear_sum_assignment(cost)
        for ui, ci in zip(row_ind, col_ind):
            u = units[ui]
            tr, tc, th = candidates[ci]
            reachable, route_dist_m, route_cost = route_cache[(ui, ci)]
            if reachable:
                dist_cells = route_dist_m / 100.0
                eta_steps = round(dist_cells / max(u.speed_offroad, 0.1), 2)
                r_dist_out: float | None = round(route_dist_m, 1)
                r_cost_out: float | None = round(route_cost, 1)
            else:
                dist_cells = math.hypot(u.row - tr, u.col - tc)
                eta_steps = round(dist_cells / max(u.speed_offroad, 0.1), 2)
                r_dist_out = None
                r_cost_out = None
            p_a = float(p_act[tr, tc])
            p_n = float(p_new60[tr, tc])
            action_type = "suppress" if p_a >= p_n else "firebreak"
            reach_tag = "A*-routed" if reachable else "unreachable"
            reason = (
                f"{reach_tag}; p_active={p_a:.2f}, p_new60={p_n:.2f}, "
                f"fuel={float(terrain.fuel_density[tr, tc]):.2f}, "
                f"ETA={eta_steps:.1f} steps"
            )
            orders.append(
                {
                    "unit_id": u.unit_id,
                    "start_cell": rc_to_cell_id(int(round(u.row)), int(round(u.col))),
                    "target_cell": rc_to_cell_id(tr, tc),
                    "target": [tr, tc],
                    "action_type": action_type,
                    "threat": round(th, 4),
                    "travel_cost": round(dist_cells, 2),
                    "route_distance_m": r_dist_out,
                    "route_cost": r_cost_out,
                    "reachable": reachable,
                    "eta_steps": eta_steps,
                    "capacity_cells": u.capacity,
                    "cooldown_steps": u.cooldown_steps,
                    "reason": reason,
                }
            )

    orders.sort(key=lambda o: o["unit_id"])
    return {
        "scenario": sid,
        "checkpoint": checkpoint,
        "strategy": strategy.upper(),
        "data_source": {
            "resources": "data/01_raw/core_reference/resources.csv",
            "terrain": "data/01_raw/core_reference/terrain.csv",
            "weather": "data/01_raw/core_reference/weather.csv",
            "forecast_probs": prob_source,
            "terrain_cleaned": {
                "duplicates_removed": terrain.duplicates_removed,
                "fuel_sentinels_imputed": terrain.fuel_sentinels_imputed,
                "ft_rows_converted": terrain.ft_rows_converted,
            },
            "weather_cleaned": {
                "hour": weather.hour,
                "wind_speed_mps": weather.wind_speed_mps,
                "wind_from_deg": weather.wind_from_deg,
                "temp_c": weather.temp_c,
                "humidity_frac": weather.humidity_frac,
                "kmh_rows_converted": weather.kmh_rows_converted,
            },
        },
        "grid_shape": [GRID_H, GRID_W],
        "n_units": len(units),
        "orders": orders,
    }
