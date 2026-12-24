"""Shared dispatch planning service used by both CLI ``plan`` and FastAPI."""

from __future__ import annotations

import math
from copy import deepcopy
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.ndimage import uniform_filter
from scipy.optimize import linear_sum_assignment

from prometheus.blackout.packets import (
    DEFAULT_RAW_DIR,
    GRID_H,
    GRID_W,
    rc_to_cell_id,
)
from prometheus.data.organiser import (
    OrganiserTerrain,
    OrganiserWeatherSummary,
    load_organiser_resources,
    load_organiser_terrain,
    load_organiser_weather,
)
from prometheus.optimisation.routing import a_star_path
from prometheus.optimisation.strategies import _downwind_head_bonus
from prometheus.services.blackout import (
    DEFAULT_CONFIG,
    FieldReport,
    compute_forecast,
    scenario_wind,
)
from prometheus.simulation.engine import FireSim, SimBatchState, load_sim_config

VALID_SCENARIOS = frozenset({"CAL01", "BLIND01", "BLIND02"})
DEFAULT_BLIND_DIR = Path("reports/blind")
UNREACHABLE_PENALTY = 1000.0
UNSAFE_PENALTY = 100.0
MAX_ROUTE_RISK = 0.25
WORK_DISTANCE_CELLS = 2.0


def _load_blackout_probs(
    scenario_id: str,
    checkpoint: int,
    raw_dir: Path,
    blind_dir: Path,
    reports: tuple[FieldReport, ...] = (),
) -> tuple[dict[str, np.ndarray], str]:
    """Return the forecast fields the planner needs and where they came from."""
    fields = (
        "p_active_now",
        "p_active_30",
        "p_active_60",
        "p_affected_now",
        "p_new_60",
        "uncertainty_now",
    )
    npz_path = blind_dir / scenario_id / f"{scenario_id}_step{checkpoint}_forecast.npz"
    if npz_path.exists() and not reports:
        data = np.load(npz_path)
        grids = {k: np.asarray(data[k], dtype=np.float32) for k in fields}
        return grids, str(npz_path.as_posix())
    if scenario_id == "CAL01" or reports:
        fc = compute_forecast(scenario_id, checkpoint, raw_dir=raw_dir, reports=reports)
        source = f"live_replay_with_{len(reports)}_field_reports" if reports else "live_replay"
        return {k: getattr(fc, k) for k in fields}, source

    raise FileNotFoundError(
        f"Saved forecast not found for {scenario_id} step {checkpoint}: {npz_path}. "
        f"Run: python prometheus.py blackout --scenario {scenario_id}"
    )


def _spread_potential(
    terrain: OrganiserTerrain, weather: OrganiserWeatherSummary, p_affected: np.ndarray
) -> np.ndarray:
    """Expected new ignitions per burning cell under the learned kernel and current wind."""
    sim = FireSim(load_sim_config(DEFAULT_CONFIG), device="cpu")

    def grid(a: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(np.asarray(a, dtype=np.float32)).unsqueeze(0)

    shape = (1, GRID_H, GRID_W)
    batch = SimBatchState(
        state=torch.zeros(shape, dtype=torch.int64),
        burn_age=torch.zeros(shape, dtype=torch.int64),
        elevation=grid(terrain.elevation_m),
        fuel_density=grid(terrain.fuel_density),
        fuel_moisture=grid(terrain.fuel_moisture),
        wind_speed=torch.full(shape, float(weather.wind_speed_mps)),
        wind_dir_from=torch.full(shape, float(weather.wind_from_deg)),
        suppression_timer=torch.zeros(shape, dtype=torch.int64),
    )
    return sim.spread_potential(batch, unburned=grid(1.0 - p_affected))[0].numpy()


def _distance_to(row: int, col: int) -> np.ndarray:
    rr, cc = np.mgrid[:GRID_H, :GRID_W]
    return np.hypot(rr - row, cc - col)


def route_risk(
    path: list[tuple[int, int]], active_by_step: np.ndarray, cells_per_step: float
) -> float:
    """Highest chance of meeting active fire on the way in, at the time the crew is there.

    ``active_by_step`` holds P(active) now, at +30 and at +60 minutes. The last cells are left out
    because crews work beside fire by design.
    """
    worst, travelled = 0.0, 0.0
    goal = path[-1]
    for prev, cell in zip([path[0], *path], path):
        travelled += math.hypot(cell[0] - prev[0], cell[1] - prev[1])
        if math.hypot(cell[0] - goal[0], cell[1] - goal[1]) <= WORK_DISTANCE_CELLS:
            break
        at = min(travelled / max(cells_per_step, 0.1) / 3.0, 2.0)  # in units of 30 minutes
        lo = min(int(at), 1)
        frac = at - lo
        p = (1 - frac) * active_by_step[(lo, *cell)] + frac * active_by_step[(lo + 1, *cell)]
        worst = max(worst, float(p))
    return worst


def recommend_recon(
    uncertainty: np.ndarray, p_new_60: np.ndarray, burnable: np.ndarray, k: int = 3
) -> list[dict[str, Any]]:
    """Cells where one more look would most reduce doubt about fire that matters soon."""
    value = uniform_filter(uncertainty * (0.5 + p_new_60), size=5, mode="constant") * burnable
    return [
        {
            "cell_id": rc_to_cell_id(r, c),
            "target": [r, c],
            "value": round(v, 4),
            "uncertainty": round(float(uncertainty[r, c]), 3),
        }
        for r, c, v in _select_candidate_cells(value, k=k, min_sep=10)
    ]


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
    strategy: str = "O4",
    raw_dir: Path = DEFAULT_RAW_DIR,
    blind_dir: Path = DEFAULT_BLIND_DIR,
    reports: tuple[FieldReport, ...] = (),
) -> dict[str, Any]:
    """Dispatch orders for ``U1``..``U6``; repeat requests are answered from memory.

    A new field report or a regenerated forecast file changes the cache key, so the plan is redone.
    """
    sid = str(scenario_id).strip().upper()
    saved = Path(blind_dir) / sid / f"{sid}_step{checkpoint}_forecast.npz"
    version = saved.stat().st_mtime_ns if saved.exists() else 0
    plan = _plan(sid, checkpoint, strategy, Path(raw_dir), Path(blind_dir), reports, version)
    return deepcopy(plan)


@lru_cache(maxsize=128)
def _plan(
    scenario_id: str,
    checkpoint: int,
    strategy: str,
    raw_dir: Path,
    blind_dir: Path,
    reports: tuple[FieldReport, ...],
    forecast_version: int,
) -> dict[str, Any]:
    """Generate dispatch orders for organiser fleet ``U1``..``U6``.

    Uses organiser ``resources.csv`` and ``terrain.csv``, Blackout forecast probabilities, and
    the scenario's own wind packets that had arrived by ``checkpoint``. The reference
    ``weather.csv`` has no wind shift, so it is only a fallback when no packet has arrived.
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
    wind = scenario_wind(sid, checkpoint, raw_dir)
    if wind is not None:
        weather = replace(
            weather, wind_speed_mps=wind.wind_speed_mps, wind_from_deg=wind.wind_from_deg
        )
    probs, prob_source = _load_blackout_probs(sid, checkpoint, raw_dir, blind_dir, reports)
    p_act, p_affected, p_new60 = (
        probs[k] for k in ("p_active_now", "p_affected_now", "p_new_60")
    )
    uncertainty = probs["uncertainty_now"]
    active_by_step = np.stack([probs["p_active_now"], probs["p_active_30"], probs["p_active_60"]])
    burnable = terrain.fuel_density > 0.01

    # O4 ranks cells by the new fire they would cause. The older O1-O3 score blends active
    # fire, +60 min risk and fuel with a bonus for the downwind head.
    base_threat = (0.55 * p_act + 0.45 * p_new60) * (0.5 + 0.5 * terrain.fuel_density) * burnable
    active_mask = (p_act >= 0.35) | (p_new60 >= 0.25)
    head_bonus = _downwind_head_bonus(active_mask, weather.wind_from_deg)
    strat = strategy.upper()
    if strat == "O4":
        potential = _spread_potential(terrain, weather, p_affected)
        caused = p_act * potential
        caused = caused / max(float(caused.max()), 1e-6)
        threat_grid = (caused + 0.25 * p_new60 * terrain.fuel_density) * burnable
    elif strat in {"O1", "O2", "O3"}:
        threat_grid = base_threat * (1.0 + 0.35 * head_bonus)
    else:
        threat_grid = base_threat
    candidates = _select_candidate_cells(threat_grid, k=max(24, len(units) * 4), min_sep=3)
    blocked = p_act >= 0.70
    ever_risky = active_by_step.max(axis=0) >= MAX_ROUTE_RISK

    orders: list[dict[str, Any]] = []
    if candidates and units:
        n_u = len(units)
        n_c = len(candidates)
        cost = np.zeros((n_u, n_c), dtype=np.float64)
        route_cache: dict[tuple[int, int], tuple[bool, float, float]] = {}
        paths: dict[tuple[int, int], list[tuple[int, int]]] = {}
        risks: dict[tuple[int, int], float] = {}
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
                risk = route_risk(route.path, active_by_step, u.speed_offroad)
                if risk >= MAX_ROUTE_RISK:
                    detour = a_star_path(
                        start=start_rc,
                        goal=(tr, tc),
                        blocked=ever_risky & (_distance_to(tr, tc) > WORK_DISTANCE_CELLS),
                        elevation_m=terrain.elevation_m,
                        cell_size_m=100.0,
                    )
                    if detour is not None:
                        route = detour
                        risk = route_risk(route.path, active_by_step, u.speed_offroad)
                risks[(i, j)] = risk
                paths[(i, j)] = route.path
                dist_cells = route.distance_m / 100.0
                eta_steps = dist_cells / max(u.speed_offroad, 0.1)
                route_cache[(i, j)] = (True, route.distance_m, route.cost)
                if strat == "B2":
                    cost[i, j] = dist_cells
                else:
                    cost[i, j] = 0.08 * eta_steps - th
                if risk >= MAX_ROUTE_RISK:
                    cost[i, j] += UNSAFE_PENALTY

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
            risk = risks.get((ui, ci), 1.0)
            held = not reachable or risk >= MAX_ROUTE_RISK
            action_type = "hold" if held else "suppress" if p_a >= p_n else "firebreak"
            reach_tag = "A*-routed" if reachable else "unreachable"
            reason = (
                f"{reach_tag}; p_active={p_a:.2f}, p_new60={p_n:.2f}, "
                f"fuel={float(terrain.fuel_density[tr, tc]):.2f}, "
                f"ETA={eta_steps:.1f} steps, route risk={risk:.0%}"
            )
            if held:
                reason = f"Held for crew safety: no route under {MAX_ROUTE_RISK:.0%} risk. {reason}"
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
                    "route_risk": round(risk, 3),
                    "eta_steps": eta_steps,
                    "capacity_cells": u.capacity,
                    "cooldown_steps": u.cooldown_steps,
                    "reason": reason,
                    "path": [list(rc) for rc in paths.get((ui, ci), [])],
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
            "weather": (
                "scenario wind packets"
                if wind is not None
                else "data/01_raw/core_reference/weather.csv"
            ),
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
        "recon_targets": recommend_recon(uncertainty, p_new60, burnable),
    }
