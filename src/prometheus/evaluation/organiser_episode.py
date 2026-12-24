"""Closed-loop containment episode on organiser terrain, weather and crews U1-U6."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np
import torch

from prometheus.data.organiser import load_organiser_resources
from prometheus.optimisation.strategies import StrategyContext, make_strategy
from prometheus.simulation.engine import BURNED, BURNING, SUPPRESSED, FireSim, SimBatchState


def ever_burned(state: np.ndarray) -> np.ndarray:
    """Cells that have burned, including ones crews put out (those are lost area too)."""
    return np.isin(state, (BURNING, BURNED, SUPPRESSED))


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
    wind_shift: tuple[int, float] | None = None,
    planner_sim: FireSim | None = None,
    n_units: int | None = None,
    frames: list[dict[str, Any]] | None = None,
    observer_factory: Callable[[tuple[int, int]], Any] | None = None,
) -> dict[str, float]:
    """Run one episode and return its KPIs.

    Crews start at their organiser stations, wait ``detection_delay_steps``, then drive at their
    listed speed. ``planner_sim`` lets crews plan with a different fire model than the real fire.
    ``observer_factory`` hides the true fire: crews plan on what the observer estimates.
    Pass a list as ``frames`` to record the grid and crew positions at every step.
    """
    rng = np.random.default_rng(seed)
    h, w = sim.h, sim.w
    units = load_organiser_resources()[:n_units]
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

    def record() -> None:
        if frames is not None:
            crews = [{"id": u.unit_id, "type": u.unit_type, "r": u.row, "c": u.col} for u in units]
            frames.append({"state": batch.state[0].cpu().numpy().copy(), "units": crews})

    record()
    observer = observer_factory((ir, ic)) if observer_factory else None
    wasted = 0
    drops_used = 0
    total_travel_cells = 0.0
    containment_step: int | None = None
    wind_before = wind_from_deg
    for step in range(max_steps):
        if wind_shift is not None and step == wind_shift[0]:
            wind_from_deg = (wind_from_deg + wind_shift[1]) % 360.0
            batch.wind_dir_from.fill_(wind_from_deg)
        if observer is not None:
            observer.measure(step, batch)
        if step >= detection_delay_steps:
            for u in units:
                u.tick()
            seen = batch if observer is None else observer.estimate(step, batch, units)
            ctx = StrategyContext(
                step=step,
                sim=planner_sim or sim,
                batch=seen,
                units=units,
                asset_value=asset_val,
                last_wind_dir_deg=wind_before,
                seed=seed,
                p_active=None if observer is None else observer.p_seen,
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
                if observer is not None and int(batch.state[0, tr, tc].item()) != BURNING:
                    wasted += 1  # the crew arrives, sees no fire and keeps its load
                    continue
                if act.action_type == "suppress":
                    batch.suppression_timer[0, tr, tc] = max(
                        int(batch.suppression_timer[0, tr, tc].item()), u.suppress_duration_steps
                    )
                    if int(batch.state[0, tr, tc].item()) == BURNING:
                        batch.state[0, tr, tc] = SUPPRESSED
                        if observer is not None:
                            observer.treated_cell(step, tr, tc)
                else:
                    batch.state[0, tr, tc] = 4
                u.record_action()
                drops_used += 1
            wind_before = wind_from_deg
        batch, _ = sim.step(batch, gen)
        if containment_step is None and not bool((batch.state == BURNING).any()):
            containment_step = step + 1
        record()

    st_np = batch.state[0].cpu().numpy()
    burned_ha = float(ever_burned(st_np).sum())
    return {
        "burned_area_ha": burned_ha,
        "drops_used": float(drops_used),
        "false_callouts": float(wasted),
        "travel_km": round(total_travel_cells * 0.1, 3),
        "contained": 0.0 if containment_step is None else 1.0,
        # Uncontained runs are censored at the simulated horizon.
        "containment_min": 10.0 * (max_steps if containment_step is None else containment_step),
    }
