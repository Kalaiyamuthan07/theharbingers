"""Unified strategy interface `act(env_state) -> list[UnitAction]` for B0, B2, O1, O2, O3."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.ndimage import binary_dilation

from prometheus.agents.units import AgentUnit, UnitAction
from prometheus.optimisation.assignment import (
    TargetCandidate,
    hungarian_assign,
    top_k_threat_targets,
)
from prometheus.optimisation.firebreak import plan_dozer_firebreaks
from prometheus.optimisation.lookahead import compute_lookahead_threat
from prometheus.simulation.engine import BURNING, FireSim, SimBatchState


@dataclass
class StrategyContext:
    """Snapshot passed into every strategy's `act()` method."""

    step: int
    sim: FireSim
    batch: SimBatchState
    units: list[AgentUnit]
    asset_value: np.ndarray
    last_wind_dir_deg: float
    seed: int
    replan_interval: int = 2
    wind_shift_threshold_deg: float = 25.0
    p_active: np.ndarray | None = None  # chance each cell burns, when the fire is only estimated


def _wind_angle_diff(a: float, b: float) -> float:
    return abs(((a - b + 180.0) % 360.0) - 180.0)


def _downwind_head_bonus(
    active_mask: np.ndarray,
    wind_dir_from_deg: float,
) -> np.ndarray:
    """Return a [0, 1] bonus map highlighting the downwind head of the active fire."""
    h, w = active_mask.shape
    br, bc = np.where(active_mask)
    bonus = np.zeros((h, w), dtype=np.float32)
    if len(br) == 0:
        return bonus
    cr = float(br.mean())
    cc = float(bc.mean())
    # Wind blows FROM wind_dir_from_deg -> travels TOWARD (wind_dir_from_deg + 180)
    # Grid convention matches terrain.csv (y_m = r * 100): +r = north, +c = east.
    to_rad = np.deg2rad((wind_dir_from_deg + 180.0) % 360.0)
    dr_wind = np.cos(to_rad)
    dc_wind = np.sin(to_rad)
    proj = (br - cr) * dr_wind + (bc - cc) * dc_wind
    span = max(float(proj.max() - proj.min()), 1.0)
    norm = np.clip((proj - proj.min()) / span, 0.0, 1.0)
    bonus[br, bc] = norm.astype(np.float32)
    return bonus


def _active_perimeter(state_np: np.ndarray) -> np.ndarray:
    """Return burning cells adjacent to unburned fuel (fall back to all burning cells)."""
    burning = state_np == BURNING
    unburned = state_np == 0
    perimeter = burning & binary_dilation(unburned)
    return perimeter if np.any(perimeter) else burning


def _fleet_aware_targets(
    active_mask: np.ndarray,
    threat_map: np.ndarray,
    units: list[AgentUnit],
    top_k: int = 24,
    min_spacing: float = 1.5,
) -> list[TargetCandidate]:
    """Select spatially diverse active perimeter cells balancing threat and unit reachability."""
    from prometheus.optimisation.assignment import TargetCandidate

    rows, cols = np.where(active_mask)
    if len(rows) == 0:
        return []
    avail = [u for u in units if u.is_available and u.unit_type != "bulldozer"]
    if not avail:
        return top_k_threat_targets(active_mask, threat_map, top_k=top_k, min_spacing=min_spacing)

    # Always seed each available unit's closest active perimeter cell so units never stall
    selected: list[TargetCandidate] = []
    for u in avail:
        dists = np.hypot(rows - u.row, cols - u.col)
        idx = int(np.argmin(dists))
        r, c = int(rows[idx]), int(cols[idx])
        if all(np.hypot(r - s.row, c - s.col) >= min_spacing for s in selected):
            selected.append(TargetCandidate(r, c, float(threat_map[r, c])))

    # Add highest threat-to-distance perimeter cells around the fleet
    min_dists = np.min(
        np.stack([np.hypot(rows - u.row, cols - u.col) for u in avail], axis=0), axis=0
    )
    scores = threat_map[rows, cols] / (1.0 + 0.08 * min_dists)
    order = np.argsort(-scores)
    for idx in order:
        r, c = int(rows[idx]), int(cols[idx])
        if all(np.hypot(r - s.row, c - s.col) >= min_spacing for s in selected):
            selected.append(TargetCandidate(r, c, float(threat_map[r, c])))
            if len(selected) >= top_k:
                break
    return selected


class Strategy:
    strategy_id: str = "base"

    def act(self, ctx: StrategyContext) -> list[UnitAction]:
        raise NotImplementedError


class B0NoAction(Strategy):
    strategy_id = "B0"

    def act(self, ctx: StrategyContext) -> list[UnitAction]:
        return []


class B2NearestFrontGreedy(Strategy):
    strategy_id = "B2"

    def act(self, ctx: StrategyContext) -> list[UnitAction]:
        burning = ctx.batch.state[0].cpu().numpy() == BURNING
        br, bc = np.where(burning)
        if len(br) == 0:
            return []
        actions: list[UnitAction] = []
        for u in ctx.units:
            if not u.is_available or u.unit_type == "bulldozer":
                continue
            dists = np.hypot(br - u.row, bc - u.col)
            idx = int(np.argmin(dists))
            r, c = int(br[idx]), int(bc[idx])
            actions.append(
                UnitAction(
                    unit_id=u.unit_id,
                    target_row=r,
                    target_col=c,
                    action_type="suppress",
                    reason=f"B2 nearest front (dist={dists[idx]:.2f} cells)",
                    threat=0.5,
                    travel_cost=round(float(dists[idx]) / max(u.speed_offroad, 0.5), 3),
                )
            )
        return actions


class O1RiskHungarian(Strategy):
    strategy_id = "O1"

    def __init__(self, travel_cost_weight: float = 0.85, top_k: int = 24) -> None:
        self.travel_cost_weight = travel_cost_weight
        self.top_k = top_k

    def act(self, ctx: StrategyContext) -> list[UnitAction]:
        state_np = ctx.batch.state[0].cpu().numpy()
        active_mask = _active_perimeter(state_np)
        wdir = float(ctx.batch.wind_dir_from[0, 0, 0].item())
        head_bonus = _downwind_head_bonus(active_mask, wdir)
        probs = ctx.sim.compute_ignition_probs(ctx.batch)[0].cpu().numpy()
        # Combine perimeter urgency, downwind head-of-fire, ignition risk, and assets
        threat_map = (
            0.35 * active_mask.astype(np.float32)
            + 0.35 * head_bonus
            + 0.20 * probs
            + 0.10 * ctx.asset_value
        )
        targets = _fleet_aware_targets(
            active_mask, threat_map, ctx.units, top_k=self.top_k, min_spacing=1.5
        )
        return hungarian_assign(ctx.units, targets, travel_cost_weight=self.travel_cost_weight)


class O2LookAheadHungarian(Strategy):
    strategy_id = "O2"

    def __init__(
        self,
        horizon_steps: int = 6,
        travel_cost_weight: float = 0.80,
        top_k: int = 24,
    ) -> None:
        self.horizon_steps = horizon_steps
        self.travel_cost_weight = travel_cost_weight
        self.top_k = top_k
        self._cached_threat: np.ndarray | None = None

    def act(self, ctx: StrategyContext) -> list[UnitAction]:
        cur_wdir = float(ctx.batch.wind_dir_from[0, 0, 0].item())
        wind_shifted = _wind_angle_diff(cur_wdir, ctx.last_wind_dir_deg) >= (
            ctx.wind_shift_threshold_deg
        )
        should_replan = (
            self._cached_threat is None
            or wind_shifted
            or (ctx.step % max(1, ctx.replan_interval) == 0)
        )
        if should_replan:
            self._cached_threat = compute_lookahead_threat(
                sim=ctx.sim,
                batch=ctx.batch,
                asset_value=ctx.asset_value,
                horizon_steps=self.horizon_steps,
                n_rollouts=3,
                seed=ctx.seed + ctx.step * 17,
            )
        state_np = ctx.batch.state[0].cpu().numpy()
        active_mask = _active_perimeter(state_np)
        head_bonus = _downwind_head_bonus(active_mask, cur_wdir)
        combined = 0.65 * self._cached_threat + 0.35 * head_bonus
        targets = _fleet_aware_targets(
            active_mask, combined, ctx.units, top_k=self.top_k, min_spacing=1.5
        )
        return hungarian_assign(ctx.units, targets, travel_cost_weight=self.travel_cost_weight)


class O3FirebreakLookAhead(O2LookAheadHungarian):
    strategy_id = "O3"

    def __init__(
        self,
        horizon_steps: int = 6,
        travel_cost_weight: float = 0.75,
        top_k: int = 24,
        lead_distance_cells: float = 4.0,
    ) -> None:
        super().__init__(
            horizon_steps=horizon_steps,
            travel_cost_weight=travel_cost_weight,
            top_k=top_k,
        )
        self.lead_distance_cells = lead_distance_cells

    def act(self, ctx: StrategyContext) -> list[UnitAction]:
        actions = super().act(ctx)
        state_np = ctx.batch.state[0].cpu().numpy()
        wdir = float(ctx.batch.wind_dir_from[0, 0, 0].item())
        dozer_actions = plan_dozer_firebreaks(
            units=ctx.units,
            state_grid=state_np,
            wind_dir_from_deg=wdir,
            lead_distance_cells=self.lead_distance_cells,
        )
        return actions + dozer_actions


class O4SpreadCutting(Strategy):
    """Send crews to the burning cells that would light the most new fire before burning out."""

    strategy_id = "O4"

    def __init__(self, travel_cost_weight: float = 0.85, top_k: int = 24) -> None:
        self.travel_cost_weight = travel_cost_weight
        self.top_k = top_k

    def act(self, ctx: StrategyContext) -> list[UnitAction]:
        active_mask = _active_perimeter(ctx.batch.state[0].cpu().numpy())
        if not active_mask.any():
            return []
        steps_left = (ctx.sim.burn_dur - ctx.batch.burn_age).clamp_min(0)
        caused = (ctx.sim.spread_potential(ctx.batch) * steps_left)[0].cpu().numpy()
        if ctx.p_active is not None:
            caused = caused * ctx.p_active  # likely fire outranks a guess of equal consequence
        threat = (caused / max(float(caused[active_mask].max()), 1e-6)).astype(np.float32)
        targets = _fleet_aware_targets(
            active_mask, threat, ctx.units, top_k=self.top_k, min_spacing=1.5
        )
        return hungarian_assign(ctx.units, targets, travel_cost_weight=self.travel_cost_weight)


def make_strategy(strategy_id: str, cfg: dict[str, Any] | None = None) -> Strategy:
    sid = strategy_id.upper()
    if sid == "B0":
        return B0NoAction()
    if sid == "B2":
        return B2NearestFrontGreedy()
    if sid == "O1":
        return O1RiskHungarian()
    if sid == "O2":
        return O2LookAheadHungarian()
    if sid == "O3":
        return O3FirebreakLookAhead()
    if sid == "O4":
        return O4SpreadCutting()
    raise KeyError(f"Unknown strategy '{strategy_id}'. Expected one of B0, B2, O1, O2, O3, O4.")
