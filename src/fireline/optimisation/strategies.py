"""Unified strategy interface `act(env_state) -> list[UnitAction]` for B0, B2, O1, O2, O3."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from fireline.agents.units import AgentUnit, UnitAction
from fireline.optimisation.assignment import hungarian_assign, top_k_threat_targets
from fireline.optimisation.firebreak import plan_dozer_firebreaks
from fireline.optimisation.lookahead import compute_lookahead_threat
from fireline.simulation.engine import BURNING, FireSim, SimBatchState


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


def _wind_angle_diff(a: float, b: float) -> float:
    return abs(((a - b + 180.0) % 360.0) - 180.0)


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

    def __init__(self, travel_cost_weight: float = 0.55, top_k: int = 16) -> None:
        self.travel_cost_weight = travel_cost_weight
        self.top_k = top_k

    def act(self, ctx: StrategyContext) -> list[UnitAction]:
        from scipy.ndimage import binary_dilation

        state_np = ctx.batch.state[0].cpu().numpy()
        burning = state_np == BURNING
        unburned = state_np == 0
        # Target active perimeter cells (burning cells adjacent to unburned fuel)
        perimeter = burning & binary_dilation(unburned)
        active_mask = perimeter if np.any(perimeter) else burning
        probs = ctx.sim.compute_ignition_probs(ctx.batch)[0].cpu().numpy()
        threat_map = 0.4 * ctx.asset_value + 0.6 * np.maximum(probs, active_mask.astype(np.float32))
        targets = top_k_threat_targets(active_mask, threat_map, top_k=self.top_k)
        return hungarian_assign(ctx.units, targets, travel_cost_weight=self.travel_cost_weight)


class O2LookAheadHungarian(Strategy):
    strategy_id = "O2"

    def __init__(
        self,
        horizon_steps: int = 6,
        travel_cost_weight: float = 0.50,
        top_k: int = 16,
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
        burning = ctx.batch.state[0].cpu().numpy() == BURNING
        targets = top_k_threat_targets(burning, self._cached_threat, top_k=self.top_k)
        return hungarian_assign(ctx.units, targets, travel_cost_weight=self.travel_cost_weight)


class O3FirebreakLookAhead(O2LookAheadHungarian):
    strategy_id = "O3"

    def __init__(
        self,
        horizon_steps: int = 6,
        travel_cost_weight: float = 0.20,
        top_k: int = 16,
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
    raise KeyError(f"Unknown strategy '{strategy_id}'. Expected one of B0, B2, O1, O2, O3.")
