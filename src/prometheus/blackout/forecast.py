"""Phase 3: Multi-horizon probabilistic forecasts (+0, +30, +60 min) from weighted ensemble."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from prometheus.blackout.estimator import EnsembleEstimate
from prometheus.simulation.engine import BURNED, BURNING, FireSim


@dataclass(frozen=True)
class ForecastOutput:
    """Blackout per-cell probabilistic forecast at one checkpoint."""

    scenario_id: str
    checkpoint: int
    variant: str
    p_active_now: np.ndarray
    p_affected_now: np.ndarray
    p_active_30: np.ndarray
    p_active_60: np.ndarray
    p_affected_30: np.ndarray
    p_affected_60: np.ndarray
    p_new_30: np.ndarray
    p_new_60: np.ndarray
    uncertainty_now: np.ndarray
    observed_count: np.ndarray
    last_seen_step: np.ndarray
    ess_log: list[dict[str, float]]
    packet_ids_used: list[str]
    flag_summary: dict[str, Any]
    source_offsets: dict[str, float] = field(default_factory=dict)

    def verify_identities(self, tol: float = 1e-5) -> bool:
        """Verify mathematical consistency required by Build Plan section 4.4."""
        ok_n30 = bool(
            np.allclose(self.p_new_30, self.p_affected_30 - self.p_affected_now, atol=tol)
        )
        ok_n60 = bool(
            np.allclose(self.p_new_60, self.p_affected_60 - self.p_affected_now, atol=tol)
        )
        ok_m30 = bool(np.all(self.p_affected_30 + tol >= self.p_affected_now))
        ok_m60 = bool(np.all(self.p_affected_60 + tol >= self.p_affected_30))
        return ok_n30 and ok_n60 and ok_m30 and ok_m60

    def to_summary_dict(self) -> dict[str, Any]:
        mean_ess = round(float(np.mean([e["ess"] for e in self.ess_log])), 2) if self.ess_log else 0
        return {
            "scenario_id": self.scenario_id,
            "checkpoint": self.checkpoint,
            "variant": self.variant,
            "expected_active_now_ha": round(float(self.p_active_now.sum()), 2),
            "expected_affected_now_ha": round(float(self.p_affected_now.sum()), 2),
            "expected_new_30_ha": round(float(self.p_new_30.sum()), 2),
            "expected_new_60_ha": round(float(self.p_new_60.sum()), 2),
            "n_observed_cells": int((self.observed_count > 0).sum()),
            "n_unobserved_cells": int((self.observed_count == 0).sum()),
            "mean_ess": mean_ess,
            "source_offsets": {k: round(v, 3) for k, v in sorted(self.source_offsets.items())},
            "identities_hold": self.verify_identities(),
        }


def _apply_floor(p: np.ndarray, eps: float) -> np.ndarray:
    """Monotone affine probability floor preventing exact 0/1 log-loss blowups."""
    if eps <= 0.0:
        return p.astype(np.float32)
    return (p * (1.0 - 2.0 * eps) + eps).astype(np.float32)


def generate_forecast(
    sim: FireSim,
    estimate: EnsembleEstimate,
    horizon_1: int = 3,
    horizon_2: int = 6,
    seed: int = 1000,
    prob_floor: float = 0.01,
) -> ForecastOutput:
    """Propagate the exact same weighted members forward +30m (3 steps) and +60m (6 steps)."""
    w = estimate.weights.view(-1, 1, 1)
    if estimate.cell_weights is not None:
        w = estimate.cell_weights
    cur = estimate.batch

    def _weighted_probs(state: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
        active = (state == BURNING).float()
        affected = ((state == BURNING) | (state == BURNED)).float()
        p_act = (w * active).sum(dim=0).cpu().numpy().astype(np.float32)
        p_aff = (w * affected).sum(dim=0).cpu().numpy().astype(np.float32)
        return p_act, p_aff

    p_active_now, p_affected_now = _weighted_probs(cur.state)
    p_active_30 = p_active_now
    p_affected_30 = p_affected_now
    p_active_60 = p_active_now
    p_affected_60 = p_affected_now

    gen = torch.Generator(device=sim.device).manual_seed(seed + estimate.checkpoint)
    for step_offset in range(1, max(horizon_1, horizon_2) + 1):
        cur, _ = sim.step_batched(cur, gen)
        if step_offset == horizon_1:
            p_active_30, p_affected_30 = _weighted_probs(cur.state)
        if step_offset == horizon_2:
            p_active_60, p_affected_60 = _weighted_probs(cur.state)

    # Guarantee monotonicity, then apply one monotone probability floor before deriving p_new
    p_affected_30 = np.maximum(p_affected_30, p_affected_now)
    p_affected_60 = np.maximum(p_affected_60, p_affected_30)

    p_active_now = _apply_floor(p_active_now, prob_floor)
    p_active_30 = _apply_floor(p_active_30, prob_floor)
    p_active_60 = _apply_floor(p_active_60, prob_floor)
    p_affected_now = _apply_floor(p_affected_now, prob_floor)
    p_affected_30 = _apply_floor(p_affected_30, prob_floor)
    p_affected_60 = _apply_floor(p_affected_60, prob_floor)

    p_new_30 = (p_affected_30 - p_affected_now).astype(np.float32)
    p_new_60 = (p_affected_60 - p_affected_now).astype(np.float32)
    unc_now = (p_affected_now * (1.0 - p_affected_now)).astype(np.float32)

    return ForecastOutput(
        scenario_id=estimate.scenario_id,
        checkpoint=estimate.checkpoint,
        variant=estimate.variant,
        p_active_now=p_active_now,
        p_affected_now=p_affected_now,
        p_active_30=p_active_30,
        p_active_60=p_active_60,
        p_affected_30=p_affected_30,
        p_affected_60=p_affected_60,
        p_new_30=p_new_30,
        p_new_60=p_new_60,
        uncertainty_now=unc_now,
        observed_count=estimate.observed_count,
        last_seen_step=estimate.last_seen_step,
        ess_log=estimate.ess_log,
        packet_ids_used=estimate.packet_ids_used,
        flag_summary=estimate.flag_summary,
        source_offsets=estimate.source_offsets,
    )
