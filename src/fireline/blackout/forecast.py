"""Phase 3: Multi-horizon probabilistic forecasts (+0, +30, +60 min) from weighted ensemble."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from fireline.blackout.estimator import EnsembleEstimate
from fireline.simulation.engine import BURNED, BURNING, FireSim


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

    def verify_identities(self, tol: float = 1e-5) -> bool:
        """Verify mathematical consistency required by Build Plan section 4.4."""
        ok_new_30 = bool(np.allclose(self.p_new_30, self.p_affected_30 - self.p_affected_now, atol=tol))
        ok_new_60 = bool(np.allclose(self.p_new_60, self.p_affected_60 - self.p_affected_now, atol=tol))
        ok_mono_30 = bool(np.all(self.p_affected_30 + tol >= self.p_affected_now))
        ok_mono_60 = bool(np.all(self.p_affected_60 + tol >= self.p_affected_30))
        return ok_new_30 and ok_new_60 and ok_mono_30 and ok_mono_60

    def to_summary_dict(self) -> dict[str, Any]:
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
            "mean_ess": round(float(np.mean([e["ess"] for e in self.ess_log])), 2) if self.ess_log else 0.0,
            "identities_hold": self.verify_identities(),
        }


def generate_forecast(
    sim: FireSim,
    estimate: EnsembleEstimate,
    horizon_1: int = 3,
    horizon_2: int = 6,
    seed: int = 1000,
) -> ForecastOutput:
    """Propagate the exact same weighted members forward +30m (3 steps) and +60m (6 steps)."""
    w = estimate.weights.view(-1, 1, 1)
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

    # Guarantee monotonicity against any tiny float32 rounding
    p_affected_30 = np.maximum(p_affected_30, p_affected_now)
    p_affected_60 = np.maximum(p_affected_60, p_affected_30)
    p_new_30 = (p_affected_30 - p_affected_now).astype(np.float32)
    p_new_60 = (p_affected_60 - p_affected_now).astype(np.float32)

    # Bernoulli variance as uncertainty (never artificially clamped to zero in blackouts)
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
    )
