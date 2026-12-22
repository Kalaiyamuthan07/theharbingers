"""Phase 3: Score Blackout forecast variants (A2, A3, A4) on held-out CAL01 checkpoints."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, log_loss

from fireline.blackout.estimator import run_ensemble_estimator
from fireline.blackout.forecast import ForecastOutput, generate_forecast
from fireline.blackout.packets import (
    DEFAULT_RAW_DIR,
    load_calibration_truth,
    load_packet_stream,
    load_terrain,
)
from fireline.blackout.reliability import default_equal_reliability, fit_source_reliability
from fireline.simulation.engine import FireSim, load_sim_config


def _score_prob_grid(prob: np.ndarray, truth: np.ndarray, thr: float = 0.5) -> dict[str, float]:
    p = np.clip(np.asarray(prob, dtype=np.float64).ravel(), 1e-6, 1.0 - 1e-6)
    y = (np.asarray(truth, dtype=np.float64).ravel() >= 0.5).astype(np.int64)
    pred = (p >= thr).astype(np.int64)
    brier = float(np.mean((p - y) ** 2))
    ll = float(log_loss(y, p, labels=[0, 1]))
    pr_auc = float(average_precision_score(y, p)) if len(np.unique(y)) == 2 else 0.0
    inter = float(np.sum(pred & y))
    union = float(np.sum(pred | y))
    iou = inter / union if union > 0 else 1.0
    return {
        "brier": round(brier, 5),
        "log_loss": round(ll, 5),
        "pr_auc": round(pr_auc, 4),
        "iou": round(iou, 4),
    }


def score_forecast(fc: ForecastOutput, truth_grid: dict[str, np.ndarray]) -> dict[str, dict[str, float]]:
    return {
        "active_now": _score_prob_grid(fc.p_active_now, truth_grid["burning_now"]),
        "affected_now": _score_prob_grid(fc.p_affected_now, truth_grid["affected_now"]),
        "new_30": _score_prob_grid(fc.p_new_30, truth_grid["new_affected_3"]),
        "new_60": _score_prob_grid(fc.p_new_60, truth_grid["new_affected_6"]),
    }


def evaluate_cal01_variants(
    raw_dir: str | Path = DEFAULT_RAW_DIR,
    sim_cfg_path: str | Path = "configs/cal01_fit.yaml",
    fit_cutoffs: tuple[int, ...] = (18, 30, 42),
    eval_cutoffs: tuple[int, ...] = (54, 66),
    n_members: int = 96,
    seed: int = 42,
    out_path: str | Path = "reports/blackout_cal01_eval.json",
) -> dict[str, Any]:
    """Score A2 (physics only), A3 (equal trust), and A4 (source reliability) on held-out CAL01."""
    sim = FireSim(load_sim_config(sim_cfg_path), device="cpu")
    terr = load_terrain(raw_dir)
    truth = load_calibration_truth(raw_dir, "CAL01")
    stream = load_packet_stream("CAL01", raw_dir)

    learned_rel = fit_source_reliability(stream, truth, fit_cutoffs=fit_cutoffs)
    equal_rel = default_equal_reliability()

    variants = {
        "A2": {"use_observations": False, "source_stats": equal_rel},
        "A3": {"use_observations": True, "source_stats": equal_rel},
        "A4": {"use_observations": True, "source_stats": learned_rel},
    }

    results: dict[str, Any] = {}
    for vid, opts in variants.items():
        per_cutoff: dict[str, Any] = {}
        for ck in eval_cutoffs:
            est = run_ensemble_estimator(
                sim=sim,
                stream=stream,
                terrain=terr,
                checkpoint=ck,
                n_members=n_members,
                source_stats=opts["source_stats"],
                use_observations=opts["use_observations"],
                seed=seed,
                variant=vid,
            )
            fc = generate_forecast(sim, est, seed=seed + 1000)
            per_cutoff[str(ck)] = {
                "summary": fc.to_summary_dict(),
                "metrics": score_forecast(fc, truth[ck]),
            }

        # Aggregate means across eval_cutoffs
        mean_metrics: dict[str, dict[str, float]] = {}
        for field_name in ("active_now", "affected_now", "new_30", "new_60"):
            mean_metrics[field_name] = {
                k: round(float(np.mean([per_cutoff[str(ck)]["metrics"][field_name][k] for ck in eval_cutoffs])), 5)
                for k in ("brier", "log_loss", "pr_auc", "iou")
            }
        results[vid] = {"mean": mean_metrics, "by_checkpoint": per_cutoff}

    payload = {
        "scenario_id": "CAL01",
        "fit_checkpoints": list(fit_cutoffs),
        "eval_checkpoints": list(eval_cutoffs),
        "n_members": n_members,
        "sim_config": str(sim_cfg_path),
        "learned_source_reliability": {k: v.to_dict() for k, v in learned_rel.items()},
        "variants": results,
        "note": "CAL01 is a single labelled scenario; checkpoints 54 and 66 are strictly held out from calibration and reliability fitting.",
    }
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    print(json.dumps(evaluate_cal01_variants(), indent=2))
