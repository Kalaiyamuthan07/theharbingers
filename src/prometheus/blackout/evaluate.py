"""Phase 3 / Task 2: Multi-seed Blackout evaluation with constant-guess and physics baselines.

Pure NumPy scoring (no ``scikit-learn`` dependency). Always reports mean and std
across seeds. Checkpoints 54 and 66 are documented as development data because
they have been inspected repeatedly during tuning and audit.
"""

from __future__ import annotations

import json
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np

from prometheus.blackout.estimator import run_ensemble_estimator
from prometheus.blackout.forecast import ForecastOutput, generate_forecast
from prometheus.blackout.local_filter import run_local_filter
from prometheus.blackout.packets import (
    DEFAULT_RAW_DIR,
    load_calibration_truth,
    load_packet_stream,
    load_terrain,
)
from prometheus.blackout.reliability import default_equal_reliability, fit_source_reliability
from prometheus.blackout.sensors import fit_sensor_model
from prometheus.simulation.engine import FireSim, load_sim_config

DEFAULT_N_MEMBERS = 96
DEFAULT_SEEDS = (42, 1, 2, 3, 4)


def _pr_auc_numpy(probs: np.ndarray, targets: np.ndarray) -> float:
    """Tie-safe average precision (constant predictions score the exact positive base rate)."""
    p = np.asarray(probs, dtype=np.float64).ravel()
    y = (np.asarray(targets, dtype=np.float64).ravel() >= 0.5).astype(np.float64)
    pos = float(y.sum())
    if pos == 0.0:
        return 0.0
    if pos == float(len(y)):
        return 1.0
    # Aggregate tied probability thresholds so row-major order never biases PR-AUC.
    order = np.argsort(-p, kind="mergesort")
    p_s = p[order]
    y_s = y[order]
    distinct_idx = np.flatnonzero(np.diff(p_s))
    threshold_idxs = np.r_[distinct_idx, len(y_s) - 1]
    tps = np.cumsum(y_s)[threshold_idxs]
    fps = (1.0 + threshold_idxs) - tps
    prec = tps / (tps + fps)
    rec = tps / pos
    prev_rec = np.r_[0.0, rec[:-1]]
    return float(np.sum((rec - prev_rec) * prec))


def _score_prob_grid(prob: np.ndarray, truth: np.ndarray, thr: float = 0.5) -> dict[str, float]:
    p = np.clip(np.asarray(prob, dtype=np.float64).ravel(), 1e-6, 1.0 - 1e-6)
    y = (np.asarray(truth, dtype=np.float64).ravel() >= 0.5).astype(np.float64)
    pred = (p >= thr).astype(np.float64)
    brier = float(np.mean((p - y) ** 2))
    ll = float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))
    pr_auc = _pr_auc_numpy(p, y)
    inter = float(np.sum(pred * y))
    union = float(np.sum(((pred + y) > 0).astype(np.float64)))
    iou = inter / union if union > 0 else 1.0
    return {
        "brier": round(brier, 5),
        "log_loss": round(ll, 5),
        "pr_auc": round(pr_auc, 4),
        "iou": round(iou, 4),
    }


def score_forecast(
    fc: ForecastOutput, truth_grid: dict[str, np.ndarray]
) -> dict[str, dict[str, float]]:
    unaff = truth_grid["affected_now"] < 0.5
    n30_unaff_ap = round(_pr_auc_numpy(fc.p_new_30[unaff], truth_grid["new_affected_3"][unaff]), 4)
    n60_unaff_ap = round(_pr_auc_numpy(fc.p_new_60[unaff], truth_grid["new_affected_6"][unaff]), 4)
    return {
        "active_now": _score_prob_grid(fc.p_active_now, truth_grid["burning_now"]),
        "affected_now": _score_prob_grid(fc.p_affected_now, truth_grid["affected_now"]),
        "new_30": {
            **_score_prob_grid(fc.p_new_30, truth_grid["new_affected_3"]),
            "pr_auc_unaff": n30_unaff_ap,
        },
        "new_60": {
            **_score_prob_grid(fc.p_new_60, truth_grid["new_affected_6"]),
            "pr_auc_unaff": n60_unaff_ap,
        },
    }


def _constant_guess_scores(
    truth: dict[int, dict[str, np.ndarray]],
    fit_cutoffs: tuple[int, ...],
    eval_cutoffs: tuple[int, ...],
) -> dict[str, dict[str, float]]:
    """Baseline predicting the mean fit-cutoff base rate for every cell."""
    key_map = {
        "active_now": "burning_now",
        "affected_now": "affected_now",
        "new_30": "new_affected_3",
        "new_60": "new_affected_6",
    }
    out: dict[str, dict[str, float]] = {}
    for field, tkey in key_map.items():
        rate = float(np.mean([truth[ck][tkey].mean() for ck in fit_cutoffs]))
        per_ck = [
            _score_prob_grid(np.full_like(truth[ck][tkey], rate), truth[ck][tkey])
            for ck in eval_cutoffs
        ]
        out[field] = {
            k: round(float(np.mean([m[k] for m in per_ck])), 5)
            for k in ("brier", "log_loss", "pr_auc", "iou")
        }
    return out


# (uses learned kernel, uses observations, source trust, localised weights)
VARIANT_DEFS: dict[str, dict[str, Any]] = {
    "A1": {"kernel": False, "obs": False, "trust": "equal", "label": "Formula physics, no sensors"},
    "A2": {"kernel": True, "obs": False, "trust": "equal", "label": "Learned kernel, no sensors"},
    "A3": {"kernel": True, "obs": True, "trust": "equal", "label": "+ sensors, equal trust"},
    "A4": {"kernel": True, "obs": True, "trust": "learned", "label": "+ learned source trust"},
    "A5": {"kernel": True, "obs": True, "trust": "learned", "label": "+ localised weights"},
    "A6": {
        "kernel": True,
        "obs": True,
        "trust": "density",
        "label": "Local filter, fault correction",
    },
}
_FIELDS = ("active_now", "affected_now", "new_30", "new_60")
_METRICS = ("brier", "log_loss", "pr_auc", "iou")


def _score_job(job: tuple[str, int, int, str, str, int, tuple[int, ...]]) -> dict[str, Any]:
    """Score one (variant, checkpoint, seed); module level so worker processes can run it."""
    import torch

    from prometheus.services.blackout import estimator_options

    vid, ck, seed, raw_dir, cfg_path, n_members, fit_cutoffs = job
    torch.set_num_threads(1)
    spec = VARIANT_DEFS[vid]
    cfg = load_sim_config(cfg_path)
    if not spec["kernel"]:
        cfg["physics"].pop("transition_kernel", None)
    truth = load_calibration_truth(raw_dir, "CAL01")
    stream = load_packet_stream("CAL01", raw_dir)
    rel = (
        fit_source_reliability(stream, truth, fit_cutoffs=fit_cutoffs)
        if spec["trust"] == "learned"
        else default_equal_reliability()
    )
    sim = FireSim(cfg, device="cpu")
    if vid == "A6":
        local = run_local_filter(
            sim=sim,
            stream=stream,
            terrain=load_terrain(raw_dir),
            checkpoint=ck,
            sensor_model=fit_sensor_model(stream, truth, fit_cutoffs),
            n_members=n_members,
            seed=seed,
            **estimator_options(cfg, vid),
        )
        fc = generate_forecast(sim, local, seed=seed + 1000)
        return {
            "variant": vid,
            "checkpoint": ck,
            "seed": seed,
            "scores": score_forecast(fc, truth[ck]),
        }
    est = run_ensemble_estimator(
        sim=sim,
        stream=stream,
        terrain=load_terrain(raw_dir),
        checkpoint=ck,
        n_members=n_members,
        source_stats=rel,
        use_observations=spec["obs"],
        seed=seed,
        variant=vid,
        **estimator_options(cfg, vid),
    )
    fc = generate_forecast(sim, est, seed=seed + 1000)
    return {"variant": vid, "checkpoint": ck, "seed": seed, "scores": score_forecast(fc, truth[ck])}


def evaluate_cal01_variants(
    raw_dir: str | Path = DEFAULT_RAW_DIR,
    sim_cfg_path: str | Path = "configs/cal01_fit.yaml",
    fit_cutoffs: tuple[int, ...] = (18, 30, 42),
    eval_cutoffs: tuple[int, ...] = (54, 66),
    n_members: int | None = None,
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
    out_path: str | Path = "reports/blackout_cal01_eval.json",
    workers: int = 6,
) -> dict[str, Any]:
    """Ablation from constant guess to the shipped A5 estimator, on cutoffs not used to fit."""
    cfg = load_sim_config(sim_cfg_path)
    members = int(n_members or cfg.get("estimator", {}).get("n_members", DEFAULT_N_MEMBERS))
    truth = load_calibration_truth(raw_dir, "CAL01")
    stream = load_packet_stream("CAL01", raw_dir)
    learned_rel = fit_source_reliability(stream, truth, fit_cutoffs=fit_cutoffs)

    jobs = [
        (vid, ck, seed, str(raw_dir), str(sim_cfg_path), members, fit_cutoffs)
        for ck in sorted(eval_cutoffs, reverse=True)
        for vid in VARIANT_DEFS
        for seed in seeds
    ]
    if workers > 1:
        with get_context("spawn").Pool(workers) as pool:
            rows = pool.map(_score_job, jobs, chunksize=1)
    else:
        rows = [_score_job(j) for j in jobs]

    results: dict[str, Any] = {}
    for vid, spec in VARIANT_DEFS.items():
        mine = [r for r in rows if r["variant"] == vid]
        mean_tbl: dict[str, dict[str, float]] = {}
        std_tbl: dict[str, dict[str, float]] = {}
        for f in _FIELDS:
            mean_tbl[f], std_tbl[f] = {}, {}
            for k in _METRICS:
                by_seed = [
                    np.mean([r["scores"][f][k] for r in mine if r["seed"] == s]) for s in seeds
                ]
                mean_tbl[f][k] = round(float(np.mean(by_seed)), 5)
                std_tbl[f][k] = round(float(np.std(by_seed)), 5)
        results[vid] = {"label": spec["label"], "mean": mean_tbl, "std": std_tbl}

    payload = {
        "scenario_id": "CAL01",
        "fit_checkpoints": list(fit_cutoffs),
        "eval_checkpoints": list(eval_cutoffs),
        "seeds": list(seeds),
        "n_members": members,
        "sim_config": str(sim_cfg_path),
        "shipped_variant": "A6",
        "learned_source_reliability": {k: v.to_dict() for k, v in learned_rel.items()},
        "constant_guess": _constant_guess_scores(truth, fit_cutoffs, eval_cutoffs),
        "variants": results,
        "note": (
            "CAL01 is a single labelled scenario. The kernel is fitted on historical_transitions "
            "and filter settings on cutoffs 18, 30, 42. Cutoffs 54 and 66 are not used for "
            "fitting, but they were inspected during development, so treat them as development "
            "data rather than a pristine test set."
        ),
    }
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload
