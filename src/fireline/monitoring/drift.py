"""Offline Population Stability Index (PSI) drift detector."""

from __future__ import annotations

from typing import Any

import numpy as np


def compute_psi(reference: np.ndarray, current: np.ndarray, n_bins: int = 8) -> float:
    """Compute Population Stability Index between reference and current 1D arrays."""
    ref = np.asarray(reference, dtype=np.float64).ravel()
    cur = np.asarray(current, dtype=np.float64).ravel()
    ref = ref[np.isfinite(ref)]
    cur = cur[np.isfinite(cur)]
    if ref.size < 2 or cur.size < 2:
        return 0.0

    lo = float(min(ref.min(), cur.min()))
    hi = float(max(ref.max(), cur.max()))
    if abs(hi - lo) < 1e-8:
        return 0.0

    edges = np.linspace(lo, hi, n_bins + 1)
    ref_hist, _ = np.histogram(ref, bins=edges)
    cur_hist, _ = np.histogram(cur, bins=edges)
    ref_p = np.clip(ref_hist / max(ref_hist.sum(), 1), 1e-4, 1.0)
    cur_p = np.clip(cur_hist / max(cur_hist.sum(), 1), 1e-4, 1.0)
    return round(float(np.sum((cur_p - ref_p) * np.log(cur_p / ref_p))), 4)


def drift_status(psi: float) -> str:
    if psi < 0.10:
        return "low"
    if psi < 0.25:
        return "moderate"
    return "high"


def compute_drift_report(
    reference_features: dict[str, np.ndarray],
    current_features: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Build per-feature PSI drift report."""
    per_feature: dict[str, dict[str, Any]] = {}
    max_psi = 0.0
    for name, ref_arr in reference_features.items():
        if name not in current_features:
            continue
        psi = compute_psi(ref_arr, current_features[name])
        max_psi = max(max_psi, psi)
        per_feature[name] = {
            "psi": psi,
            "status": drift_status(psi),
            "ref_mean": round(float(np.mean(ref_arr)), 3),
            "cur_mean": round(float(np.mean(current_features[name])), 3),
        }
    return {
        "method": "PSI",
        "overall_status": drift_status(max_psi),
        "max_psi": round(max_psi, 4),
        "features": per_feature,
    }
