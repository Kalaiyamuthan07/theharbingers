"""Bootstrap confidence intervals and deterministic config hashing."""

from __future__ import annotations

import hashlib
import json
from typing import Any

import numpy as np


def bootstrap_ci(
    values: list[float] | np.ndarray,
    n_bootstrap: int = 500,
    confidence: float = 0.95,
    seed: int = 42,
) -> dict[str, float]:
    """Compute mean and percentile bootstrap confidence interval."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    if arr.size == 1:
        v = float(arr[0])
        return {"mean": round(v, 3), "ci_low": round(v, 3), "ci_high": round(v, 3)}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_bootstrap, arr.size))
    means = arr[idx].mean(axis=1)
    alpha = (1.0 - confidence) / 2.0
    lo, hi = np.quantile(means, [alpha, 1.0 - alpha])
    return {
        "mean": round(float(arr.mean()), 3),
        "ci_low": round(float(lo), 3),
        "ci_high": round(float(hi), 3),
    }


def config_hash(payload: dict[str, Any]) -> str:
    """Short deterministic SHA-256 hash of scenario/config parameters for replay."""
    blob = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:12]
