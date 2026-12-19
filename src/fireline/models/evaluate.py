"""Model evaluation metrics: AUROC, PR-AUC, Brier, ECE, IoU, Dice, F1, arrival-time MAE."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def expected_calibration_error(probs: np.ndarray, targets: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) over equal-width probability bins."""
    p = np.asarray(probs, dtype=np.float64).ravel()
    y = np.asarray(targets, dtype=np.float64).ravel()
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = max(len(p), 1)
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (p >= lo) & (p < hi if hi < 1.0 else p <= hi)
        if np.any(mask):
            ece += (mask.sum() / n) * abs(float(p[mask].mean() - y[mask].mean()))
    return round(float(ece), 5)


def ignition_metrics(probs: np.ndarray, targets: np.ndarray) -> dict[str, float]:
    """Compute AUROC, PR-AUC, Brier score, and ECE for binary ignition probability."""
    p = np.clip(np.asarray(probs, dtype=np.float64).ravel(), 1e-6, 1.0 - 1e-6)
    y = np.asarray(targets, dtype=np.float64).ravel()
    brier = float(np.mean((p - y) ** 2))
    ece = expected_calibration_error(p, y)
    if len(np.unique(y)) < 2:
        auroc, pr_auc = 0.5, float(y.mean())
    else:
        auroc = float(roc_auc_score(y, p))
        pr_auc = float(average_precision_score(y, p))
    return {
        "auroc": round(auroc, 4),
        "pr_auc": round(pr_auc, 4),
        "brier": round(brier, 5),
        "ece": ece,
    }


def mask_metrics(
    probs: np.ndarray, targets: np.ndarray, threshold: float = 0.5
) -> dict[str, float]:
    """Compute IoU, Dice/F1, Brier, and ECE for predicted burn masks."""
    p = np.clip(np.asarray(probs, dtype=np.float64).ravel(), 0.0, 1.0)
    y = (np.asarray(targets, dtype=np.float64).ravel() >= 0.5).astype(np.float64)
    pred = (p >= threshold).astype(np.float64)

    inter = float(np.sum(pred * y))
    union = float(np.sum((pred + y) > 0))
    denom_dice = float(np.sum(pred) + np.sum(y))

    iou = inter / union if union > 0 else 1.0
    dice = (2.0 * inter / denom_dice) if denom_dice > 0 else 1.0
    brier = float(np.mean((p - y) ** 2))
    ece = expected_calibration_error(p, y)
    return {
        "iou": round(iou, 4),
        "dice_f1": round(dice, 4),
        "brier": round(brier, 5),
        "ece": ece,
    }
