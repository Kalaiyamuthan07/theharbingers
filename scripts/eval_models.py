"""Comprehensive offline evaluation of IgnitionMLP & ResidualSpreadUNet vs baselines.

Reports accuracy, precision, recall, F1/Dice, IoU, AUROC, PR-AUC, Brier score,
and Expected Calibration Error (ECE). All holdout data is flagged `is_synthetic`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from prometheus.models.evaluate import ignition_metrics, mask_metrics
from prometheus.models.ignition import IgnitionMLP
from prometheus.models.spread_net import ResidualSpreadUNet


def _clf_extras(probs: np.ndarray, targets: np.ndarray, thr: float = 0.5) -> dict[str, float]:
    p = np.asarray(probs, dtype=np.float64).ravel()
    y = (np.asarray(targets, dtype=np.float64).ravel() >= 0.5).astype(np.int64)
    pred = (p >= thr).astype(np.int64)
    return {
        "accuracy": round(float(accuracy_score(y, pred)), 4),
        "precision": round(float(precision_score(y, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y, pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y, pred, zero_division=0)), 4),
    }


def evaluate_all_models(
    ign_data: str | Path = "data/processed/synthetic/ignition_tabular.npz",
    spr_data: str | Path = "data/processed/synthetic/spread_sequences.npz",
    ign_ckpt: str | Path = "reports/ignition_mlp.pt",
    spr_ckpt: str | Path = "reports/spread_residual_unet.pt",
    out_path: str | Path = "reports/model_evaluation_full.json",
    seed: int = 42,
) -> dict[str, Any]:
    # 1. Ignition evaluation (exact same split as train_and_evaluate_ignition)
    idata = np.load(ign_data)
    X, y = idata["X"].astype(np.float32), idata["y"].astype(np.float32)
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.30, random_state=seed, stratify=y)
    _, X_te, _, y_te = train_test_split(
        X_tmp, y_tmp, test_size=0.50, random_state=seed, stratify=y_tmp
    )
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr).astype(np.float32)
    X_te_s = scaler.transform(X_te).astype(np.float32)

    lr = LogisticRegression(max_iter=1000, random_state=seed).fit(X_tr_s, y_tr)
    lr_p = lr.predict_proba(X_te_s)[:, 1]

    hgb = HistGradientBoostingClassifier(
        max_iter=200, learning_rate=0.08, max_depth=6, random_state=seed
    ).fit(X_tr_s, y_tr)
    hgb_p = hgb.predict_proba(X_te_s)[:, 1]

    ip = torch.load(ign_ckpt, map_location="cpu", weights_only=False)
    imodel = IgnitionMLP(
        in_features=int(ip.get("in_features", X.shape[1])),
        hidden_dims=list(ip.get("hidden_dims", [128, 64, 32])),
        dropout=float(ip.get("dropout", 0.15)),
    )
    imodel.load_state_dict(ip["state_dict"])
    temp = float(ip.get("temperature", 1.0))
    thr = float(ip.get("threshold", 0.5))
    if "scaler_mean" in ip and "scaler_scale" in ip:
        mu = np.asarray(ip["scaler_mean"], dtype=np.float32)
        sd = np.where(np.asarray(ip["scaler_scale"], dtype=np.float32) == 0, 1.0, ip["scaler_scale"])
        X_te_mlp = (X_te - mu) / sd
    else:
        X_te_mlp = X_te_s

    imodel.eval()
    with torch.no_grad():
        mlp_p = torch.sigmoid(imodel(torch.from_numpy(X_te_mlp)) / temp).numpy()

    ign_report = {
        "n_test_samples": int(len(y_te)),
        "logistic_regression": {**ignition_metrics(lr_p, y_te), **_clf_extras(lr_p, y_te)},
        "hist_gradient_boosting": {**ignition_metrics(hgb_p, y_te), **_clf_extras(hgb_p, y_te)},
        "pytorch_ignition_mlp": {**ignition_metrics(mlp_p, y_te), **_clf_extras(mlp_p, y_te, thr=thr)},
    }

    # 2. Spread evaluation (exact same holdout split as train_and_evaluate_spread)
    sdata = np.load(spr_data)
    x = sdata["x"].astype(np.float32)
    p_phys = sdata["p_physics"].astype(np.float32)
    yh = sdata["y_horizons"].astype(np.float32)
    n = len(x)
    n_tr = max(1, int(0.65 * n))
    n_val = max(1, int(0.15 * n))
    start = n_tr + n_val
    x_te, p_te, y_te_s = x[start:], p_phys[start:], yh[start:]

    sp = torch.load(spr_ckpt, map_location="cpu", weights_only=False)
    smodel = ResidualSpreadUNet(
        in_channels=int(sp.get("in_channels", x.shape[1])),
        out_horizons=int(sp.get("out_horizons", yh.shape[1])),
        base_channels=int(sp.get("base_channels", 24)),
        dropout=float(sp.get("dropout", 0.15)),
    )
    smodel.load_state_dict(sp["state_dict"])
    smodel.eval()
    with torch.no_grad():
        unet_p = torch.sigmoid(smodel(torch.from_numpy(x_te), torch.from_numpy(p_te))).numpy()

    persist_p = np.repeat(x_te[:, 0:1, :, :], repeats=3, axis=1)
    horizons = ("1h", "3h", "6h")
    spread_report: dict[str, dict[str, dict[str, float]]] = {}
    for i, h in enumerate(horizons):
        spread_report[h] = {
            "persistence": {
                **mask_metrics(persist_p[:, i], y_te_s[:, i]),
                **_clf_extras(persist_p[:, i], y_te_s[:, i]),
            },
            "physics_only_mc": {
                **mask_metrics(p_te[:, i], y_te_s[:, i]),
                **_clf_extras(p_te[:, i], y_te_s[:, i]),
            },
            "residual_unet": {
                **mask_metrics(unet_p[:, i], y_te_s[:, i]),
                **_clf_extras(unet_p[:, i], y_te_s[:, i]),
            },
        }

    report = {
        "is_synthetic_holdout": True,
        "ignition": ign_report,
        "spread": {"n_test_episodes": int(len(x_te)), "horizons": spread_report},
    }
    Path(out_path).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(evaluate_all_models(), indent=2))
