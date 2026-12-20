"""Synthetic data generation + training loops for IgnitionMLP and ResidualSpreadUNet.

Logs every run (including persistence, logistic-regression, gradient-boosting, and
physics-only baselines) to local MLflow (`sqlite:///mlruns/mlflow.db`). All metrics
are labelled `is_synthetic=true` when trained/evaluated on synthetic holdouts.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import yaml
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from fireline.models.calibrate import TemperatureScaler
from fireline.models.evaluate import ignition_metrics, mask_metrics
from fireline.models.ignition import IgnitionMLP
from fireline.models.registry import log_model_run, setup_mlflow
from fireline.models.spread_net import ResidualSpreadUNet
from fireline.simulation.engine import BURNED, BURNING, FireSim, load_sim_config


def load_models_config(path: str | Path = "configs/models.yaml") -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _bce_dice_loss(logits: torch.Tensor, targets: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """Combined BCE + soft Dice loss tuned to boost IoU/Dice on sparse fire masks."""
    bce = nn.functional.binary_cross_entropy_with_logits(logits, targets)
    probs = torch.sigmoid(logits)
    inter = (probs * targets).sum(dim=(2, 3))
    denom = probs.sum(dim=(2, 3)) + targets.sum(dim=(2, 3))
    dice_loss = 1.0 - ((2.0 * inter + eps) / (denom + eps)).mean()
    return 0.35 * bce + 0.65 * dice_loss


def _augment_spread_batch(
    xb: torch.Tensor, pb: torch.Tensor, yb: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Physics-consistent spatial flips/rotations preserving wind vector orientation.

    Channel layout of ``xb``:
      0: init_burn_mask, 1: elev, 2: fuel_density, 3: fuel_moisture,
      4: wind_speed, 5: sin(wind_dir), 6: cos(wind_dir), 7: is_synthetic
    """
    xb_aug = xb.clone()
    pb_aug = pb.clone()
    yb_aug = yb.clone()
    bsz = xb.shape[0]
    for i in range(bsz):
        # Random horizontal flip (flips sin component in col axis)
        if torch.rand(1).item() < 0.5:
            xb_aug[i] = torch.flip(xb_aug[i], dims=[-1])
            pb_aug[i] = torch.flip(pb_aug[i], dims=[-1])
            yb_aug[i] = torch.flip(yb_aug[i], dims=[-1])
            xb_aug[i, 5] = -xb_aug[i, 5]
        # Random vertical flip (flips cos component in row axis)
        if torch.rand(1).item() < 0.5:
            xb_aug[i] = torch.flip(xb_aug[i], dims=[-2])
            pb_aug[i] = torch.flip(pb_aug[i], dims=[-2])
            yb_aug[i] = torch.flip(yb_aug[i], dims=[-2])
            xb_aug[i, 6] = -xb_aug[i, 6]
    return xb_aug, pb_aug, yb_aug


def _tune_threshold(probs: np.ndarray, targets: np.ndarray) -> float:
    """Pick the probability threshold maximizing validation accuracy."""
    best_thr = 0.5
    best_acc = -1.0
    y = (np.asarray(targets) >= 0.5).astype(np.int64)
    for thr in np.linspace(0.30, 0.70, 81):
        acc = float(accuracy_score(y, (probs >= thr).astype(np.int64)))
        if acc > best_acc:
            best_acc = acc
            best_thr = float(thr)
    return round(best_thr, 4)


def generate_synthetic_datasets(
    out_dir: str | Path = "data/processed/synthetic",
    n_episodes: int = 360,
    n_ignition_samples: int = 25000,
    seed: int = 42,
    sim_cfg_path: str | Path = "configs/sim.yaml",
) -> dict[str, Path]:
    """Generate labelled synthetic ignition tabular data and multi-horizon spread tensors.

    Saves to `data/processed/synthetic/`:
      - `ignition_tabular.npz` (X, y, feature_names, is_synthetic=True)
      - `spread_sequences.npz` (x, p_physics, y_horizons, is_synthetic=True)
    """
    sim = FireSim(load_sim_config(sim_cfg_path), device="cpu")
    gen = torch.Generator(device=sim.device).manual_seed(seed)
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    # Simulate B episodes in chunks so memory stays modest even for 360+ episodes
    horizons = (6, 18, 36)
    chunk_size = 60
    x_chunks: list[np.ndarray] = []
    p_chunks: list[np.ndarray] = []
    y_chunks: list[np.ndarray] = []

    remaining = int(n_episodes)
    chunk_idx = 0
    while remaining > 0:
        b = min(chunk_size, remaining)
        chunk_seed = seed + chunk_idx * 1000
        batch = sim.random_batch(b, seed=chunk_seed)
        init_state = batch.state.clone()
        init_burn_mask = (init_state == BURNING).float()

        p_phys_acc = torch.zeros((b, len(horizons), sim.h, sim.w), dtype=torch.float32)
        n_mc = 8
        for mc in range(n_mc):
            mc_gen = torch.Generator(device=sim.device).manual_seed(chunk_seed + 10_000 + mc)
            cur = batch
            for step_idx in range(1, max(horizons) + 1):
                cur, _ = sim.step(cur, mc_gen)
                if step_idx in horizons:
                    h_i = horizons.index(step_idx)
                    burned_mask = ((cur.state == BURNING) | (cur.state == BURNED)).float()
                    p_phys_acc[:, h_i] += burned_mask / n_mc

        cur = batch
        targets_by_h: dict[int, torch.Tensor] = {}
        for step_idx in range(1, max(horizons) + 1):
            cur, _ = sim.step(cur, gen)
            if step_idx in horizons:
                targets_by_h[step_idx] = ((cur.state == BURNING) | (cur.state == BURNED)).float()

        y_horizons = torch.stack([targets_by_h[h] for h in horizons], dim=1)
        rad = torch.deg2rad(batch.wind_dir_from)
        x_stack = torch.stack(
            [
                init_burn_mask,
                (batch.elevation - 1900.0) / 400.0,
                batch.fuel_density,
                batch.fuel_moisture,
                batch.wind_speed / 12.0,
                torch.sin(rad),
                torch.cos(rad),
                torch.full_like(init_burn_mask, 1.0),
            ],
            dim=1,
        )

        x_chunks.append(x_stack.numpy().astype(np.float32))
        p_chunks.append(p_phys_acc.numpy().astype(np.float32))
        y_chunks.append(y_horizons.numpy().astype(np.float32))
        remaining -= b
        chunk_idx += 1

    spread_path = out_p / "spread_sequences.npz"
    np.savez_compressed(
        spread_path,
        x=np.concatenate(x_chunks, axis=0),
        p_physics=np.concatenate(p_chunks, axis=0),
        y_horizons=np.concatenate(y_chunks, axis=0),
        horizons_steps=np.array(horizons, dtype=np.int32),
        is_synthetic=np.array(True),
    )

    # Generate synthetic tabular ignition dataset (25,000 rows, physically sharp non-linear regime)
    rng = np.random.default_rng(seed)
    n_tab = int(n_ignition_samples)
    temp_c = rng.uniform(12.0, 46.0, n_tab)
    rh = rng.uniform(0.10, 0.92, n_tab)
    wind_mps = rng.uniform(0.5, 18.0, n_tab)
    fuel_moist = np.clip(0.04 + 0.31 * rh + rng.normal(0.0, 0.025, n_tab), 0.03, 0.45)
    ndvi = rng.uniform(0.10, 0.95, n_tab)
    slope_deg = rng.uniform(0.0, 42.0, n_tab)
    dist_road_km = rng.exponential(1.2, n_tab)
    pop_density = rng.uniform(0.0, 1.0, n_tab)

    dryness = np.clip(1.0 - fuel_moist / 0.38, 0.0, 1.0)
    wind_x_dry = (wind_mps / 10.0) * dryness
    vpd_proxy = (temp_c / 35.0) * (1.0 - rh)

    # Physically grounded Rothermel/FWI-inspired fire-danger logit with realistic sensor noise
    drought_fuel_regime = ((ndvi > 0.52) & (fuel_moist < 0.17)).astype(np.float64)
    extreme_wind_dry = ((wind_mps > 9.0) & (rh < 0.38)).astype(np.float64)
    logit = (
        -2.1
        + 0.14 * (temp_c - 28.0)
        - 10.5 * (fuel_moist - 0.16)
        + 3.6 * (wind_x_dry - 0.36)
        + 2.8 * (vpd_proxy - 0.45)
        + 2.6 * (ndvi - 0.48)
        + 0.06 * (slope_deg - 16.0)
        - 0.55 * dist_road_km
        + 1.45 * (pop_density - 0.45)
        + 2.0 * drought_fuel_regime
        + 1.8 * extreme_wind_dry
        + rng.normal(0.0, 0.55, n_tab)
    )
    prob = 1.0 / (1.0 + np.exp(-np.clip(logit, -20.0, 20.0)))
    y_tab = (rng.random(n_tab) < prob).astype(np.float32)

    X_tab = np.column_stack(
        [
            temp_c,
            rh,
            wind_mps,
            fuel_moist,
            ndvi,
            slope_deg,
            dist_road_km,
            pop_density,
            wind_x_dry,
            vpd_proxy,
        ]
    ).astype(np.float32)
    feature_names = np.array(
        [
            "temp_c",
            "humidity",
            "wind_speed",
            "fuel_moisture",
            "ndvi",
            "slope",
            "dist_road",
            "pop",
            "wind_x_dry",
            "vpd_proxy",
        ]
    )

    ign_path = out_p / "ignition_tabular.npz"
    np.savez_compressed(
        ign_path,
        X=X_tab,
        y=y_tab,
        feature_names=feature_names,
        is_synthetic=np.array(True),
    )
    return {"spread": spread_path, "ignition": ign_path}


def train_and_evaluate_ignition(
    data_path: str | Path = "data/processed/synthetic/ignition_tabular.npz",
    models_cfg_path: str | Path = "configs/models.yaml",
    out_dir: str | Path = "reports",
    seed: int = 42,
) -> dict[str, Any]:
    """Train IgnitionMLP (with temperature scaling + saved scaler) vs. baselines."""
    cfg = load_models_config(models_cfg_path)
    t_cfg = cfg["tracking"]
    m_cfg = cfg["ignition"]
    setup_mlflow(t_cfg["mlflow_uri"], t_cfg["experiment_name"])

    torch.manual_seed(seed)
    np.random.seed(seed)

    data = np.load(data_path)
    X = data["X"].astype(np.float32)
    y = data["y"].astype(np.float32)
    feature_names = (
        [str(n) for n in data["feature_names"]]
        if "feature_names" in data
        else [f"f{i}" for i in range(X.shape[1])]
    )
    is_synth = bool(data["is_synthetic"]) if "is_synthetic" in data else True

    # Stratified train / val / holdout split
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.30, random_state=seed, stratify=y)
    X_val, X_te, y_val, y_te = train_test_split(
        X_tmp, y_tmp, test_size=0.50, random_state=seed, stratify=y_tmp
    )

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr).astype(np.float32)
    X_val_s = scaler.transform(X_val).astype(np.float32)
    X_te_s = scaler.transform(X_te).astype(np.float32)

    # Baseline 1: Logistic Regression
    lr_clf = LogisticRegression(max_iter=1000, random_state=seed)
    lr_clf.fit(X_tr_s, y_tr)
    lr_probs = lr_clf.predict_proba(X_te_s)[:, 1]
    lr_metrics = {
        **ignition_metrics(lr_probs, y_te),
        "accuracy": round(float(accuracy_score(y_te >= 0.5, lr_probs >= 0.5)), 4),
    }
    log_model_run(
        "ignition_baseline_logreg",
        {"model": "LogisticRegression", "seed": seed, "is_synthetic": is_synth},
        lr_metrics,
        tags={"task": "ignition", "is_synthetic": str(is_synth).lower()},
    )

    # Baseline 2: HistGradientBoostingClassifier
    hgb = HistGradientBoostingClassifier(
        max_iter=200, learning_rate=0.08, max_depth=6, random_state=seed
    )
    hgb.fit(X_tr_s, y_tr)
    hgb_probs = hgb.predict_proba(X_te_s)[:, 1]
    hgb_metrics = {
        **ignition_metrics(hgb_probs, y_te),
        "accuracy": round(float(accuracy_score(y_te >= 0.5, hgb_probs >= 0.5)), 4),
    }
    log_model_run(
        "ignition_baseline_hgb",
        {"model": "HistGradientBoosting", "seed": seed, "is_synthetic": is_synth},
        hgb_metrics,
        tags={"task": "ignition", "is_synthetic": str(is_synth).lower()},
    )

    # PyTorch IgnitionMLP (normalized residual MLP + cosine LR + best-val checkpoint)
    hidden_dims = list(m_cfg["hidden_dims"])
    dropout = float(m_cfg["dropout"])
    epochs = int(m_cfg["epochs"])
    lr = float(m_cfg["lr"])
    wd = float(m_cfg.get("weight_decay", 1e-4))

    model = IgnitionMLP(in_features=X.shape[1], hidden_dims=hidden_dims, dropout=dropout)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    crit = nn.BCEWithLogitsLoss()
    loader = DataLoader(
        TensorDataset(torch.from_numpy(X_tr_s), torch.from_numpy(y_tr)),
        batch_size=int(m_cfg["batch_size"]),
        shuffle=True,
    )

    x_val_t = torch.from_numpy(X_val_s)
    y_val_t = torch.from_numpy(y_val)
    best_val_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None

    for _ in range(epochs):
        model.train()
        for xb, yb in loader:
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            val_loss = float(crit(model(x_val_t), y_val_t).item())
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        val_logits = model(x_val_t)
        te_logits = model(torch.from_numpy(X_te_s))

    temp_scaler = TemperatureScaler()
    temp = temp_scaler.fit(val_logits, y_val_t)
    val_probs = torch.sigmoid(temp_scaler(val_logits)).detach().numpy()
    best_thr = _tune_threshold(val_probs, y_val)

    mlp_probs = torch.sigmoid(temp_scaler(te_logits)).detach().numpy()
    mlp_metrics = {
        **ignition_metrics(mlp_probs, y_te),
        "accuracy": round(float(accuracy_score(y_te >= 0.5, mlp_probs >= best_thr)), 4),
        "temperature": round(temp, 4),
        "threshold": best_thr,
    }

    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    ckpt = out_p / "ignition_mlp.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "in_features": int(X.shape[1]),
            "hidden_dims": hidden_dims,
            "dropout": dropout,
            "temperature": float(temp),
            "threshold": float(best_thr),
            "scaler_mean": scaler.mean_.astype(np.float32),
            "scaler_scale": scaler.scale_.astype(np.float32),
            "feature_names": feature_names,
        },
        ckpt,
    )

    run_id = log_model_run(
        "ignition_pytorch_mlp",
        {
            "model": "IgnitionMLP",
            "epochs": epochs,
            "lr": lr,
            "hidden_dims": hidden_dims,
            "seed": seed,
            "n_samples": len(X),
            "is_synthetic": is_synth,
        },
        mlp_metrics,
        tags={"task": "ignition", "is_synthetic": str(is_synth).lower()},
        artifact_path=ckpt,
    )

    summary = {
        "task": "ignition",
        "is_synthetic_holdout": is_synth,
        "n_train": int(len(X_tr)),
        "n_val": int(len(X_val)),
        "n_test": int(len(X_te)),
        "mlflow_run_id": run_id,
        "baseline_logreg": lr_metrics,
        "baseline_hgb": hgb_metrics,
        "pytorch_mlp_calibrated": mlp_metrics,
    }
    (out_p / "ignition_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def train_and_evaluate_spread(
    data_path: str | Path = "data/processed/synthetic/spread_sequences.npz",
    models_cfg_path: str | Path = "configs/models.yaml",
    out_dir: str | Path = "reports",
    epochs: int | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Train ResidualSpreadUNet vs. persistence and physics-only baselines."""
    cfg = load_models_config(models_cfg_path)
    t_cfg = cfg["tracking"]
    m_cfg = cfg["spread_net"]
    use_epochs = int(epochs if epochs is not None else int(m_cfg["epochs"]))
    base_channels = int(m_cfg["base_channels"])
    lr = float(m_cfg["lr"])
    wd = float(m_cfg.get("weight_decay", 1e-4))
    setup_mlflow(t_cfg["mlflow_uri"], t_cfg["experiment_name"])

    torch.manual_seed(seed)
    np.random.seed(seed)

    data = np.load(data_path)
    x = data["x"].astype(np.float32)
    p_phys = data["p_physics"].astype(np.float32)
    y = data["y_horizons"].astype(np.float32)
    is_synth = bool(data["is_synthetic"]) if "is_synthetic" in data else True

    n = len(x)
    n_tr = max(1, int(0.65 * n))
    n_val = max(1, int(0.15 * n))
    x_tr, x_val, x_te = x[:n_tr], x[n_tr : n_tr + n_val], x[n_tr + n_val :]
    p_tr, p_val, p_te = p_phys[:n_tr], p_phys[n_tr : n_tr + n_val], p_phys[n_tr + n_val :]
    y_tr, y_val, y_te = y[:n_tr], y[n_tr : n_tr + n_val], y[n_tr + n_val :]

    horizon_labels = ("1h", "3h", "6h")

    # Baseline 1: Persistence (initial burning mask repeated for all horizons)
    persist_preds = np.repeat(x_te[:, 0:1, :, :], repeats=3, axis=1)
    persist_metrics = {
        h: mask_metrics(persist_preds[:, i], y_te[:, i]) for i, h in enumerate(horizon_labels)
    }
    log_model_run(
        "spread_baseline_persistence",
        {"model": "persistence", "is_synthetic": is_synth},
        {f"{h}_{k}": v for h, md in persist_metrics.items() for k, v in md.items()},
        tags={"task": "spread", "is_synthetic": str(is_synth).lower()},
    )

    # Baseline 2: Physics-only ensemble
    phys_metrics = {
        h: mask_metrics(p_te[:, i], y_te[:, i]) for i, h in enumerate(horizon_labels)
    }
    log_model_run(
        "spread_baseline_physics_only",
        {"model": "physics_only_mc", "is_synthetic": is_synth},
        {f"{h}_{k}": v for h, md in phys_metrics.items() for k, v in md.items()},
        tags={"task": "spread", "is_synthetic": str(is_synth).lower()},
    )

    # PyTorch ResidualSpreadUNet with wind-consistent augmentation + best-val-IoU checkpoint
    model = ResidualSpreadUNet(
        in_channels=x.shape[1],
        out_horizons=y.shape[1],
        base_channels=base_channels,
        dropout=0.15,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, use_epochs))
    loader = DataLoader(
        TensorDataset(torch.from_numpy(x_tr), torch.from_numpy(p_tr), torch.from_numpy(y_tr)),
        batch_size=int(m_cfg["batch_size"]),
        shuffle=True,
    )

    x_val_t = torch.from_numpy(x_val)
    p_val_t = torch.from_numpy(p_val)
    best_val_iou = -1.0
    best_state: dict[str, torch.Tensor] | None = None

    for _ in range(use_epochs):
        model.train()
        for xb, pb, yb in loader:
            xb_a, pb_a, yb_a = _augment_spread_batch(xb, pb, yb)
            opt.zero_grad()
            logits = model(xb_a, pb_a)
            loss = _bce_dice_loss(logits, yb_a)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            v_probs = torch.sigmoid(model(x_val_t, p_val_t)).numpy()
        mean_iou = float(
            np.mean([mask_metrics(v_probs[:, i], y_val[:, i])["iou"] for i in range(y.shape[1])])
        )
        if mean_iou > best_val_iou:
            best_val_iou = mean_iou
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        te_logits = model(torch.from_numpy(x_te), torch.from_numpy(p_te))
        te_probs = torch.sigmoid(te_logits).numpy()

    unet_metrics = {
        h: mask_metrics(te_probs[:, i], y_te[:, i]) for i, h in enumerate(horizon_labels)
    }

    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    ckpt = out_p / "spread_residual_unet.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "in_channels": int(x.shape[1]),
            "base_channels": base_channels,
            "out_horizons": int(y.shape[1]),
            "dropout": 0.15,
        },
        ckpt,
    )

    run_id = log_model_run(
        "spread_pytorch_residual_unet",
        {
            "model": "ResidualSpreadUNet",
            "epochs": use_epochs,
            "lr": lr,
            "base_channels": base_channels,
            "n_episodes": n,
            "seed": seed,
            "is_synthetic": is_synth,
        },
        {f"{h}_{k}": v for h, md in unet_metrics.items() for k, v in md.items()},
        tags={"task": "spread", "is_synthetic": str(is_synth).lower()},
        artifact_path=ckpt,
    )

    summary = {
        "task": "spread",
        "is_synthetic_holdout": is_synth,
        "n_train": int(len(x_tr)),
        "n_val": int(len(x_val)),
        "n_test": int(len(x_te)),
        "mlflow_run_id": run_id,
        "persistence": persist_metrics,
        "physics_only": phys_metrics,
        "residual_unet": unet_metrics,
    }
    (out_p / "spread_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
