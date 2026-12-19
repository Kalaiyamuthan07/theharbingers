"""Synthetic data generation + training loops for IgnitionMLP and ResidualSpreadUNet.

Logs every run (including persistence, logistic-regression, and physics-only
baselines) to local MLflow (`file:./mlruns`). All metrics are labelled
`is_synthetic=true` when trained/evaluated on synthetic holdouts.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import yaml
from sklearn.linear_model import LogisticRegression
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


def generate_synthetic_datasets(
    out_dir: str | Path = "data/processed/synthetic",
    n_episodes: int = 48,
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

    # Simulate B episodes for 36 steps (6h) -> targets at +1h (6), +3h (18), +6h (36)
    batch = sim.random_batch(n_episodes, seed=seed)
    init_state = batch.state.clone()
    init_burn_mask = (init_state == BURNING).float()
    horizons = (6, 18, 36)
    targets_by_h: dict[int, torch.Tensor] = {}

    # Compute physics-only ensemble probability baseline from 4 Monte Carlo rollouts
    p_phys_acc = torch.zeros((n_episodes, len(horizons), sim.h, sim.w), dtype=torch.float32)
    n_mc = 4
    for mc in range(n_mc):
        mc_gen = torch.Generator(device=sim.device).manual_seed(seed + 10_000 + mc)
        cur = batch
        for step_idx in range(1, max(horizons) + 1):
            cur, _ = sim.step(cur, mc_gen)
            if step_idx in horizons:
                h_i = horizons.index(step_idx)
                burned_mask = ((cur.state == BURNING) | (cur.state == BURNED)).float()
                p_phys_acc[:, h_i] += burned_mask / n_mc

    # Ground-truth rollout using the primary generator
    cur = batch
    for step_idx in range(1, max(horizons) + 1):
        cur, _ = sim.step(cur, gen)
        if step_idx in horizons:
            targets_by_h[step_idx] = ((cur.state == BURNING) | (cur.state == BURNED)).float()

    y_horizons = torch.stack([targets_by_h[h] for h in horizons], dim=1)  # [B, 3, H, W]

    # Build 8-channel input tensor [B, 8, H, W]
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
            torch.full_like(init_burn_mask, 1.0),  # is_synthetic channel indicator
        ],
        dim=1,
    )

    spread_path = out_p / "spread_sequences.npz"
    np.savez_compressed(
        spread_path,
        x=x_stack.numpy().astype(np.float32),
        p_physics=p_phys_acc.numpy().astype(np.float32),
        y_horizons=y_horizons.numpy().astype(np.float32),
        horizons_steps=np.array(horizons, dtype=np.int32),
        is_synthetic=np.array(True),
    )

    # Generate synthetic tabular ignition dataset (4000 rows, physically driven label)
    rng = np.random.default_rng(seed)
    n_tab = 4000
    temp_c = rng.uniform(14.0, 44.0, n_tab)
    rh = rng.uniform(0.12, 0.90, n_tab)
    wind_mps = rng.uniform(0.5, 16.0, n_tab)
    fuel_moist = np.clip(0.05 + 0.30 * rh + rng.normal(0.0, 0.03, n_tab), 0.03, 0.45)
    ndvi = rng.uniform(0.10, 0.95, n_tab)
    slope_deg = rng.uniform(0.0, 40.0, n_tab)
    dist_road_km = rng.exponential(1.2, n_tab)
    pop_density = rng.uniform(0.0, 1.0, n_tab)

    logit = (
        -1.2
        + 0.09 * (temp_c - 28.0)
        - 3.8 * (fuel_moist - 0.16)
        + 0.14 * (wind_mps - 5.0)
        + 1.5 * (ndvi - 0.45)
        + 0.025 * slope_deg
        - 0.25 * dist_road_km
        + 0.6 * pop_density
    )
    prob = 1.0 / (1.0 + np.exp(-logit))
    y_tab = (rng.random(n_tab) < prob).astype(np.float32)

    X_tab = np.column_stack(
        [temp_c, rh, wind_mps, fuel_moist, ndvi, slope_deg, dist_road_km, pop_density]
    ).astype(np.float32)
    feature_names = np.array(
        ["temp_c", "humidity", "wind_speed", "fuel_moisture", "ndvi", "slope", "dist_road", "pop"]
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
    """Train IgnitionMLP (with temperature scaling) vs. Logistic Regression baseline."""
    cfg = load_models_config(models_cfg_path)
    t_cfg = cfg["tracking"]
    m_cfg = cfg["ignition"]
    setup_mlflow(t_cfg["mlflow_uri"], t_cfg["experiment_name"])

    torch.manual_seed(seed)
    np.random.seed(seed)

    data = np.load(data_path)
    X = data["X"].astype(np.float32)
    y = data["y"].astype(np.float32)
    is_synth = bool(data["is_synthetic"]) if "is_synthetic" in data else True

    # Train / val / holdout split
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.35, random_state=seed, stratify=y)
    X_val, X_te, y_val, y_te = train_test_split(
        X_tmp, y_tmp, test_size=0.55, random_state=seed, stratify=y_tmp
    )

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr).astype(np.float32)
    X_val_s = scaler.transform(X_val).astype(np.float32)
    X_te_s = scaler.transform(X_te).astype(np.float32)

    # Baseline: Logistic Regression
    lr_clf = LogisticRegression(max_iter=500, random_state=seed)
    lr_clf.fit(X_tr_s, y_tr)
    lr_probs = lr_clf.predict_proba(X_te_s)[:, 1]
    lr_metrics = ignition_metrics(lr_probs, y_te)
    log_model_run(
        "ignition_baseline_logreg",
        {"model": "LogisticRegression", "seed": seed, "is_synthetic": is_synth},
        lr_metrics,
        tags={"task": "ignition", "is_synthetic": str(is_synth).lower()},
    )

    # PyTorch IgnitionMLP
    model = IgnitionMLP(
        in_features=X.shape[1],
        hidden_dims=m_cfg["hidden_dims"],
        dropout=float(m_cfg["dropout"]),
    )
    opt = torch.optim.Adam(model.parameters(), lr=float(m_cfg["lr"]))
    crit = nn.BCEWithLogitsLoss()
    loader = DataLoader(
        TensorDataset(torch.from_numpy(X_tr_s), torch.from_numpy(y_tr)),
        batch_size=int(m_cfg["batch_size"]),
        shuffle=True,
    )

    for _ in range(int(m_cfg["epochs"])):
        model.train()
        for xb, yb in loader:
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        val_logits = model(torch.from_numpy(X_val_s))
        te_logits = model(torch.from_numpy(X_te_s))

    temp_scaler = TemperatureScaler()
    temp = temp_scaler.fit(val_logits, torch.from_numpy(y_val))
    mlp_probs = torch.sigmoid(temp_scaler(te_logits)).detach().numpy()
    mlp_metrics = ignition_metrics(mlp_probs, y_te)
    mlp_metrics["temperature"] = round(temp, 4)

    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    ckpt = out_p / "ignition_mlp.pt"
    torch.save({"state_dict": model.state_dict(), "temperature": temp}, ckpt)

    run_id = log_model_run(
        "ignition_pytorch_mlp",
        {
            "model": "IgnitionMLP",
            "epochs": m_cfg["epochs"],
            "lr": m_cfg["lr"],
            "seed": seed,
            "is_synthetic": is_synth,
        },
        mlp_metrics,
        tags={"task": "ignition", "is_synthetic": str(is_synth).lower()},
        artifact_path=ckpt,
    )

    summary = {
        "task": "ignition",
        "is_synthetic_holdout": is_synth,
        "mlflow_run_id": run_id,
        "baseline_logreg": lr_metrics,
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
    use_epochs = int(epochs if epochs is not None else min(12, int(m_cfg["epochs"])))
    setup_mlflow(t_cfg["mlflow_uri"], t_cfg["experiment_name"])

    torch.manual_seed(seed)
    np.random.seed(seed)

    data = np.load(data_path)
    x = data["x"].astype(np.float32)
    p_phys = data["p_physics"].astype(np.float32)
    y = data["y_horizons"].astype(np.float32)
    is_synth = bool(data["is_synthetic"]) if "is_synthetic" in data else True

    n = len(x)
    split = max(1, int(0.75 * n))
    x_tr, x_te = x[:split], x[split:]
    p_tr, p_te = p_phys[:split], p_phys[split:]
    y_tr, y_te = y[:split], y[split:]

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

    # PyTorch ResidualSpreadUNet
    model = ResidualSpreadUNet(
        in_channels=x.shape[1],
        out_horizons=y.shape[1],
        base_channels=int(m_cfg["base_channels"]),
    )
    opt = torch.optim.Adam(model.parameters(), lr=float(m_cfg["lr"]))
    crit = nn.BCEWithLogitsLoss()
    loader = DataLoader(
        TensorDataset(torch.from_numpy(x_tr), torch.from_numpy(p_tr), torch.from_numpy(y_tr)),
        batch_size=int(m_cfg["batch_size"]),
        shuffle=True,
    )

    for _ in range(use_epochs):
        model.train()
        for xb, pb, yb in loader:
            opt.zero_grad()
            logits = model(xb, pb)
            loss = crit(logits, yb)
            loss.backward()
            opt.step()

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
    torch.save({"state_dict": model.state_dict(), "in_channels": x.shape[1]}, ckpt)

    run_id = log_model_run(
        "spread_pytorch_residual_unet",
        {
            "model": "ResidualSpreadUNet",
            "epochs": use_epochs,
            "lr": m_cfg["lr"],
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
        "mlflow_run_id": run_id,
        "persistence": persist_metrics,
        "physics_only": phys_metrics,
        "residual_unet": unet_metrics,
    }
    (out_p / "spread_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
