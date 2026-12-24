"""Cached offline PyTorch inference service for IgnitionMLP and ResidualSpreadUNet."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from prometheus.models.ignition import IgnitionMLP
from prometheus.models.spread_net import ResidualSpreadUNet
from prometheus.simulation.engine import BURNED, BURNING, FireSim, load_sim_config

DEFAULT_IGN_CKPT = Path("reports/ignition_mlp.pt")
DEFAULT_SPR_CKPT = Path("reports/spread_residual_unet.pt")
DEFAULT_SIM_CFG = Path("configs/sim.yaml")

_IGN_CACHE: dict[str, Any] = {}
_SPR_CACHE: dict[str, Any] = {}


def clear_model_caches() -> None:
    """Clear in-memory model caches (call after retraining)."""
    _IGN_CACHE.clear()
    _SPR_CACHE.clear()


def _load_ignition_bundle(ckpt_path: Path = DEFAULT_IGN_CKPT) -> dict[str, Any]:
    key = str(ckpt_path.resolve())
    mtime = ckpt_path.stat().st_mtime if ckpt_path.exists() else -1.0
    cached = _IGN_CACHE.get(key)
    if cached and cached["mtime"] == mtime:
        return cached
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Ignition checkpoint not found: {ckpt_path}")

    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    in_features = int(payload.get("in_features", 10))
    hidden_dims = list(payload.get("hidden_dims", [128, 64, 32]))
    dropout = float(payload.get("dropout", 0.15))
    model = IgnitionMLP(in_features=in_features, hidden_dims=hidden_dims, dropout=dropout)
    model.load_state_dict(payload["state_dict"])
    model.eval()

    bundle = {
        "mtime": mtime,
        "model": model,
        "temperature": float(payload.get("temperature", 1.0)),
        "threshold": float(payload.get("threshold", 0.5)),
        "scaler_mean": np.asarray(
            payload.get("scaler_mean", np.zeros(in_features)), dtype=np.float32
        ),
        "scaler_scale": np.asarray(
            payload.get("scaler_scale", np.ones(in_features)), dtype=np.float32
        ),
        "feature_names": list(
            payload.get(
                "feature_names",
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
                ],
            )
        ),
    }
    _IGN_CACHE[key] = bundle
    return bundle


def _load_spread_bundle(ckpt_path: Path = DEFAULT_SPR_CKPT) -> dict[str, Any]:
    key = str(ckpt_path.resolve())
    mtime = ckpt_path.stat().st_mtime if ckpt_path.exists() else -1.0
    cached = _SPR_CACHE.get(key)
    if cached and cached["mtime"] == mtime:
        return cached
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Spread checkpoint not found: {ckpt_path}")

    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    in_channels = int(payload.get("in_channels", 8))
    base_channels = int(payload.get("base_channels", 24))
    out_horizons = int(payload.get("out_horizons", 3))
    model = ResidualSpreadUNet(
        in_channels=in_channels,
        out_horizons=out_horizons,
        base_channels=base_channels,
        dropout=float(payload.get("dropout", 0.15)),
    )
    model.load_state_dict(payload["state_dict"])
    model.eval()

    bundle = {
        "mtime": mtime,
        "model": model,
        "in_channels": in_channels,
        "base_channels": base_channels,
        "out_horizons": out_horizons,
    }
    _SPR_CACHE[key] = bundle
    return bundle


def _risk_tier(prob: float) -> str:
    if prob >= 0.78:
        return "Extreme"
    if prob >= 0.55:
        return "High"
    if prob >= 0.30:
        return "Moderate"
    return "Low"


def predict_ignition(
    *,
    temp_c: float,
    humidity: float,
    wind_speed: float,
    fuel_moisture: float,
    ndvi: float,
    slope: float,
    dist_road: float,
    pop: float,
    ckpt_path: Path = DEFAULT_IGN_CKPT,
) -> dict[str, Any]:
    """Run calibrated PyTorch IgnitionMLP inference with local factor contributions."""
    bundle = _load_ignition_bundle(ckpt_path)
    model: IgnitionMLP = bundle["model"]
    mean: np.ndarray = bundle["scaler_mean"]
    scale: np.ndarray = np.where(bundle["scaler_scale"] == 0, 1.0, bundle["scaler_scale"])
    names: list[str] = bundle["feature_names"]
    temp = max(bundle["temperature"], 1e-3)
    threshold = bundle["threshold"]

    dryness = float(np.clip(1.0 - fuel_moisture / 0.38, 0.0, 1.0))
    wind_x_dry = (wind_speed / 10.0) * dryness
    vpd_proxy = (temp_c / 35.0) * (1.0 - humidity)

    raw_vec = np.array(
        [
            temp_c,
            humidity,
            wind_speed,
            fuel_moisture,
            ndvi,
            slope,
            dist_road,
            pop,
            wind_x_dry,
            vpd_proxy,
        ][: len(mean)],
        dtype=np.float32,
    )
    x_norm = (raw_vec - mean) / scale
    x_t = torch.from_numpy(x_norm).unsqueeze(0).requires_grad_(True)

    logit = model(x_t) / temp
    prob = float(torch.sigmoid(logit).item())

    # Local input-gradient attribution (signed contribution proxy: grad * x_norm)
    logit.backward()
    grads = x_t.grad.detach().numpy().ravel() if x_t.grad is not None else np.zeros_like(x_norm)
    impacts = grads * x_norm
    contributions = sorted(
        [
            {
                "feature": names[i] if i < len(names) else f"f{i}",
                "value": round(float(raw_vec[i]), 4),
                "impact": round(float(impacts[i]), 4),
            }
            for i in range(len(raw_vec))
        ],
        key=lambda d: abs(d["impact"]),
        reverse=True,
    )

    return {
        "model": "IgnitionMLP (PyTorch, calibrated)",
        "probability": round(prob, 4),
        "threshold": round(threshold, 4),
        "prediction": int(prob >= threshold),
        "risk_tier": _risk_tier(prob),
        "confidence": round(max(prob, 1.0 - prob), 4),
        "derived_features": {
            "wind_x_dry": round(wind_x_dry, 4),
            "vpd_proxy": round(vpd_proxy, 4),
        },
        "contributions": contributions[:8],
    }


def _enable_mc_dropout(model: torch.nn.Module) -> None:
    model.eval()
    for m in model.modules():
        if isinstance(m, (torch.nn.Dropout, torch.nn.Dropout2d)):
            m.train()


def predict_spread(
    *,
    wind_speed_mps: float = 6.0,
    wind_dir_from_deg: float = 225.0,
    fuel_moisture: float = 0.12,
    ignition_row: int = 38,
    ignition_col: int = 24,
    mc_samples: int = 6,
    seed: int = 42,
    ckpt_path: Path = DEFAULT_SPR_CKPT,
    sim_cfg_path: Path = DEFAULT_SIM_CFG,
) -> dict[str, Any]:
    """Run live ResidualSpreadUNet inference for +1h, +3h, and +6h horizons."""
    bundle = _load_spread_bundle(ckpt_path)
    model: ResidualSpreadUNet = bundle["model"]

    sim = FireSim(load_sim_config(sim_cfg_path), device="cpu")
    batch = sim.random_batch(1, seed=seed)
    batch.wind_speed.fill_(float(wind_speed_mps))
    batch.wind_dir_from.fill_(float(wind_dir_from_deg))
    batch.fuel_moisture.fill_(float(fuel_moisture))
    batch.state.zero_()
    ir = int(np.clip(ignition_row, 1, sim.h - 2))
    ic = int(np.clip(ignition_col, 1, sim.w - 2))
    batch.state[0, ir : ir + 2, ic : ic + 2] = BURNING
    init_burn_mask = (batch.state == BURNING).float()

    horizons = (6, 18, 36)
    horizon_labels = ("1h", "3h", "6h")
    n_mc = 6
    p_phys_acc = torch.zeros((1, len(horizons), sim.h, sim.w), dtype=torch.float32)
    for mc in range(n_mc):
        mc_gen = torch.Generator(device=sim.device).manual_seed(seed + 10_000 + mc)
        cur = batch
        for step_idx in range(1, max(horizons) + 1):
            cur, _ = sim.step(cur, mc_gen)
            if step_idx in horizons:
                h_i = horizons.index(step_idx)
                mask = ((cur.state == BURNING) | (cur.state == BURNED)).float()
                p_phys_acc[:, h_i] += mask / n_mc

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

    n_passes = max(1, min(12, int(mc_samples)))
    if n_passes > 1:
        _enable_mc_dropout(model)
        preds = []
        with torch.no_grad():
            for _ in range(n_passes):
                preds.append(torch.sigmoid(model(x_stack, p_phys_acc)))
        stacked = torch.stack(preds, dim=0)  # [M, 1, 3, H, W]
        mean_probs = stacked.mean(dim=0)[0].numpy()
        std_probs = stacked.std(dim=0)[0].numpy()
    else:
        model.eval()
        with torch.no_grad():
            mean_probs = torch.sigmoid(model(x_stack, p_phys_acc))[0].numpy()
        std_probs = np.zeros_like(mean_probs)

    phys_np = p_phys_acc[0].numpy()
    horizons_out: dict[str, Any] = {}
    for i, label in enumerate(horizon_labels):
        mp = mean_probs[i]
        sp = std_probs[i]
        pp = phys_np[i]
        ml_ha = float((mp >= 0.5).sum())
        phys_ha = float((pp >= 0.5).sum())
        horizons_out[label] = {
            "expected_burned_ha_ml": round(ml_ha, 1),
            "expected_burned_ha_physics": round(phys_ha, 1),
            "expected_sum_ha_ml": round(float(mp.sum()), 1),
            "max_prob": round(float(mp.max()), 4),
            "mean_uncertainty": round(float(sp[mp > 0.05].mean()) if np.any(mp > 0.05) else 0.0, 4),
            "prob_grid": mp[::2, ::2].round(3).tolist(),
            "uncertainty_grid": sp[::2, ::2].round(3).tolist(),
            "physics_grid": pp[::2, ::2].round(3).tolist(),
        }

    return {
        "model": "ResidualSpreadUNet (PyTorch, MC-dropout)",
        "mc_samples": n_passes,
        "elevation": batch.elevation[0].numpy()[::2, ::2].round(1).tolist(),
        "horizons": horizons_out,
    }
