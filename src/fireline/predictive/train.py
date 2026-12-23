"""PyTorch training loop, synthetic dataset builder, and hour-12 quick_finetune()."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from fireline.data.preprocess import stack_channels
from fireline.data.synthetic import generate_scenario
from fireline.predictive.models import FireUNet
from fireline.simulation.grid import run_simulation
from fireline.simulation.physics import BURNING


def _normalize_tensor(x: np.ndarray) -> np.ndarray:
    """Apply simple fixed scaling per channel so offline inference matches training."""
    out = x.astype(np.float32).copy()
    # Channel 0: elevation_m (~1500..2500)
    out[0] = (out[0] - 1900.0) / 400.0
    # Channel 1: slope_deg
    out[1] = out[1] / 45.0
    # Channels 2,3: fuel_density, fuel_moisture already in [0, 1]
    # Channels 4,5: wind_u, wind_v
    out[4] = out[4] / 12.0
    out[5] = out[5] / 12.0
    # Channels 6,7: prior_fire_mask, ignition_risk already in [0, 1]
    return out


class SyntheticSpreadDataset(Dataset):
    """Generates (input_tensor_t, target_fire_mask_t+1) pairs from the offline physics engine."""

    def __init__(
        self,
        scenario_cfg: dict[str, Any],
        n_episodes: int = 8,
        steps_per_ep: int = 20,
        base_seed: int = 100,
    ) -> None:
        self.samples: list[tuple[np.ndarray, np.ndarray]] = []
        for ep in range(n_episodes):
            seed = base_seed + ep
            landscape = generate_scenario(scenario_cfg=scenario_cfg, seed=seed)
            res = run_simulation(
                landscape, scenario_cfg, strategy="baseline", steps=steps_per_ep, seed=seed
            )
            for t in range(len(res.prob_history)):
                wu, wv = res.wind_history[t]
                prior = (res.grid_history[t] == BURNING).astype(np.float32)
                tensor_dict = landscape.as_tensor_dict()
                tensor_dict["wind_u_mps"] = np.full(landscape.contract.shape, wu, dtype=np.float32)
                tensor_dict["wind_v_mps"] = np.full(landscape.contract.shape, wv, dtype=np.float32)
                tensor_dict["prior_fire_mask"] = prior
                x = _normalize_tensor(stack_channels(tensor_dict))
                y = res.prob_history[t][None, :, :].astype(np.float32)
                self.samples.append((x, y))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        x, y = self.samples[idx]
        return torch.from_numpy(x), torch.from_numpy(y)


def _eval_loader(model: nn.Module, loader: DataLoader, device: torch.device) -> dict[str, float]:
    model.eval()
    criterion = nn.BCEWithLogitsLoss()
    losses: list[float] = []
    briers: list[float] = []
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb)
            loss = criterion(logits, yb)
            probs = torch.sigmoid(logits)
            losses.append(float(loss.item()))
            briers.append(float(torch.mean((probs - yb) ** 2).item()))
    return {
        "val_bce_loss": round(float(np.mean(losses)) if losses else 0.0, 5),
        "val_brier_score": round(float(np.mean(briers)) if briers else 0.0, 5),
    }


def train_model(
    scenario_cfg: dict[str, Any],
    checkpoint_path: str | Path = "data/04_predictions/fire_unet.pt",
    epochs: int = 6,
    batch_size: int = 8,
    lr: float = 1e-3,
    n_episodes: int = 6,
    steps_per_ep: int = 16,
    seed: int = 42,
) -> dict[str, Any]:
    """Train FireUNet on synthetic simulation trajectories and save checkpoint + metrics."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ds = SyntheticSpreadDataset(
        scenario_cfg, n_episodes=n_episodes, steps_per_ep=steps_per_ep, base_seed=seed
    )
    split = max(1, int(0.8 * len(ds)))
    train_ds, val_ds = torch.utils.data.random_split(ds, [split, len(ds) - split])

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model = FireUNet(in_channels=8, base_channels=16, dropout=0.15).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.BCEWithLogitsLoss()

    history: list[float] = []
    for _epoch in range(epochs):
        model.train()
        ep_losses: list[float] = []
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            ep_losses.append(float(loss.item()))
        history.append(round(float(np.mean(ep_losses)), 5))

    val_metrics = _eval_loader(model, val_loader, device)
    ckpt = Path(checkpoint_path)
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state": model.state_dict(), "in_channels": 8, "base_channels": 16}, ckpt)

    summary = {
        "architecture": "FireUNet (PyTorch, MC-dropout)",
        "device": str(device),
        "epochs": epochs,
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "final_train_bce_loss": history[-1] if history else 0.0,
        "loss_curve": history,
        **val_metrics,
        "checkpoint_path": str(ckpt),
    }
    metrics_path = ckpt.with_suffix(".metrics.json")
    metrics_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def quick_finetune(
    checkpoint_path: str | Path,
    tensor_dict: dict[str, np.ndarray],
    target_prob_map: np.ndarray,
    steps: int = 12,
    lr: float = 3e-4,
    out_path: str | Path | None = None,
) -> dict[str, Any]:
    """Fast hour-12 adaptation: fine-tune an existing FireUNet checkpoint on new data."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_p = Path(checkpoint_path)
    model = FireUNet(in_channels=8, base_channels=16, dropout=0.15).to(device)
    if ckpt_p.exists():
        payload = torch.load(ckpt_p, map_location=device, weights_only=True)
        model.load_state_dict(payload["model_state"])

    x = torch.from_numpy(_normalize_tensor(stack_channels(tensor_dict))).unsqueeze(0).to(device)
    y = torch.from_numpy(target_prob_map.astype(np.float32))[None, None, :, :].to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.BCEWithLogitsLoss()
    model.train()
    losses: list[float] = []
    for _ in range(steps):
        optimizer.zero_grad()
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()
        losses.append(round(float(loss.item()), 5))

    save_p = Path(out_path) if out_path else ckpt_p.with_name(ckpt_p.stem + "_hour12.pt")
    save_p.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state": model.state_dict(), "in_channels": 8, "base_channels": 16}, save_p)
    return {
        "finetuned_checkpoint": str(save_p),
        "steps": steps,
        "loss_start": losses[0],
        "loss_end": losses[-1],
    }
