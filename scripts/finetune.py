"""Fast frozen-backbone fine-tune hook for imported scenario data (Prompt 8).

Fine-tunes `ResidualSpreadUNet` head for a few epochs on a labelled slice,
compares against the existing champion checkpoint on a held-out slice, and
promotes ONLY if validation Brier score improves.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from prometheus.models.evaluate import mask_metrics
from prometheus.models.spread_net import ResidualSpreadUNet


def finetune_and_maybe_promote(
    data_path: str | Path = "data/processed/synthetic/spread_sequences.npz",
    champion_ckpt: str | Path = "reports/spread_residual_unet.pt",
    epochs: int = 5,
    lr: float = 5e-4,
) -> dict[str, object]:
    data = np.load(data_path)
    x = torch.from_numpy(data["x"].astype(np.float32))
    p_phys = torch.from_numpy(data["p_physics"].astype(np.float32))
    y = torch.from_numpy(data["y_horizons"].astype(np.float32))

    split = max(1, int(0.75 * len(x)))
    x_tr, x_val = x[:split], x[split:]
    p_tr, p_val = p_phys[:split], p_phys[split:]
    y_tr, y_val = y[:split], y[split:]

    ckpt_p = Path(champion_ckpt)
    model = ResidualSpreadUNet(in_channels=x.shape[1], out_horizons=y.shape[1])
    if ckpt_p.exists():
        payload = torch.load(ckpt_p, map_location="cpu", weights_only=True)
        model.load_state_dict(payload["state_dict"])

    model.eval()
    with torch.no_grad():
        base_probs = torch.sigmoid(model(x_val, p_val)).numpy()
    base_brier = float(mask_metrics(base_probs[:, 0], y_val[:, 0].numpy())["brier"])

    # Freeze encoder/bottleneck, fine-tune only decoder/residual head
    for name, param in model.named_parameters():
        if name.startswith(("enc1", "enc2", "bottleneck")):
            param.requires_grad = False

    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
    crit = nn.BCEWithLogitsLoss()
    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        loss = crit(model(x_tr, p_tr), y_tr)
        loss.backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        ft_probs = torch.sigmoid(model(x_val, p_val)).numpy()
    ft_brier = float(mask_metrics(ft_probs[:, 0], y_val[:, 0].numpy())["brier"])

    promoted = ft_brier < base_brier
    out_ckpt = ckpt_p.with_name(ckpt_p.stem + "_finetuned.pt")
    if promoted:
        torch.save({"state_dict": model.state_dict(), "in_channels": x.shape[1]}, out_ckpt)

    return {
        "champion_brier_1h": base_brier,
        "finetuned_brier_1h": ft_brier,
        "promoted": promoted,
        "saved_checkpoint": str(out_ckpt) if promoted else None,
        "epochs": epochs,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Frozen-backbone fine-tune hook.")
    parser.add_argument("--data", default="data/processed/synthetic/spread_sequences.npz")
    parser.add_argument("--champion", default="reports/spread_residual_unet.pt")
    parser.add_argument("--epochs", type=int, default=5)
    args = parser.parse_args()
    print(json.dumps(finetune_and_maybe_promote(args.data, args.champion, args.epochs), indent=2))


if __name__ == "__main__":
    main()
