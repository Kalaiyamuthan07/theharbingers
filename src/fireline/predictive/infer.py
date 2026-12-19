"""Inference wrapper producing calibrated spread probability + MC-dropout uncertainty."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from fireline.data.preprocess import stack_channels
from fireline.predictive.models import FireUNet
from fireline.predictive.train import _normalize_tensor


def predict_spread_with_uncertainty(
    tensor_dict: dict[str, np.ndarray],
    checkpoint_path: str | Path = "data/04_predictions/fire_unet.pt",
    mc_samples: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (mean_probability_map, std_uncertainty_map), each shape (H, W).

    Uses MC-dropout (dropout left enabled during inference) to provide an
    uncertainty band without any external dependencies.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_p = Path(checkpoint_path)
    model = FireUNet(in_channels=8, base_channels=16, dropout=0.15).to(device)
    if ckpt_p.exists():
        payload = torch.load(ckpt_p, map_location=device, weights_only=True)
        model.load_state_dict(payload["model_state"])

    x = torch.from_numpy(_normalize_tensor(stack_channels(tensor_dict))).unsqueeze(0).to(device)

    # Enable dropout layers for MC sampling while keeping BatchNorm in eval mode
    model.eval()
    for m in model.modules():
        if isinstance(m, torch.nn.Dropout2d):
            m.train()

    preds: list[np.ndarray] = []
    with torch.no_grad():
        for _ in range(max(1, mc_samples)):
            probs = torch.sigmoid(model(x)).squeeze(0).squeeze(0).cpu().numpy()
            preds.append(probs.astype(np.float32))

    stacked = np.stack(preds, axis=0)
    return stacked.mean(axis=0), stacked.std(axis=0)
