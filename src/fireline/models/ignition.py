"""Tabular PyTorch MLP for calibrated wildfire ignition probability."""

from __future__ import annotations

import torch
import torch.nn as nn


class IgnitionMLP(nn.Module):
    """Lightweight tabular MLP predicting ignition probability logits."""

    def __init__(
        self,
        in_features: int,
        hidden_dims: list[int] | tuple[int, ...] = (64, 32),
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        prev = in_features
        for h in hidden_dims:
            layers.extend(
                [
                    nn.Linear(prev, h),
                    nn.ReLU(inplace=True),
                    nn.Dropout(p=dropout),
                ]
            )
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)
