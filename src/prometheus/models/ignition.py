"""Tabular PyTorch MLP for calibrated wildfire ignition probability."""

from __future__ import annotations

import torch
import torch.nn as nn


class IgnitionMLP(nn.Module):
    """Normalized tabular MLP with residual skip path predicting ignition logits.

    Keeps ``self.net[0]`` as the first ``nn.Linear`` layer so downstream feature
    attribution utilities can read ``state_dict["net.0.weight"]`` directly.
    """

    def __init__(
        self,
        in_features: int,
        hidden_dims: list[int] | tuple[int, ...] = (128, 64, 32),
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.hidden_dims = list(hidden_dims)
        self.dropout = float(dropout)

        layers: list[nn.Module] = []
        prev = in_features
        for h in hidden_dims:
            layers.extend(
                [
                    nn.Linear(prev, h),
                    nn.LayerNorm(h),
                    nn.SiLU(),
                    nn.Dropout(p=dropout),
                ]
            )
            prev = h
        self.net = nn.Sequential(*layers)
        self.head = nn.Linear(prev, 1)
        self.skip = nn.Linear(in_features, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (self.head(self.net(x)) + self.skip(x)).squeeze(-1)
