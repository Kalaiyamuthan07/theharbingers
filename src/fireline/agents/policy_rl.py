"""Optional PyTorch RL policy stub (stretch upgrade — greedy coordinator stays default)."""

from __future__ import annotations

import torch
import torch.nn as nn


class DispatchPolicyNet(nn.Module):
    """Lightweight actor-critic CNN head stub for future RL dispatch experiments."""

    def __init__(self, in_channels: int = 8, action_dim: int = 64) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
            nn.Linear(16 * 16, 64),
            nn.ReLU(inplace=True),
        )
        self.actor = nn.Linear(64, action_dim)
        self.critic = nn.Linear(64, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feat = self.encoder(x)
        return self.actor(feat), self.critic(feat)
