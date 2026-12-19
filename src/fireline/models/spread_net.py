"""Compact PyTorch U-Net spread surrogate with physics residual head.

Predicts burn probability logits at +1h, +3h, and +6h horizons using:
    logit(p) = logit(p_physics) + g_theta(x)
"""

from __future__ import annotations

import torch
import torch.nn as nn


class _DoubleConv(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.15) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Dropout2d(p=dropout),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ResidualSpreadUNet(nn.Module):
    """U-Net predicting multi-horizon burn-mask residual logits `[B, H, 64, 64]`."""

    def __init__(
        self,
        in_channels: int = 8,
        out_horizons: int = 3,
        base_channels: int = 16,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        c = base_channels
        self.enc1 = _DoubleConv(in_channels, c, dropout=dropout)
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = _DoubleConv(c, c * 2, dropout=dropout)
        self.pool2 = nn.MaxPool2d(2)
        self.bottleneck = _DoubleConv(c * 2, c * 4, dropout=dropout)

        self.up2 = nn.ConvTranspose2d(c * 4, c * 2, kernel_size=2, stride=2)
        self.dec2 = _DoubleConv(c * 4, c * 2, dropout=dropout)
        self.up1 = nn.ConvTranspose2d(c * 2, c, kernel_size=2, stride=2)
        self.dec1 = _DoubleConv(c * 2, c, dropout=dropout)

        self.residual_head = nn.Conv2d(c, out_horizons, kernel_size=1)
        # Initialize residual near zero so training starts from the physics baseline
        nn.init.zeros_(self.residual_head.weight)
        nn.init.zeros_(self.residual_head.bias)

    def forward(self, x: torch.Tensor, physics_probs: torch.Tensor) -> torch.Tensor:
        """Return calibrated logits `logit(p_physics) + g_theta(x)`."""
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        b = self.bottleneck(self.pool2(e2))
        d2 = self.dec2(torch.cat([self.up2(b), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        residual = self.residual_head(d1)
        p_clamped = physics_probs.clamp(1e-4, 1.0 - 1e-4)
        base_logits = torch.logit(p_clamped)
        return base_logits + residual
