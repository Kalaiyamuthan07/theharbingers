"""Compact PyTorch U-Net with MC-dropout uncertainty for 64x64 spread prediction."""

from __future__ import annotations

import torch
import torch.nn as nn


class _ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.15) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Dropout2d(p=dropout),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class FireUNet(nn.Module):
    """Lightweight U-Net predicting next-step ignition probability logits over (B, 8, 64, 64)."""

    def __init__(
        self, in_channels: int = 8, base_channels: int = 16, dropout: float = 0.15
    ) -> None:
        super().__init__()
        c = base_channels
        self.enc1 = _ConvBlock(in_channels, c, dropout=dropout)
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = _ConvBlock(c, c * 2, dropout=dropout)
        self.pool2 = nn.MaxPool2d(2)

        self.bottleneck = _ConvBlock(c * 2, c * 4, dropout=dropout)

        self.up2 = nn.ConvTranspose2d(c * 4, c * 2, kernel_size=2, stride=2)
        self.dec2 = _ConvBlock(c * 4, c * 2, dropout=dropout)
        self.up1 = nn.ConvTranspose2d(c * 2, c, kernel_size=2, stride=2)
        self.dec1 = _ConvBlock(c * 2, c, dropout=dropout)

        self.head = nn.Conv2d(c, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        b = self.bottleneck(self.pool2(e2))
        d2 = self.dec2(torch.cat([self.up2(b), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.head(d1)
