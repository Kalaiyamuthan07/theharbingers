"""Temperature scaling calibration for binary logits (PyTorch)."""

from __future__ import annotations

import torch
import torch.nn as nn


class TemperatureScaler(nn.Module):
    """Fits a single positive temperature parameter T minimizing NLL/BCE on validation logits."""

    def __init__(self) -> None:
        super().__init__()
        self.log_temp = nn.Parameter(torch.zeros(1))

    @property
    def temperature(self) -> float:
        return float(torch.exp(self.log_temp).item())

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        return logits / torch.exp(self.log_temp)

    def fit(self, logits: torch.Tensor, targets: torch.Tensor, steps: int = 80) -> float:
        """Optimize temperature on detached validation logits and targets."""
        logits_d = logits.detach().float()
        targets_d = targets.detach().float()
        criterion = nn.BCEWithLogitsLoss()
        optimizer = torch.optim.LBFGS([self.log_temp], lr=0.1, max_iter=steps)

        def closure() -> torch.Tensor:
            optimizer.zero_grad()
            loss = criterion(self.forward(logits_d), targets_d)
            loss.backward()
            return loss

        optimizer.step(closure)
        return self.temperature
