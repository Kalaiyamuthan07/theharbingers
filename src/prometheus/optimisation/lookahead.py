"""O2 surrogate / Monte Carlo look-ahead threat map scoring."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from prometheus.models.spread_net import ResidualSpreadUNet
from prometheus.simulation.engine import BURNED, BURNING, FireSim, SimBatchState


def compute_lookahead_threat(
    sim: FireSim,
    batch: SimBatchState,
    asset_value: np.ndarray,
    horizon_steps: int = 6,
    n_rollouts: int = 4,
    seed: int = 0,
    surrogate_ckpt: str | Path | None = "reports/spread_residual_unet.pt",
) -> np.ndarray:
    """Compute future burn probability x asset value map `[64, 64]` for O2.

    Uses the trained PyTorch `ResidualSpreadUNet` surrogate when present (single
    fast forward pass) on top of the physics MC look-ahead probability.
    """
    p_acc = torch.zeros((sim.h, sim.w), dtype=torch.float32, device=sim.device)
    for k in range(max(1, n_rollouts)):
        gen = torch.Generator(device=sim.device).manual_seed(seed + 5000 + k)
        cur = SimBatchState(
            state=batch.state.clone(),
            burn_age=batch.burn_age.clone(),
            elevation=batch.elevation,
            fuel_density=batch.fuel_density,
            fuel_moisture=batch.fuel_moisture,
            wind_speed=batch.wind_speed,
            wind_dir_from=batch.wind_dir_from,
            suppression_timer=batch.suppression_timer.clone(),
        )
        for _ in range(horizon_steps):
            cur, _ = sim.step(cur, gen)
        p_acc += ((cur.state[0] == BURNING) | (cur.state[0] == BURNED)).float()
    p_phys = (p_acc / max(1, n_rollouts)).clamp(0.0, 1.0)

    # Blend with ResidualSpreadUNet surrogate if checkpoint exists on local disk
    ckpt_p = Path(surrogate_ckpt) if surrogate_ckpt else None
    if ckpt_p and ckpt_p.exists():
        try:
            payload = torch.load(ckpt_p, map_location="cpu", weights_only=True)
            net = ResidualSpreadUNet(in_channels=int(payload.get("in_channels", 8)))
            net.load_state_dict(payload["state_dict"])
            net.eval()
            rad = torch.deg2rad(batch.wind_dir_from[0])
            init_burn = (batch.state[0] == BURNING).float()
            x = torch.stack(
                [
                    init_burn,
                    (batch.elevation[0] - 1900.0) / 400.0,
                    batch.fuel_density[0],
                    batch.fuel_moisture[0],
                    batch.wind_speed[0] / 12.0,
                    torch.sin(rad),
                    torch.cos(rad),
                    torch.ones_like(init_burn),
                ],
                dim=0,
            ).unsqueeze(0)
            p_in = p_phys.unsqueeze(0).unsqueeze(0).repeat(1, 3, 1, 1)
            with torch.no_grad():
                p_surr = torch.sigmoid(net(x, p_in))[0, 0]
            p_burn = (0.5 * p_phys + 0.5 * p_surr).cpu().numpy()
        except Exception:
            p_burn = p_phys.cpu().numpy()
    else:
        p_burn = p_phys.cpu().numpy()

    return (p_burn * (0.35 + 0.65 * asset_value)).astype(np.float32)
