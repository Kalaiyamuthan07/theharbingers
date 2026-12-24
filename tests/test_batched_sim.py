"""Phase 2 tests: Batched FireSim matches single-run statistics & supports per-member params."""

from __future__ import annotations

import numpy as np
import torch

from prometheus.simulation.engine import (
    BURNED,
    BURNING,
    UNBURNED,
    FireSim,
    SimBatchState,
    load_sim_config,
)


def test_batched_step_matches_single_run_distribution() -> None:
    cfg = load_sim_config("configs/sim.yaml")
    sim = FireSim(cfg, device="cpu")
    n_members = 48
    steps = 12

    # 1. Batched run
    base = sim.random_batch(1, seed=123)
    batched = SimBatchState(
        state=base.state.expand(n_members, -1, -1).clone(),
        burn_age=base.burn_age.expand(n_members, -1, -1).clone(),
        elevation=base.elevation.expand(n_members, -1, -1).clone(),
        fuel_density=base.fuel_density.expand(n_members, -1, -1).clone(),
        fuel_moisture=base.fuel_moisture.expand(n_members, -1, -1).clone(),
        wind_speed=base.wind_speed.expand(n_members, -1, -1).clone(),
        wind_dir_from=base.wind_dir_from.expand(n_members, -1, -1).clone(),
        suppression_timer=base.suppression_timer.expand(n_members, -1, -1).clone(),
        spread_multiplier=torch.ones(n_members, dtype=torch.float32),
    )
    gen_b = torch.Generator(device=sim.device).manual_seed(999)
    for _ in range(steps):
        batched, _ = sim.step_batched(batched, gen_b)
    batched_area = (
        ((batched.state == BURNING) | (batched.state == BURNED)).sum(dim=(1, 2)).float().numpy()
    )

    # 2. Repeated single runs
    single_areas = []
    for i in range(n_members):
        cur = sim.random_batch(1, seed=123)
        gen_s = torch.Generator(device=sim.device).manual_seed(2000 + i)
        for _ in range(steps):
            cur, _ = sim.step(cur, gen_s)
        area = float(((cur.state[0] == BURNING) | (cur.state[0] == BURNED)).sum().item())
        single_areas.append(area)
    single_arr = np.asarray(single_areas, dtype=np.float32)

    # Means must match within sampling noise (< 12% relative difference)
    rel_diff = abs(float(batched_area.mean() - single_arr.mean())) / max(
        float(single_arr.mean()), 1.0
    )
    assert rel_diff < 0.12, (
        f"Batched mean {batched_area.mean():.1f} vs single {single_arr.mean():.1f}"
    )


def test_per_member_spread_multiplier_and_wind_isolation() -> None:
    cfg = load_sim_config("configs/sim.yaml")
    sim = FireSim(cfg, device="cpu")
    base = sim.random_batch(1, seed=7)
    state = torch.full((2, 64, 64), UNBURNED, dtype=torch.long)
    state[:, 32, 32] = BURNING

    batch = SimBatchState(
        state=state,
        burn_age=torch.zeros_like(state),
        elevation=base.elevation.expand(2, -1, -1).clone(),
        fuel_density=torch.full((2, 64, 64), 0.9, dtype=torch.float32),
        fuel_moisture=torch.full((2, 64, 64), 0.10, dtype=torch.float32),
        wind_speed=torch.tensor([[[1.0]], [[12.0]]], dtype=torch.float32).expand(2, 64, 64).clone(),
        wind_dir_from=torch.full((2, 64, 64), 270.0, dtype=torch.float32),
        suppression_timer=torch.zeros_like(state),
    )
    mult = torch.tensor([0.2, 2.5], dtype=torch.float32)
    gen = torch.Generator(device=sim.device).manual_seed(42)
    nxt, probs = sim.step_batched(batch, gen, spread_multiplier=mult)
    assert float(probs[1].sum()) > float(probs[0].sum()) * 3.0
    assert nxt.spread_multiplier is not None
