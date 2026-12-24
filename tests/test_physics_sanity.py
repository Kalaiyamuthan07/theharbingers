"""Physics sanity tests for the vectorised PyTorch FireSim engine."""

import torch

from prometheus.simulation.engine import (
    BURNED,
    BURNING,
    NONFUEL,
    UNBURNED,
    FireSim,
    SimBatchState,
    load_sim_config,
)


def _make_uniform_batch(
    elev: torch.Tensor | None = None,
    fuel: float = 0.8,
    moisture: float = 0.10,
    wind_speed: float = 0.0,
    wind_dir_from: float = 270.0,
) -> SimBatchState:
    h = w = 64
    state = torch.full((1, h, w), UNBURNED, dtype=torch.long)
    state[0, 31:33, 31:33] = BURNING
    elevation = elev if elev is not None else torch.full((1, h, w), 1000.0)
    return SimBatchState(
        state=state,
        burn_age=torch.zeros_like(state),
        elevation=elevation,
        fuel_density=torch.full((1, h, w), fuel),
        fuel_moisture=torch.full((1, h, w), moisture),
        wind_speed=torch.full((1, h, w), wind_speed),
        wind_dir_from=torch.full((1, h, w), wind_dir_from),
        suppression_timer=torch.zeros_like(state),
    )


def _rollout_burned(batch: SimBatchState, steps: int = 12, seed: int = 7) -> torch.Tensor:
    sim = FireSim(load_sim_config("configs/sim.yaml"), device="cpu")
    gen = torch.Generator(device="cpu").manual_seed(seed)
    cur = batch
    for _ in range(steps):
        cur, _ = sim.step(cur, gen)
    return (cur.state[0] == BURNING) | (cur.state[0] == BURNED)


def test_stronger_wind_elongates_burn_downwind():
    # Wind blowing FROM West (270) -> TOWARDS East (+col)
    scar_calm = _rollout_burned(_make_uniform_batch(wind_speed=0.0))
    scar_wind = _rollout_burned(_make_uniform_batch(wind_speed=8.0, wind_dir_from=270.0))
    east_calm = int(scar_calm[:, 34:].sum().item())
    east_wind = int(scar_wind[:, 34:].sum().item())
    west_wind = int(scar_wind[:, :30].sum().item())
    assert east_wind > east_calm
    assert east_wind > west_wind


def test_uphill_spreads_faster_than_downhill():
    _, cc = torch.meshgrid(torch.arange(64), torch.arange(64), indexing="ij")
    elev = (1000.0 + 35.0 * cc.float()).unsqueeze(0)  # rises toward East (+col)
    scar = _rollout_burned(_make_uniform_batch(elev=elev, wind_speed=0.0))
    east_uphill = int(scar[:, 34:].sum().item())
    west_downhill = int(scar[:, :30].sum().item())
    assert east_uphill > west_downhill


def test_wetter_fuel_burns_less_and_extinction_stops_spread():
    dry = _rollout_burned(_make_uniform_batch(moisture=0.08))
    wet = _rollout_burned(_make_uniform_batch(moisture=0.25))
    saturated = _rollout_burned(_make_uniform_batch(moisture=0.45))
    assert int(dry.sum().item()) > int(wet.sum().item())
    assert int(saturated.sum().item()) == 4  # only the 2x2 ignition cells


def test_no_fuel_means_no_spread():
    batch = _make_uniform_batch(fuel=0.0, wind_speed=8.0)
    batch.state[batch.fuel_density == 0.0] = NONFUEL
    batch.state[0, 31:33, 31:33] = BURNING
    scar = _rollout_burned(batch)
    assert int(scar.sum().item()) == 4


def test_zero_wind_is_roughly_isotropic():
    scar = _rollout_burned(_make_uniform_batch(wind_speed=0.0), steps=14)
    rs, cs = torch.where(scar)
    r_span = float(rs.max() - rs.min() + 1)
    c_span = float(cs.max() - cs.min() + 1)
    ratio = r_span / max(c_span, 1.0)
    assert 0.7 <= ratio <= 1.4


def test_southerly_wind_spreads_north_plus_row():
    # terrain.csv convention: y_m = r * 100, so +row is North.
    # Wind blowing FROM South (180) -> TOWARDS North (+row).
    scar = _rollout_burned(_make_uniform_batch(wind_speed=8.0, wind_dir_from=180.0))
    north_cells = int(scar[34:, :].sum().item())
    south_cells = int(scar[:30, :].sum().item())
    assert north_cells > south_cells
