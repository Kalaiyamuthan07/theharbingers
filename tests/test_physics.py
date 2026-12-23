"""Unit tests for the cellular-automata physics engine."""

import numpy as np

from fireline.simulation.physics import (
    BURNING,
    UNBURNED,
    PhysicsParams,
    compute_spread_probabilities,
    step_spread,
)


def _flat_landscape(shape=(32, 32), elev=1000.0, fuel=0.8, moisture=0.10):
    state = np.full(shape, UNBURNED, dtype=np.uint8)
    state[shape[0] // 2, shape[1] // 2] = BURNING
    intensity = np.where(state == BURNING, 1.0, 0.0).astype(np.float32)
    burn_age = np.zeros(shape, dtype=np.int32)
    elevation = np.full(shape, elev, dtype=np.float32)
    fuel_density = np.full(shape, fuel, dtype=np.float32)
    fuel_moisture = np.full(shape, moisture, dtype=np.float32)
    return state, intensity, burn_age, elevation, fuel_density, fuel_moisture


def test_wind_biases_spread_downwind():
    state, intensity, _, elev, fuel, moist = _flat_landscape()
    # Strong westerly wind blowing toward EAST (+u, 0)
    wu = np.full(state.shape, 8.0, dtype=np.float32)
    wv = np.zeros(state.shape, dtype=np.float32)
    probs = compute_spread_probabilities(state, intensity, elev, fuel, moist, wu, wv)
    mid_r, mid_c = state.shape[0] // 2, state.shape[1] // 2
    assert probs[mid_r, mid_c + 1] > probs[mid_r, mid_c - 1]


def test_slope_accelerates_upslope():
    state, intensity, _, elev, fuel, moist = _flat_landscape()
    # Elevation rises toward the EAST (+col)
    rr, cc = np.meshgrid(np.arange(state.shape[0]), np.arange(state.shape[1]), indexing="ij")
    elev = (1000.0 + 40.0 * cc).astype(np.float32)
    wu = np.zeros(state.shape, dtype=np.float32)
    wv = np.zeros(state.shape, dtype=np.float32)
    probs = compute_spread_probabilities(state, intensity, elev, fuel, moist, wu, wv)
    mid_r, mid_c = state.shape[0] // 2, state.shape[1] // 2
    assert probs[mid_r, mid_c + 1] > probs[mid_r, mid_c - 1]


def test_non_burnable_and_saturated_cells_do_not_ignite():
    state, intensity, burn_age, elev, fuel, moist = _flat_landscape(fuel=0.0, moisture=0.10)
    wu = np.full(state.shape, 5.0, dtype=np.float32)
    wv = np.zeros(state.shape, dtype=np.float32)
    rng = np.random.default_rng(7)
    next_state, _, _, probs = step_spread(
        state, intensity, burn_age, elev, fuel, moist, wu, wv, rng
    )
    assert float(probs.max()) == 0.0
    assert int((next_state == BURNING).sum()) == 1


def test_step_spread_is_deterministic_with_seed():
    args = _flat_landscape()
    wu = np.full(args[0].shape, 5.0, dtype=np.float32)
    wv = np.full(args[0].shape, 2.0, dtype=np.float32)
    s1, _, _, p1 = step_spread(
        *args[:3], *args[3:], wu, wv, np.random.default_rng(123), params=PhysicsParams()
    )
    s2, _, _, p2 = step_spread(
        *args[:3], *args[3:], wu, wv, np.random.default_rng(123), params=PhysicsParams()
    )
    assert np.array_equal(s1, s2)
    assert np.allclose(p1, p2)
