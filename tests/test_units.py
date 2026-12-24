"""Unit state machine & constraint tests for Prometheus agents."""

from prometheus.agents.units import AgentUnit, UnitState, load_fleet


def test_load_fleet_from_config():
    fleet = load_fleet("configs/agents.yaml")
    assert len(fleet) >= 4
    types = {u.unit_type for u in fleet}
    assert {"crew", "engine", "helicopter", "bulldozer"}.issubset(types)


def test_unit_cooldown_and_refill_state_machine():
    engine = AgentUnit(
        unit_id="E_TEST",
        unit_type="engine",
        row=10.0,
        col=10.0,
        speed_road=5.0,
        speed_offroad=1.0,
        capacity=2,
        action_radius=1,
        suppress_duration_steps=6,
        cooldown_steps=2,
        refill_at_water=True,
        ignores_terrain=False,
    )
    assert engine.is_available
    engine.record_action()
    assert not engine.is_available
    assert engine.state == UnitState.COOLDOWN
    engine.tick()
    assert engine.is_available

    # Second drop exhausts capacity -> enters REFILL
    engine.record_action()
    assert engine.state == UnitState.REFILL
    assert not engine.is_available
    engine.tick()
    engine.tick()
    assert engine.state == UnitState.IDLE
    assert engine.drops_remaining == 2
