"""Unit tests for firefighting unit constraints and Hungarian allocation."""

from fireline.agents.unit import FirefightingUnit
from fireline.optimize.allocation import CandidateTarget, assign_units_optimal


def test_cooling_down_unit_is_never_assigned():
    ready = FirefightingUnit(
        unit_id="U_READY",
        name="Ready",
        unit_type="engine",
        row=10,
        col=10,
        capacity=2,
        cooldown_steps=3,
    )
    cooling = FirefightingUnit(
        unit_id="U_COOL",
        name="Cooling",
        unit_type="engine",
        row=10,
        col=10,
        capacity=2,
        cooldown_steps=3,
        cooldown_remaining=2,
    )
    targets = [
        CandidateTarget(row=11, col=11, priority=0.95),
        CandidateTarget(row=12, col=12, priority=0.80),
    ]
    assignments = assign_units_optimal([ready, cooling], targets)
    assert "U_READY" in assignments
    assert "U_COOL" not in assignments


def test_capacity_exhaustion_triggers_cooldown():
    unit = FirefightingUnit(
        unit_id="U1",
        name="Engine-1",
        unit_type="engine",
        row=0,
        col=0,
        capacity=2,
        cooldown_steps=3,
    )
    assert unit.is_available
    unit.perform_action()
    assert unit.is_available
    unit.perform_action()
    assert unit.is_on_cooldown
    assert not unit.is_available
    assert unit.cooldown_remaining == 3

    assert not unit.tick_cooldown()
    assert not unit.tick_cooldown()
    assert unit.tick_cooldown()
    assert unit.is_available
    assert unit.actions_used == 0
