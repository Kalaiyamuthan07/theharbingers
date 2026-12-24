"""Assignment solver, O2 look-ahead, and O3 dozer firebreak planner tests."""

import numpy as np

from prometheus.agents.units import AgentUnit, UnitState
from prometheus.optimisation.assignment import TargetCandidate, hungarian_assign
from prometheus.optimisation.firebreak import plan_dozer_firebreaks
from prometheus.simulation.engine import BURNING, UNBURNED


def test_hungarian_excludes_cooldown_and_refill_units():
    ready = AgentUnit("U_OK", "crew", 5.0, 5.0, 2.0, 2.0, 3, 1, 6, 2, False, False)
    cooling = AgentUnit(
        "U_COOL",
        "crew",
        5.0,
        5.0,
        2.0,
        2.0,
        3,
        1,
        6,
        2,
        False,
        False,
        state=UnitState.COOLDOWN,
        cooldown_remaining=2,
    )
    refilling = AgentUnit(
        "U_REF",
        "engine",
        5.0,
        5.0,
        5.0,
        1.0,
        4,
        1,
        6,
        3,
        True,
        False,
        state=UnitState.REFILL,
        cooldown_remaining=3,
    )
    targets = [TargetCandidate(6, 6, 0.9), TargetCandidate(7, 7, 0.8)]
    actions = hungarian_assign([ready, cooling, refilling], targets)
    assigned_ids = {a.unit_id for a in actions}
    assert "U_OK" in assigned_ids
    assert "U_COOL" not in assigned_ids
    assert "U_REF" not in assigned_ids


def test_dozer_firebreak_planner_targets_downwind_unburned_cell():
    dozer = AgentUnit("D1", "bulldozer", 30.0, 30.0, 1.0, 1.0, -1, 0, 0, 0, False, False)
    grid = np.full((64, 64), UNBURNED, dtype=np.int64)
    grid[30:33, 30:33] = BURNING
    # Wind blowing FROM West (270) -> TOWARDS East (+col)
    actions = plan_dozer_firebreaks([dozer], grid, wind_dir_from_deg=270.0, lead_distance_cells=4.0)
    assert len(actions) == 1
    assert actions[0].action_type == "firebreak"
    assert actions[0].target_col > 32
