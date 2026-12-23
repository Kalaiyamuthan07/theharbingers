"""Resource allocation subpackage."""

from fireline.optimize.allocation import (
    CandidateTarget,
    assign_units_optimal,
    select_priority_targets,
)

__all__ = ["CandidateTarget", "assign_units_optimal", "select_priority_targets"]
