"""Physics-based cellular-automata wildfire simulation engine."""

from fireline.simulation.grid import FireGridState, SimulationResult, run_simulation
from fireline.simulation.physics import (
    BURNED,
    BURNING,
    CONTAINED,
    UNBURNED,
    PhysicsParams,
    step_spread,
)
from fireline.simulation.weather import WeatherEvent, WeatherModel

__all__ = [
    "BURNED",
    "BURNING",
    "CONTAINED",
    "UNBURNED",
    "FireGridState",
    "PhysicsParams",
    "SimulationResult",
    "WeatherEvent",
    "WeatherModel",
    "run_simulation",
    "step_spread",
]
