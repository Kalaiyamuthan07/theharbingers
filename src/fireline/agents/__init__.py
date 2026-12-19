"""Multi-agent firefighting units and dispatch coordinators."""

from fireline.agents.coordinator import GreedyCoordinator
from fireline.agents.unit import FirefightingUnit

__all__ = ["FirefightingUnit", "GreedyCoordinator"]
