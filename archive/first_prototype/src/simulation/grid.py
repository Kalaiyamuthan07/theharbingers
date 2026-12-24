"""Fire grid state container and full end-to-end simulation loop."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from fireline.config import GridContract
from fireline.data.synthetic import SyntheticLandscape
from fireline.simulation.physics import (
    BURNED,
    BURNING,
    CONTAINED,
    UNBURNED,
    PhysicsParams,
    step_spread,
)
from fireline.simulation.weather import WeatherModel


@dataclass
class FireGridState:
    """Mutable simulation state on the fixed 64x64 grid."""

    landscape: SyntheticLandscape
    state: np.ndarray  # uint8 (H, W)
    intensity: np.ndarray  # float32 (H, W)
    burn_age: np.ndarray  # int32 (H, W)
    wind_u: np.ndarray  # float32 (H, W)
    wind_v: np.ndarray  # float32 (H, W)
    moisture: np.ndarray  # float32 (H, W)
    base_spread_rate: np.ndarray
    moisture_extinction: np.ndarray
    burn_duration: np.ndarray
    step_idx: int = 0

    @classmethod
    def from_landscape(cls, landscape: SyntheticLandscape) -> FireGridState:
        h, w = landscape.contract.shape
        state = np.full((h, w), UNBURNED, dtype=np.uint8)
        burning = landscape.prior_fire_mask > 0.5
        state[burning] = BURNING

        intensity = np.zeros((h, w), dtype=np.float32)
        intensity[burning] = 1.0
        burn_age = np.zeros((h, w), dtype=np.int32)

        base_rate = np.zeros((h, w), dtype=np.float32)
        m_ext = np.full((h, w), 0.30, dtype=np.float32)
        b_dur = np.full((h, w), landscape.contract.burn_duration_steps, dtype=np.int32)
        for fid, fm in landscape.fuel_models.items():
            mask = landscape.fuel_type == fid
            base_rate[mask] = fm.base_spread_rate
            m_ext[mask] = fm.moisture_extinction
            b_dur[mask] = max(fm.burn_duration_steps, 1)

        return cls(
            landscape=landscape,
            state=state,
            intensity=intensity,
            burn_age=burn_age,
            wind_u=landscape.wind_u_mps.copy(),
            wind_v=landscape.wind_v_mps.copy(),
            moisture=landscape.fuel_moisture.copy(),
            base_spread_rate=base_rate,
            moisture_extinction=m_ext,
            burn_duration=b_dur,
            step_idx=0,
        )

    @property
    def contract(self) -> GridContract:
        return self.landscape.contract

    def burning_count(self) -> int:
        return int((self.state == BURNING).sum())

    def burned_or_burning_count(self) -> int:
        return int(((self.state == BURNING) | (self.state == BURNED)).sum())

    def contained_count(self) -> int:
        return int((self.state == CONTAINED).sum())

    def active_fire_fraction(self) -> float:
        return self.burning_count() / float(self.state.size)

    def apply_suppression(
        self, row: int, col: int, strength: float, radius_cells: float = 1.5
    ) -> int:
        """Suppress burning cells within radius_cells around (row, col).

        Returns number of cells transitioned to CONTAINED.
        """
        h, w = self.state.shape
        r0 = max(0, int(np.floor(row - radius_cells)))
        r1 = min(h, int(np.ceil(row + radius_cells)) + 1)
        c0 = max(0, int(np.floor(col - radius_cells)))
        c1 = min(w, int(np.ceil(col + radius_cells)) + 1)

        suppressed = 0
        for rr in range(r0, r1):
            for cc in range(c0, c1):
                if np.hypot(rr - row, cc - col) <= radius_cells:
                    if self.state[rr, cc] == BURNING:
                        self.intensity[rr, cc] = max(0.0, self.intensity[rr, cc] - strength)
                        if self.intensity[rr, cc] <= 0.25:
                            self.state[rr, cc] = CONTAINED
                            self.intensity[rr, cc] = 0.0
                            suppressed += 1
        return suppressed


@dataclass
class SimulationResult:
    """Complete trajectory + logs returned by run_simulation."""

    strategy: str
    scenario_name: str
    steps_run: int
    contained: bool
    containment_step: int | None
    grid_history: np.ndarray  # uint8 (T+1, H, W)
    prob_history: np.ndarray  # float32 (T, H, W)
    wind_history: list[tuple[float, float]]
    event_log: list[str]
    mission_log: list[str]
    unit_trails: dict[str, list[tuple[int, int]]]
    unit_metrics: dict[str, dict[str, float]]
    data_quality: dict[str, Any] = field(default_factory=dict)
    contract: GridContract = field(default_factory=GridContract)
    burning_curve: list[int] = field(default_factory=list)
    cumulative_burned_curve: list[int] = field(default_factory=list)
    weather_events_triggered: int = 0


def run_simulation(
    landscape: SyntheticLandscape,
    scenario_cfg: dict[str, Any],
    strategy: str = "baseline",
    coordinator: Any | None = None,
    risk_map: np.ndarray | None = None,
    steps: int | None = None,
    params: PhysicsParams | None = None,
    seed: int | None = None,
) -> SimulationResult:
    """Run a deterministic wildfire simulation under the requested intervention strategy.

    Strategies:
      - 'baseline': no firefighting intervention (control run)
      - 'greedy_optimised': multi-agent dispatch via coordinator + linear_sum_assignment
    """
    use_seed = int(landscape.seed if seed is None else seed)
    rng = np.random.default_rng(use_seed)
    n_steps = int(steps if steps is not None else scenario_cfg.get("steps", 60))
    weather = WeatherModel.from_config(scenario_cfg.get("weather"))
    grid = FireGridState.from_landscape(landscape)
    phys = params or PhysicsParams(cell_size_m=landscape.contract.cell_size_m)

    grid_history = [grid.state.copy()]
    prob_history: list[np.ndarray] = []
    wind_history: list[tuple[float, float]] = []
    event_log: list[str] = []
    mission_log: list[str] = []
    burning_curve = [grid.burning_count()]
    cumulative_burned_curve = [grid.burned_or_burning_count()]

    zero_fire_streak = 0
    containment_step: int | None = None
    weather_events_triggered = 0

    if strategy != "baseline" and coordinator is not None:
        coordinator.reset(scenario_cfg.get("fleet", []))

    for t in range(n_steps):
        grid.step_idx = t
        wu, wv, moist, ev_label = weather.update_fields(
            t, grid.state.shape, landscape.fuel_moisture
        )
        grid.wind_u = wu
        grid.wind_v = wv
        grid.moisture = moist
        wind_history.append((float(wu.mean()), float(wv.mean())))
        if ev_label:
            weather_events_triggered += 1
            msg = f"[Step {t:02d} | {t * int(grid.contract.step_minutes):03d}m] WEATHER: {ev_label}"
            event_log.append(msg)
            mission_log.append(msg)

        # Agent dispatch & suppression BEFORE spread step
        if strategy != "baseline" and coordinator is not None:
            step_logs = coordinator.step(
                grid=grid,
                risk_map=risk_map if risk_map is not None else landscape.ignition_risk,
                step_idx=t,
                suppression_radius=grid.contract.suppression_radius_cells,
            )
            mission_log.extend(step_logs)

        # Advance physics engine
        next_state, next_intensity, next_age, ignite_prob = step_spread(
            state=grid.state,
            intensity=grid.intensity,
            burn_age=grid.burn_age,
            elevation_m=landscape.elevation_m,
            fuel_density=landscape.fuel_density,
            fuel_moisture=grid.moisture,
            wind_u_mps=grid.wind_u,
            wind_v_mps=grid.wind_v,
            rng=rng,
            base_spread_rate=grid.base_spread_rate,
            moisture_extinction=grid.moisture_extinction,
            burn_duration=grid.burn_duration,
            params=phys,
        )
        grid.state = next_state
        grid.intensity = next_intensity
        grid.burn_age = next_age

        grid_history.append(grid.state.copy())
        prob_history.append(ignite_prob)
        b_now = grid.burning_count()
        burning_curve.append(b_now)
        cumulative_burned_curve.append(grid.burned_or_burning_count())

        if b_now == 0:
            zero_fire_streak += 1
            if (
                containment_step is None
                and zero_fire_streak >= grid.contract.containment_patience_steps
            ):
                containment_step = max(0, t - grid.contract.containment_patience_steps + 1)
                mission_log.append(
                    f"[Step {containment_step:02d}] FIRE CONTAINED (0 active cells)."
                )
                if strategy != "baseline":
                    break
        else:
            zero_fire_streak = 0

    unit_trails: dict[str, list[tuple[int, int]]] = {}
    unit_metrics: dict[str, dict[str, float]] = {}
    if strategy != "baseline" and coordinator is not None:
        unit_trails = coordinator.get_trails()
        unit_metrics = coordinator.get_unit_metrics()

    return SimulationResult(
        strategy=strategy,
        scenario_name=str(scenario_cfg.get("scenario_name", "unnamed")),
        steps_run=len(prob_history),
        contained=containment_step is not None,
        containment_step=containment_step,
        grid_history=np.stack(grid_history, axis=0),
        prob_history=np.stack(prob_history, axis=0)
        if prob_history
        else np.zeros((0, *grid.state.shape), dtype=np.float32),
        wind_history=wind_history,
        event_log=event_log,
        mission_log=mission_log,
        unit_trails=unit_trails,
        unit_metrics=unit_metrics,
        contract=grid.contract,
        burning_curve=burning_curve,
        cumulative_burned_curve=cumulative_burned_curve,
        weather_events_triggered=weather_events_triggered,
    )
