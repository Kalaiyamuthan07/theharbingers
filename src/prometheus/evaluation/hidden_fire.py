"""Hidden-fire dispatch test: crews act on the Blackout estimate, never on the true fire.

Each episode simulates a true fire, turns it into sensor packets (real CAL01 schedule: which source
looked at which cell, when, and how late it arrived; readings drawn from the fitted sensor model),
and re-runs the local filter as packets arrive. Crews plan on that estimate. They only learn the
truth within ``CREW_SIGHT_CELLS`` of where they stand, and radio it back as confirmed reports.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
import torch

from prometheus.blackout.local_filter import run_local_filter
from prometheus.blackout.packets import PacketStream, ThermalPacket, rc_to_cell_id
from prometheus.blackout.sensors import SensorModel
from prometheus.simulation.engine import (
    BURNED,
    BURNING,
    SUPPRESSED,
    UNBURNED,
    FireSim,
    SimBatchState,
)

CREW_SIGHT_CELLS = 2.0
# Lowest chance at which a cell is offered as a target. O4 weighs targets by probability, so it can
# consider faint fire; the other strategies cannot and would chase guesses.
BELIEVED_ACTIVE = {"O4": 0.07}
BELIEVED_ACTIVE_DEFAULT = 0.35
CREW_SOURCE = "CREW"
CREW_ERROR = (0.02, 0.02)  # false alarm, miss
# Faults seen in the organiser feeds, moved earlier so they fall inside a five-hour episode.
SOURCE_FAULTS = {"DRONE_B": (8, 20, 0.15), "GROUND_A": (14, 26, -0.10)}


class HiddenFireObserver:
    """Turns the true fire into packets and gives planners an estimated state instead."""

    def __init__(
        self,
        sim: FireSim,
        template: PacketStream,
        sensors: SensorModel,
        terrain: dict[str, Any],
        ignition: tuple[int, int],
        seed: int,
        max_steps: int,
        strategy_id: str = "",
        n_members: int = 64,
        refresh_steps: int = 2,
        filter_options: dict[str, Any] | None = None,
    ) -> None:
        self.sim, self.sensors, self.terrain = sim, sensors, terrain
        self.ignition_cell = rc_to_cell_id(*ignition)
        self.seed, self.n_members, self.refresh = seed, n_members, refresh_steps
        self.options = filter_options or {}
        self.min_active = BELIEVED_ACTIVE.get(strategy_id, BELIEVED_ACTIVE_DEFAULT)
        self.rng = np.random.default_rng(seed + 77)
        self.schedule: dict[int, list[Any]] = {}
        for p in template.thermal:
            if p.is_valid_value and p.event_step <= max_steps:
                self.schedule.setdefault(p.event_step, []).append(p)
        self.weather_schedule: dict[int, list[Any]] = {}
        for w in template.weather:
            if w.has_valid_wind and w.event_step <= max_steps:
                self.weather_schedule.setdefault(w.event_step, []).append(w)
        self.thermal: list[Any] = []
        self.weather: list[Any] = []
        self.treated: dict[int, list[tuple[int, int]]] = {}
        self.p_active = np.zeros((64, 64), dtype=np.float32)
        self.p_out = np.zeros((64, 64), dtype=np.float32)
        self.age = np.zeros((64, 64), dtype=np.int64)
        self.p_seen = self.p_active
        self.errors: list[float] = []

    def measure(self, step: int, batch: SimBatchState) -> None:
        """Record what the sensors read from the true fire at ``step``."""
        state = batch.state[0].cpu().numpy()
        kind = np.where(state == BURNING, 1, np.isin(state, (BURNED, SUPPRESSED)) * 2)
        density = np.exp(self.sensors.log_density)
        density = density / density.sum(axis=1, keepdims=True)
        for p in self.schedule.get(step, []):
            b = self.rng.choice(density.shape[1], p=density[kind[p.row, p.col]])
            value = (b + self.rng.random()) / density.shape[1]
            start, end, bias = SOURCE_FAULTS.get(p.source_id, (0, -1, 0.0))
            value += bias if start <= step <= end else 0.0
            self.thermal.append(replace(p, thermal_value=float(np.clip(value, 0.0, 1.0))))
        speed = float(batch.wind_speed[0, 0, 0])
        direction = float(batch.wind_dir_from[0, 0, 0])
        for w in self.weather_schedule.get(step, []):
            self.weather.append(
                replace(
                    w,
                    wind_speed_mps=max(0.0, speed + self.rng.normal(0.0, 1.8)),
                    wind_from_deg=(direction + self.rng.normal(0.0, 20.0)) % 360.0,
                )
            )

    def _crew_sightings(self, step: int, state: np.ndarray, units: list[Any]) -> np.ndarray:
        """Report every cell a crew can see, and return the mask of those cells."""
        rr, cc = np.mgrid[:64, :64]
        seen = np.zeros((64, 64), dtype=bool)
        for u in units:
            seen |= np.hypot(rr - u.row, cc - u.col) <= CREW_SIGHT_CELLS
        for r, c in zip(*np.where(seen)):
            self.thermal.append(
                ThermalPacket(
                    packet_id=f"{CREW_SOURCE}-{step}-{r}-{c}",
                    scenario_id="SIM",
                    source_id=CREW_SOURCE,
                    cell_id=rc_to_cell_id(int(r), int(c)),
                    row=int(r),
                    col=int(c),
                    event_step=step,
                    available_step=step,
                    thermal_value=0.95 if state[r, c] == BURNING else 0.02,
                    quality_hint=1.0,
                    raw_unit="fraction",
                )
            )
        return seen

    def estimate(self, step: int, batch: SimBatchState, units: list[Any]) -> SimBatchState:
        """Return the state crews believe in at ``step``."""
        true = batch.state[0].cpu().numpy()
        seen = self._crew_sightings(step, true, units)
        if step % self.refresh == 0 or not self.p_active.any():
            stream = PacketStream("SIM", tuple(self.thermal), tuple(self.weather))
            est = run_local_filter(
                sim=self.sim,
                stream=stream,
                terrain=self.terrain,
                checkpoint=step,
                sensor_model=self.sensors,
                ignition_cell=self.ignition_cell,
                n_members=self.n_members,
                seed=self.seed,
                interventions=self.treated,
                trusted={CREW_SOURCE: CREW_ERROR},
                **self.options,
            )
            w = est.cell_weights
            assert w is not None
            burning = est.batch.state == BURNING
            self.p_active = (w * burning).sum(0).numpy()
            self.p_out = (w * (est.batch.state == BURNED)).sum(0).numpy()
            mean_age = (w * burning * est.batch.burn_age).sum(0).numpy()
            self.age = np.rint(mean_age / np.maximum(self.p_active, 1e-6)).astype(np.int64)

        belief = np.full((64, 64), UNBURNED, dtype=np.int64)
        belief[self.p_out >= 0.5] = BURNED
        belief[self.p_active >= self.min_active] = BURNING
        if not (belief == BURNING).any() and self.p_active.max() > 0.05:
            belief[np.unravel_index(int(self.p_active.argmax()), belief.shape)] = BURNING
        for cells in self.treated.values():
            for r, c in cells:
                belief[r, c] = SUPPRESSED
        self.errors.append(float(np.mean((self.p_active - (true == BURNING)) ** 2)))
        belief[seen] = true[seen]
        # Crew sightings are certain; everything else keeps the filter's probability.
        self.p_seen = np.where(seen, (true == BURNING).astype(np.float32), self.p_active)
        return replace(
            batch,
            state=torch.from_numpy(belief).unsqueeze(0),
            burn_age=torch.from_numpy(np.where(belief == BURNING, self.age, 0)).unsqueeze(0),
        )

    def treated_cell(self, step: int, row: int, col: int) -> None:
        self.treated.setdefault(step, []).append((row, col))
