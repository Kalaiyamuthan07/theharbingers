"""Weather evolution with scripted wind-shift and gust events."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from fireline.data.synthetic import met_wind_to_uv


@dataclass(frozen=True)
class WeatherEvent:
    """Mid-run environmental shift (e.g., wind shift / gust front / evening calm)."""

    step: int
    label: str
    wind_speed_mps: float
    wind_dir_deg: float
    relative_humidity_pct: float | None = None


@dataclass
class WeatherModel:
    """Evolves spatially heterogeneous wind (u, v) and moisture scaling over time."""

    base_wind_speed_mps: float = 6.5
    base_wind_dir_deg: float = 225.0
    gust_amplitude_mps: float = 1.5
    relative_humidity_pct: float = 28.0
    events: list[WeatherEvent] = field(default_factory=list)

    @classmethod
    def from_config(cls, cfg: dict[str, Any] | None) -> WeatherModel:
        cfg = cfg or {}
        events = [
            WeatherEvent(
                step=int(ev["step"]),
                label=str(ev.get("label", f"Event@{ev['step']}")),
                wind_speed_mps=float(ev["wind_speed_mps"]),
                wind_dir_deg=float(ev["wind_dir_deg"]),
                relative_humidity_pct=(
                    float(ev["relative_humidity_pct"])
                    if ev.get("relative_humidity_pct") is not None
                    else None
                ),
            )
            for ev in cfg.get("events", [])
        ]
        events.sort(key=lambda e: e.step)
        return cls(
            base_wind_speed_mps=float(cfg.get("initial_wind_speed_mps", 6.5)),
            base_wind_dir_deg=float(cfg.get("initial_wind_dir_deg", 225.0)),
            gust_amplitude_mps=float(cfg.get("gust_amplitude_mps", 1.5)),
            relative_humidity_pct=float(cfg.get("relative_humidity_pct", 28.0)),
            events=events,
        )

    def current_state(self, step: int) -> tuple[float, float, float, str | None]:
        """Return (speed_mps, dir_from_deg, rh_pct, triggered_event_label)."""
        speed = self.base_wind_speed_mps
        direction = self.base_wind_dir_deg
        rh = self.relative_humidity_pct
        triggered: str | None = None

        for ev in self.events:
            if step >= ev.step:
                speed = ev.wind_speed_mps
                direction = ev.wind_dir_deg
                if ev.relative_humidity_pct is not None:
                    rh = ev.relative_humidity_pct
            if step == ev.step:
                triggered = ev.label

        # Smooth periodic gust modulation (deterministic)
        gust = self.gust_amplitude_mps * 0.5 * np.sin(2.0 * np.pi * step / 12.0)
        return max(0.0, float(speed + gust)), float(direction), float(rh), triggered

    def update_fields(
        self,
        step: int,
        shape: tuple[int, int],
        base_moisture: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, str | None]:
        """Compute updated (wind_u, wind_v, fuel_moisture, event_label) arrays."""
        speed, direction, rh, event_label = self.current_state(step)
        u0, v0 = met_wind_to_uv(speed, direction)
        wind_u = np.full(shape, u0, dtype=np.float32)
        wind_v = np.full(shape, v0, dtype=np.float32)

        # Gentle moisture shift relative to initial RH
        rh_ratio = rh / max(self.relative_humidity_pct, 1.0)
        moisture = np.clip(base_moisture * (0.65 + 0.35 * rh_ratio), 0.04, 0.55).astype(np.float32)
        return wind_u, wind_v, moisture, event_label
