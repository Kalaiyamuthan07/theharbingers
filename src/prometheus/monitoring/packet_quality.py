"""Data-quality and drift report computed from the organiser Blackout packets."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from prometheus.blackout.packets import DEFAULT_RAW_DIR, PacketStream, load_packet_stream
from prometheus.blackout.reliability import summarize_flags
from prometheus.monitoring.drift import compute_drift_report

SCENARIOS = ("CAL01", "BLIND01", "BLIND02")


def _features(stream: PacketStream) -> dict[str, np.ndarray]:
    wind = [p for p in stream.weather if p.has_valid_wind]
    return {
        "thermal_value": np.array([p.thermal_value for p in stream.thermal if p.is_valid_value]),
        "quality_hint": np.array([p.quality_hint for p in stream.thermal]),
        "arrival_delay_steps": np.array(
            [p.available_step - p.event_step for p in stream.thermal], dtype=float
        ),
        "wind_speed_mps": np.array([p.wind_speed_mps for p in wind]),
        "wind_from_deg": np.array([p.wind_from_deg for p in wind]),
        "humidity_frac": np.array(
            [p.humidity_frac for p in stream.weather if p.humidity_frac is not None]
        ),
    }


def build_packet_quality_report(raw_dir: str | Path = DEFAULT_RAW_DIR) -> dict[str, Any]:
    """Count every defect found and fixed, and compare each BLIND feed with CAL01 (PSI)."""
    streams = {sid: load_packet_stream(sid, raw_dir) for sid in SCENARIOS}
    reference = _features(streams["CAL01"])
    scenarios: dict[str, Any] = {}
    for sid, stream in streams.items():
        flags = summarize_flags(list(stream.thermal))
        weather_flags = Counter(f for p in stream.weather for f in p.flags)
        entry: dict[str, Any] = {
            "thermal_packets": len(stream.thermal),
            "weather_packets": len(stream.weather),
            "duplicates_removed": stream.duplicates_removed,
            "thermal_percent_converted": sum(p.raw_unit == "pct" for p in stream.thermal),
            "wind_kmh_converted": sum(p.raw_speed_unit == "km/h" for p in stream.weather),
            "thermal_flags": flags["flag_counts"],
            "thermal_flags_by_source": flags["by_source"],
            "weather_flags": dict(weather_flags),
            "usable_thermal_pct": round(
                100.0 * flags["valid_packets"] / max(len(stream.thermal), 1), 1
            ),
        }
        if sid != "CAL01":
            entry["drift_vs_cal01"] = compute_drift_report(reference, _features(stream))
        scenarios[sid] = entry
    return {
        "is_synthetic": False,
        "source": "organiser thermal_packets.csv and weather_packets.csv",
        "drift_reference": "CAL01",
        "scenarios": scenarios,
    }
