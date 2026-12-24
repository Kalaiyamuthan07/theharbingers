"""Prometheus Blackout estimation, reliability, forecasting, and evaluation package.

Note: ``evaluate`` (which requires ``scikit-learn``) is intentionally NOT eagerly
imported here so core packet/estimator/forecast paths stay fast and minimal.
"""

from prometheus.blackout.estimator import EnsembleEstimate, run_ensemble_estimator
from prometheus.blackout.forecast import ForecastOutput, generate_forecast
from prometheus.blackout.packets import (
    PacketStream,
    ThermalPacket,
    WeatherPacket,
    cell_id_to_rc,
    load_calibration_truth,
    load_checkpoints,
    load_packet_stream,
    load_resources,
    load_scenarios,
    load_sensor_sources,
    load_terrain,
    load_thermal_packets,
    load_weather_packets,
    rc_to_cell_id,
    visible_packets,
)
from prometheus.blackout.reliability import (
    SourceStats,
    default_equal_reliability,
    fit_source_reliability,
    summarize_flags,
)

__all__ = [
    "EnsembleEstimate",
    "ForecastOutput",
    "PacketStream",
    "SourceStats",
    "ThermalPacket",
    "WeatherPacket",
    "cell_id_to_rc",
    "default_equal_reliability",
    "fit_source_reliability",
    "generate_forecast",
    "load_calibration_truth",
    "load_checkpoints",
    "load_packet_stream",
    "load_resources",
    "load_scenarios",
    "load_sensor_sources",
    "load_terrain",
    "load_thermal_packets",
    "load_weather_packets",
    "rc_to_cell_id",
    "run_ensemble_estimator",
    "summarize_flags",
    "visible_packets",
]
