"""Shared Blackout service: one forecast path for the CLI, the API and the dispatch planner."""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import Any

from prometheus.blackout.estimator import estimate_wind, run_ensemble_estimator
from prometheus.blackout.forecast import ForecastOutput, generate_forecast
from prometheus.blackout.local_filter import run_local_filter
from prometheus.blackout.packets import (
    DEFAULT_RAW_DIR,
    PacketStream,
    ThermalPacket,
    cell_id_to_rc,
    load_calibration_truth,
    load_packet_stream,
    load_scenarios,
    load_terrain,
    visible_packets,
)
from prometheus.blackout.reliability import (
    SourceStats,
    default_equal_reliability,
    fit_source_reliability,
)
from prometheus.blackout.sensors import SensorModel, fit_sensor_model
from prometheus.simulation.engine import FireSim, load_sim_config

DEFAULT_CONFIG = Path("configs/cal01_fit.yaml")
FIT_CUTOFFS = (18, 30, 42)
FIELD_SOURCE = "FIELD"
# A3: equal source trust. A4: learned source trust. A5: A4 plus localised member weights.
# A6: local particle filter with full reading densities and live source fault correction.
VARIANTS = ("A3", "A4", "A5", "A6")
DEFAULT_VARIANT = "A6"
_ESTIMATOR_KEYS = ("recovery", "temper", "neg_weight", "local_radius", "local_window")
_THERMAL_FOR_STATE = {"burning": 0.95, "unburned": 0.02, "burned": 0.02, "suppressed": 0.02}


@dataclass(frozen=True)
class FieldReport:
    """Operator-confirmed ground observation, treated as one more (trusted) sensor packet."""

    cell_id: str
    state: str
    event_step: int
    confidence: float = 0.8


@dataclass(frozen=True)
class ScenarioWind:
    """Wind estimated only from scenario packets that had arrived by the checkpoint."""

    wind_speed_mps: float
    wind_from_deg: float
    n_packets: int


@lru_cache(maxsize=8)
def _stream(scenario_id: str, raw_dir: Path) -> PacketStream:
    return load_packet_stream(scenario_id, raw_dir)


@lru_cache(maxsize=2)
def _terrain(raw_dir: Path) -> dict[str, Any]:
    return load_terrain(raw_dir)


def estimator_options(cfg: dict[str, Any], variant: str = DEFAULT_VARIANT) -> dict[str, Any]:
    """Filter settings from the config; localised weights are active only for variant A5."""
    est = cfg.get("estimator", {})
    if variant == "A6":
        return dict(cfg["local_filter"])
    opts = {k: est[k] for k in _ESTIMATOR_KEYS if k in est}
    opts["local_temper"] = float(est.get("local_temper", 0.6)) if variant == "A5" else 0.0
    return opts


@lru_cache(maxsize=8)
def sensor_model(
    raw_dir: Path = DEFAULT_RAW_DIR, cutoffs: tuple[int, ...] = FIT_CUTOFFS
) -> SensorModel:
    truth = load_calibration_truth(raw_dir, "CAL01")
    return fit_sensor_model(_stream("CAL01", raw_dir), truth, cutoffs)


@lru_cache(maxsize=16)
def source_reliability(
    variant: str = DEFAULT_VARIANT,
    raw_dir: Path = DEFAULT_RAW_DIR,
    cutoffs: tuple[int, ...] = FIT_CUTOFFS,
) -> dict[str, SourceStats]:
    if variant == "A3":
        return default_equal_reliability()
    truth = load_calibration_truth(raw_dir, "CAL01")
    return fit_source_reliability(_stream("CAL01", raw_dir), truth, fit_cutoffs=cutoffs)


def scenario_wind(
    scenario_id: str, checkpoint: int, raw_dir: Path = DEFAULT_RAW_DIR
) -> ScenarioWind | None:
    """Current scenario wind, or ``None`` when no valid wind packet has arrived yet."""
    _, weather = visible_packets(_stream(scenario_id, Path(raw_dir)), checkpoint)
    valid = [p for p in weather if p.has_valid_wind and p.event_step <= checkpoint]
    if not valid:
        return None
    speed, direction = estimate_wind(valid, checkpoint, 0.0, 0.0)
    return ScenarioWind(round(speed, 3), round(direction, 2), len(valid))


def _with_reports(stream: PacketStream, reports: Iterable[FieldReport]) -> PacketStream:
    extra = []
    for i, rep in enumerate(reports):
        row, col = cell_id_to_rc(rep.cell_id)
        extra.append(
            ThermalPacket(
                packet_id=f"{FIELD_SOURCE}-{i:04d}",
                scenario_id=stream.scenario_id,
                source_id=FIELD_SOURCE,
                cell_id=rep.cell_id,
                row=row,
                col=col,
                event_step=rep.event_step,
                available_step=rep.event_step,
                thermal_value=_THERMAL_FOR_STATE[rep.state],
                quality_hint=rep.confidence,
                raw_unit="fraction",
                flags=(),
            )
        )
    return replace(stream, thermal=stream.thermal + tuple(extra)) if extra else stream


@lru_cache(maxsize=32)
def compute_forecast(
    scenario_id: str,
    checkpoint: int,
    *,
    raw_dir: Path = DEFAULT_RAW_DIR,
    config_path: Path = DEFAULT_CONFIG,
    n_members: int | None = None,
    seed: int = 42,
    variant: str = DEFAULT_VARIANT,
    reports: tuple[FieldReport, ...] = (),
) -> ForecastOutput:
    """Replay visible packets to ``checkpoint`` and forecast +30 / +60 minutes."""
    if variant not in VARIANTS:
        raise ValueError(f"Unknown variant '{variant}'. Expected one of: {', '.join(VARIANTS)}.")
    cfg = load_sim_config(config_path)
    est_cfg = cfg.get("estimator", {})
    catalog = load_scenarios(raw_dir).set_index("scenario_id")
    if scenario_id not in catalog.index:
        raise ValueError(f"Scenario '{scenario_id}' not found in scenario_catalog.csv.")

    # On the labelled scenario never use truth from after the checkpoint being shown.
    cutoffs = FIT_CUTOFFS
    if scenario_id == "CAL01":
        cutoffs = tuple(c for c in FIT_CUTOFFS if c <= checkpoint) or FIT_CUTOFFS[:1]
    rel = dict(source_reliability(variant, raw_dir, cutoffs))
    field = est_cfg.get("field_report", {})
    rel[FIELD_SOURCE] = SourceStats(
        FIELD_SOURCE,
        false_alarm_rate=float(field.get("false_alarm_rate", 0.05)),
        miss_rate=float(field.get("miss_rate", 0.05)),
        n_obs=len(reports),
        flagged_count=0,
    )
    sim = FireSim(cfg, device="cpu")
    if variant == "A6":
        field_stats = rel[FIELD_SOURCE]
        est = run_local_filter(
            sim=sim,
            stream=_with_reports(_stream(scenario_id, raw_dir), reports),
            terrain=_terrain(raw_dir),
            checkpoint=checkpoint,
            sensor_model=sensor_model(raw_dir, cutoffs),
            ignition_cell=str(catalog.loc[scenario_id, "initial_ignition_cell"]),
            n_members=int(n_members or est_cfg.get("n_members", 256)),
            seed=seed,
            trusted={FIELD_SOURCE: (field_stats.false_alarm_rate, field_stats.miss_rate)},
            **estimator_options(cfg, variant),
        )
        return generate_forecast(sim, est, seed=seed + 1000)
    est = run_ensemble_estimator(
        sim=sim,
        stream=_with_reports(_stream(scenario_id, raw_dir), reports),
        terrain=_terrain(raw_dir),
        checkpoint=checkpoint,
        ignition_cell=str(catalog.loc[scenario_id, "initial_ignition_cell"]),
        n_members=int(n_members or est_cfg.get("n_members", 128)),
        source_stats=rel,
        seed=seed,
        variant=variant,
        **estimator_options(cfg, variant),
    )
    return generate_forecast(sim, est, seed=seed + 1000)


def load_confirmed_reports(
    log_path: Path, scenario_id: str, checkpoint: int
) -> tuple[FieldReport, ...]:
    """Confirmed reports for this scenario that were observed by ``checkpoint``."""
    if not log_path.exists():
        return ()
    out = []
    for line in log_path.read_text(encoding="utf-8").splitlines():
        try:
            entry = json.loads(line) if line.strip() else {}
            cell_id_to_rc(str(entry.get("cell_id", "")))
        except ValueError:
            continue  # a damaged entry must never stop the forecast
        step = entry.get("event_step")
        if (
            entry.get("scenario_id") != scenario_id
            or not entry.get("operator_confirmed")
            or entry.get("state") not in _THERMAL_FOR_STATE
            or step is None
            or int(step) > checkpoint
        ):
            continue
        conf = entry.get("confidence")
        out.append(
            FieldReport(
                cell_id=str(entry["cell_id"]),
                state=str(entry["state"]),
                event_step=int(step),
                confidence=0.8 if conf is None else float(conf),
            )
        )
    return tuple(out)
