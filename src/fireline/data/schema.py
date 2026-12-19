"""Canonical schema, fuzzy column mapper, unit detector, and wind convention utils."""

from __future__ import annotations

import difflib
import re
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd

# Canonical schema from project.md section 6.1
CANONICAL_UNITS: dict[str, str] = {
    "elevation": "m",
    "slope": "deg",
    "aspect": "deg",
    "fuel_model": "int",
    "fuel_load": "kg/m2",
    "veg_density": "fraction",
    "fuel_moisture": "fraction",
    "wind_speed": "m/s",
    "wind_dir": "deg_from",
    "temperature": "C",
    "humidity": "fraction",
    "precipitation": "mm",
    "asset_value": "fraction",
    "road_mask": "binary",
    "water_source": "binary",
    "row": "index",
    "col": "index",
    "timestamp": "datetime",
}

CATEGORICAL_CHANNELS: frozenset[str] = frozenset({"fuel_model", "road_mask", "water_source"})

# Physically plausible bounds (outside -> marked NaN then imputed)
PHYSICAL_BOUNDS: dict[str, tuple[float, float]] = {
    "elevation": (-500.0, 9000.0),
    "slope": (0.0, 90.0),
    "aspect": (0.0, 360.0),
    "fuel_model": (0.0, 250.0),
    "fuel_load": (0.0, 50.0),
    "veg_density": (0.0, 1.0),
    "fuel_moisture": (0.0, 1.0),
    "wind_speed": (0.0, 120.0),
    "wind_dir": (0.0, 360.0),
    "temperature": (-60.0, 65.0),
    "humidity": (0.0, 1.0),
    "precipitation": (0.0, 500.0),
    "asset_value": (0.0, 1.0),
    "road_mask": (0.0, 1.0),
    "water_source": (0.0, 1.0),
}

ALIASES: dict[str, tuple[str, ...]] = {
    "elevation": (
        "elevation",
        "elev",
        "dem",
        "alt",
        "altitude",
        "height",
        "elevation_m",
        "elev_ft",
    ),
    "slope": ("slope", "slope_deg", "slope_rad", "terrain_slope"),
    "aspect": ("aspect", "aspect_deg", "slope_aspect"),
    "fuel_model": ("fuel_model", "fuel_class", "fbfm", "fuel_type", "fuel_id"),
    "fuel_load": ("fuel_load", "fuel_kg_m2", "biomass", "fuel"),
    "veg_density": ("veg_density", "ndvi", "vegetation", "veg", "canopy_cover"),
    "fuel_moisture": ("fuel_moisture", "moisture", "fmc", "dead_fuel_moisture", "fuel_moist"),
    "wind_speed": (
        "wind_speed",
        "wspd",
        "wind_spd",
        "windspeed",
        "ws",
        "wind_mps",
        "wind_kmh",
        "wind_kph",
        "wind_kt",
        "wind_knots",
        "wind_mph",
    ),
    "wind_dir": (
        "wind_dir",
        "wdir",
        "wind_direction",
        "wd",
        "wind_deg",
        "wind_rad",
        "wind_from",
        "wind_towards",
    ),
    "temperature": ("temperature", "temp", "temp_c", "temp_f", "temp_k", "air_temp", "t2m"),
    "humidity": ("humidity", "rh", "rel_humidity", "relative_humidity", "rh_pct", "hum"),
    "precipitation": ("precipitation", "precip", "rain", "rainfall", "prcp", "rain_mm"),
    "asset_value": ("asset_value", "assets", "population", "pop_density", "exposure"),
    "road_mask": ("road_mask", "road", "roads", "is_road"),
    "water_source": ("water_source", "water", "is_water", "lake", "pond"),
    "row": ("row", "grid_row", "y", "iy", "cell_y"),
    "col": ("col", "grid_col", "x", "ix", "cell_x"),
    "timestamp": ("timestamp", "time", "datetime", "date", "ts", "obs_time"),
}


@dataclass(frozen=True)
class ColumnMapping:
    """Mapping decision for a single raw input column."""

    raw_column: str
    canonical_name: str | None
    confidence: float
    detected_unit: str
    unit_confidence: float
    needs_confirmation: bool
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")


def _extract_hint_tokens(raw_name: str) -> set[str]:
    return set(_norm(raw_name).split("_"))


def detect_unit(
    canonical: str,
    raw_name: str,
    values: pd.Series | np.ndarray,
) -> tuple[str, float, str]:
    """Detect input unit from header hints and numeric value ranges.

    Returns (unit_label, confidence, reason).
    """
    tokens = _extract_hint_tokens(raw_name)
    num = pd.to_numeric(pd.Series(values), errors="coerce").dropna()
    target_unit = CANONICAL_UNITS.get(canonical, "unknown")

    if canonical == "wind_speed":
        if tokens & {"kmh", "kph", "kmhr"}:
            return "km/h", 0.96, "header hint"
        if tokens & {"kt", "kts", "knot", "knots"}:
            return "knots", 0.96, "header hint"
        if tokens & {"mph"}:
            return "mph", 0.96, "header hint"
        if tokens & {"mps", "ms"}:
            return "m/s", 0.96, "header hint"
        if not num.empty and float(num.max()) > 35.0:
            return "km/h", 0.60, "range heuristic (>35 suggests km/h)"
        return "m/s", 0.72, "default m/s"

    if canonical == "temperature":
        if tokens & {"f", "degf", "fahrenheit"}:
            return "F", 0.97, "header hint"
        if tokens & {"k", "kelvin"}:
            return "K", 0.97, "header hint"
        if tokens & {"c", "degc", "celsius"}:
            return "C", 0.97, "header hint"
        if not num.empty:
            vmax, vmed = float(num.max()), float(num.median())
            if vmed > 200.0:
                return "K", 0.90, "range heuristic (median > 200 -> Kelvin)"
            if vmax > 55.0 or vmed > 45.0:
                return "F", 0.78, "range heuristic (>55 -> Fahrenheit)"
        return "C", 0.75, "default Celsius"

    if canonical in {"humidity", "fuel_moisture", "veg_density"}:
        if tokens & {"pct", "percent"}:
            return "percent", 0.97, "header hint"
        if not num.empty and float(num.max()) > 1.05:
            return "percent", 0.88, "range heuristic (max > 1 -> percent)"
        return "fraction", 0.80, "fraction [0, 1]"

    if canonical == "elevation":
        if tokens & {"ft", "feet", "foot"}:
            return "ft", 0.97, "header hint"
        if tokens & {"m", "meter", "meters", "metre"}:
            return "m", 0.97, "header hint"
        return "m", 0.72, "default metres"

    if canonical in {"slope", "aspect", "wind_dir"}:
        if tokens & {"rad", "radian", "radians"}:
            return "rad", 0.97, "header hint"
        if canonical == "wind_dir" and (tokens & {"towards", "toward", "math"}):
            return "deg_towards", 0.95, "header hint (mathematical towards)"
        if not num.empty and 0.0 < float(num.max()) <= 6.30 and float(num.std()) > 0.2:
            return "rad", 0.58, "range heuristic (<= 2*pi suggests radians)"
        return target_unit, 0.78, f"default {target_unit}"

    return target_unit, 0.85, "canonical default"


def convert_to_canonical(
    values: pd.Series | np.ndarray,
    canonical: str,
    from_unit: str,
) -> pd.Series:
    """Convert numeric Series into the canonical unit defined in CANONICAL_UNITS."""
    s = pd.to_numeric(pd.Series(values), errors="coerce").astype("float64")
    if canonical == "wind_speed":
        if from_unit == "km/h":
            return s / 3.6
        if from_unit == "knots":
            return s * 0.514444
        if from_unit == "mph":
            return s * 0.44704
        return s
    if canonical == "temperature":
        if from_unit == "F":
            return (s - 32.0) * (5.0 / 9.0)
        if from_unit == "K":
            return s - 273.15
        return s
    if canonical in {"humidity", "fuel_moisture", "veg_density"}:
        if from_unit == "percent":
            return s / 100.0
        return s
    if canonical == "elevation":
        if from_unit == "ft":
            return s * 0.3048
        return s
    if canonical in {"slope", "aspect"}:
        if from_unit == "rad":
            return np.degrees(s)
        return s
    if canonical == "wind_dir":
        if from_unit == "rad":
            return np.degrees(s) % 360.0
        if from_unit == "deg_towards":
            return wind_towards_to_from(s)
        return s % 360.0
    return s


def wind_towards_to_from(deg_towards: float | pd.Series | np.ndarray) -> Any:
    """Convert mathematical wind direction (TOWARDS) to meteorological (FROM)."""
    return (deg_towards + 180.0) % 360.0


def wind_from_to_uv(
    speed_mps: float | np.ndarray,
    dir_from_deg: float | np.ndarray,
) -> tuple[Any, Any]:
    """Convert meteorological wind (FROM deg CW from N) to (u east, v north) m/s."""
    to_rad = np.radians((dir_from_deg + 180.0) % 360.0)
    return speed_mps * np.sin(to_rad), speed_mps * np.cos(to_rad)


def _match_column_name(raw_name: str) -> tuple[str | None, float, str]:
    norm_raw = _norm(raw_name)
    # Exact alias match
    for canon, aliases in ALIASES.items():
        if norm_raw in aliases:
            return canon, 1.0, f"exact alias '{norm_raw}'"

    # Strip trailing unit suffixes and re-check exact alias
    stripped = re.sub(
        r"_(m|ft|c|f|k|pct|percent|deg|rad|mps|ms|kmh|kph|kt|kts|knots|mph|mm)$",
        "",
        norm_raw,
    )
    for canon, aliases in ALIASES.items():
        if stripped in aliases:
            return canon, 0.94, f"alias match after stripping unit ('{stripped}')"

    # Fuzzy match against all aliases
    best_canon: str | None = None
    best_score = 0.0
    best_alias = ""
    for canon, aliases in ALIASES.items():
        for alias in aliases:
            score = difflib.SequenceMatcher(None, stripped, alias).ratio()
            if score > best_score:
                best_score = score
                best_canon = canon
                best_alias = alias

    if best_score >= 0.68:
        return best_canon, round(best_score, 3), f"fuzzy match '{best_alias}'"
    return None, round(best_score, 3), "unmatched"


def infer_schema_mapping(
    df: pd.DataFrame,
    low_confidence_threshold: float = 0.65,
) -> list[ColumnMapping]:
    """Map every column of an unknown DataFrame onto the canonical schema."""
    mappings: list[ColumnMapping] = []
    for col in df.columns:
        raw_col = str(col)
        canon, name_conf, reason = _match_column_name(raw_col)
        if canon is None:
            mappings.append(
                ColumnMapping(
                    raw_column=raw_col,
                    canonical_name=None,
                    confidence=name_conf,
                    detected_unit="unknown",
                    unit_confidence=0.0,
                    needs_confirmation=True,
                    reason=reason,
                )
            )
            continue

        unit, unit_conf, unit_reason = detect_unit(canon, raw_col, df[col])
        needs_confirm = (name_conf < low_confidence_threshold) or (
            unit_conf < low_confidence_threshold
        )
        mappings.append(
            ColumnMapping(
                raw_column=raw_col,
                canonical_name=canon,
                confidence=name_conf,
                detected_unit=unit,
                unit_confidence=unit_conf,
                needs_confirmation=needs_confirm,
                reason=f"{reason}; unit: {unit_reason}",
            )
        )
    return mappings
