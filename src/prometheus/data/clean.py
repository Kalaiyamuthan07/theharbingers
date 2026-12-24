"""Ordered Prometheus data cleaning pipeline with full audit logging (`cleaning_log.json`).

Cleaning order (per `prometheus-data-pipeline` skill):
  1. Profile raw table
  2. Rename columns via schema mapping
  3. Parse timestamps & convert to UTC
  4. Convert units into canonical units
  5. Mark physically impossible values as NaN
  6. Impute missing values (time-based for weather, median by fuel class for fuel)
  7. Drop duplicate records (keep_latest)
  8. Write `cleaning_log.json`
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from prometheus.data.ingest import profile_dataframe
from prometheus.data.schema import (
    CANONICAL_UNITS,
    PHYSICAL_BOUNDS,
    ColumnMapping,
    convert_to_canonical,
    infer_schema_mapping,
)

WEATHER_COLS: frozenset[str] = frozenset(
    {"wind_speed", "wind_dir", "temperature", "humidity", "precipitation"}
)
FUEL_COLS: frozenset[str] = frozenset({"fuel_load", "veg_density", "fuel_moisture"})


@dataclass
class CleaningResult:
    """Output of `clean_dataframe`, keeping cleaned data + mapping + full audit log."""

    dataframe: pd.DataFrame
    mappings: list[ColumnMapping]
    log: dict[str, Any] = field(default_factory=dict)

    def save_log(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.log, indent=2), encoding="utf-8")
        return p


def clean_dataframe(
    raw_df: pd.DataFrame,
    mappings: list[ColumnMapping] | None = None,
    timezone: str = "UTC",
    duplicate_strategy: str = "keep_latest",
    low_confidence_threshold: float = 0.65,
    is_synthetic: bool = False,
) -> CleaningResult:
    """Run the ordered cleaning pipeline and record every action."""
    before_profile = profile_dataframe(raw_df)
    used_mappings = mappings or infer_schema_mapping(
        raw_df, low_confidence_threshold=low_confidence_threshold
    )

    actions: list[dict[str, Any]] = []
    df = raw_df.copy()

    # 1. Rename mapped columns (keep unmapped columns untouched with warning logged)
    rename_map: dict[str, str] = {}
    unit_map: dict[str, str] = {}
    low_conf_cols: list[str] = []
    for m in used_mappings:
        if m.canonical_name is None:
            actions.append(
                {"step": "schema_map", "column": m.raw_column, "action": "unmapped_kept"}
            )
            continue
        rename_map[m.raw_column] = m.canonical_name
        unit_map[m.canonical_name] = m.detected_unit
        if m.needs_confirmation:
            low_conf_cols.append(m.raw_column)
        actions.append(
            {
                "step": "schema_map",
                "from": m.raw_column,
                "to": m.canonical_name,
                "confidence": m.confidence,
                "detected_unit": m.detected_unit,
                "needs_confirmation": m.needs_confirmation,
            }
        )
    df = df.rename(columns=rename_map)

    # 2. Parse timestamps & normalize to UTC
    if "timestamp" in df.columns:
        raw_na_ts = int(df["timestamp"].isna().sum())
        parsed_ts = pd.to_datetime(df["timestamp"], errors="coerce", utc=True)
        if timezone != "UTC":
            parsed_ts = parsed_ts.dt.tz_convert(timezone)
        df["timestamp"] = parsed_ts
        coerced_ts = int(df["timestamp"].isna().sum()) - raw_na_ts
        actions.append(
            {
                "step": "parse_timestamps",
                "column": "timestamp",
                "timezone": timezone,
                "unparseable_coerced_to_nat": max(0, coerced_ts),
            }
        )

    # 3. Convert units to canonical units
    for col, from_unit in unit_map.items():
        if col in {"row", "col", "timestamp"} or col not in df.columns:
            continue
        canon_unit = CANONICAL_UNITS.get(col, from_unit)
        df[col] = convert_to_canonical(df[col], col, from_unit)
        if from_unit != canon_unit:
            actions.append(
                {
                    "step": "unit_convert",
                    "column": col,
                    "from_unit": from_unit,
                    "to_unit": canon_unit,
                    "rows_converted": int(df[col].notna().sum()),
                }
            )

    # 4. Mark physically impossible values as NaN (do not drop silently)
    outlier_counts: dict[str, int] = {}
    for col, (lo, hi) in PHYSICAL_BOUNDS.items():
        if col not in df.columns:
            continue
        num = pd.to_numeric(df[col], errors="coerce")
        bad = num.notna() & ((num < lo) | (num > hi))
        n_bad = int(bad.sum())
        if n_bad > 0:
            num = num.mask(bad, np.nan)
            outlier_counts[col] = n_bad
            actions.append(
                {
                    "step": "impossible_to_nan",
                    "column": col,
                    "bounds": [lo, hi],
                    "count": n_bad,
                }
            )
        df[col] = num

    # 5. Impute missing values
    # Sort by timestamp if present so time interpolation is meaningful
    if "timestamp" in df.columns:
        df = df.sort_values("timestamp", kind="stable")

    imputed_counts: dict[str, int] = {}
    for col in df.columns:
        if col in {"timestamp", "row", "col"} or not pd.api.types.is_numeric_dtype(df[col]):
            continue
        n_missing = int(df[col].isna().sum())
        if n_missing == 0:
            continue

        if col in WEATHER_COLS:
            # Time-based interpolation, then forward/backward fill, then median fallback
            df[col] = df[col].interpolate(method="linear", limit_direction="both").ffill().bfill()
            method = "time_interpolate_then_ffill"
        elif col in FUEL_COLS and "fuel_model" in df.columns:
            # Median by fuel class first, then global median
            grp_med = df.groupby("fuel_model")[col].transform("median")
            df[col] = df[col].fillna(grp_med)
            method = "median_by_fuel_class"
        else:
            method = "column_median"

        if df[col].isna().any():
            fallback = float(df[col].median()) if df[col].notna().any() else 0.0
            df[col] = df[col].fillna(fallback)

        imputed_counts[col] = n_missing
        actions.append(
            {
                "step": "impute",
                "column": col,
                "method": method,
                "missing_filled": n_missing,
            }
        )

    # 6. Drop duplicates (exact & same cell+timestamp)
    rows_before_dedup = len(df)
    subset_cols = [c for c in ("row", "col", "timestamp") if c in df.columns]
    keep = "last" if duplicate_strategy == "keep_latest" else "first"
    if subset_cols:
        df = df.drop_duplicates(subset=subset_cols, keep=keep)
    else:
        df = df.drop_duplicates(keep=keep)
    dups_removed = rows_before_dedup - len(df)
    if dups_removed > 0:
        actions.append(
            {
                "step": "drop_duplicates",
                "subset": subset_cols or "all_columns",
                "strategy": duplicate_strategy,
                "duplicates_removed": dups_removed,
            }
        )

    df["is_synthetic"] = bool(is_synthetic)
    df = df.reset_index(drop=True)
    after_profile = profile_dataframe(df)

    log = {
        "before": before_profile,
        "after": after_profile,
        "duplicates_removed": dups_removed,
        "outliers_flagged_and_nulled": outlier_counts,
        "imputed_counts": imputed_counts,
        "low_confidence_columns": low_conf_cols,
        "mappings": [m.to_dict() for m in used_mappings],
        "actions": actions,
    }
    return CleaningResult(dataframe=df, mappings=used_mappings, log=log)
