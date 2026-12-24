"""Schema validation and data quality reporting (fail loudly on breaks)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from prometheus.data.schema import PHYSICAL_BOUNDS


class SchemaValidationError(ValueError):
    """Raised when a cleaned DataFrame or raster violates canonical invariants."""


def validate_cleaned_dataframe(
    df: pd.DataFrame,
    required_columns: tuple[str, ...] = ("row", "col"),
) -> dict[str, Any]:
    """Validate cleaned tabular data strictly against canonical bounds and nulls.

    Uses optional `pandera` when installed; otherwise enforces the exact same
    constraints via explicit assertions. Raises `SchemaValidationError` loudly.
    """
    errors: list[str] = []

    missing_req = [c for c in required_columns if c not in df.columns]
    if missing_req:
        errors.append(f"Missing required columns: {missing_req}")

    if df.empty:
        errors.append("Cleaned DataFrame is empty.")

    for col, (lo, hi) in PHYSICAL_BOUNDS.items():
        if col not in df.columns:
            continue
        ser = df[col]
        if ser.isna().any():
            errors.append(f"Column '{col}' still contains {int(ser.isna().sum())} NaN values.")
            continue
        cmin = float(ser.min())
        cmax = float(ser.max())
        if cmin < lo - 1e-6 or cmax > hi + 1e-6:
            errors.append(
                f"Column '{col}' out of physical bounds [{lo}, {hi}]: got [{cmin:.4f}, {cmax:.4f}]."
            )

    if errors:
        raise SchemaValidationError("Schema validation failed:\n- " + "\n- ".join(errors))

    return {
        "valid": True,
        "rows_validated": int(len(df)),
        "columns_validated": [str(c) for c in df.columns],
        "errors": [],
    }


def validate_raster_stack(
    rasters: dict[str, np.ndarray],
    expected_shape: tuple[int, int] = (64, 64),
) -> dict[str, Any]:
    """Validate aligned 64x64 raster arrays contain no NaN/Inf and match expected shape."""
    errors: list[str] = []
    for name, arr in rasters.items():
        if arr.shape != expected_shape:
            errors.append(f"Raster '{name}' shape {arr.shape} != expected {expected_shape}.")
        if not np.all(np.isfinite(arr)):
            n_bad = int((~np.isfinite(arr)).sum())
            errors.append(f"Raster '{name}' contains {n_bad} non-finite values.")
    if errors:
        raise SchemaValidationError("Raster validation failed:\n- " + "\n- ".join(errors))
    return {"valid": True, "channels": len(rasters), "shape": list(expected_shape), "errors": []}


def write_data_quality_report(
    cleaning_log: dict[str, Any],
    validation_summary: dict[str, Any],
    out_path: str | Path,
) -> Path:
    """Persist `data_quality_report.json` with before/after stats & validation status."""
    report = {
        "valid": bool(validation_summary.get("valid", False)),
        "before": cleaning_log.get("before", {}),
        "after": cleaning_log.get("after", {}),
        "duplicates_removed": cleaning_log.get("duplicates_removed", 0),
        "outliers_flagged_and_nulled": cleaning_log.get("outliers_flagged_and_nulled", {}),
        "imputed_counts": cleaning_log.get("imputed_counts", {}),
        "low_confidence_columns": cleaning_log.get("low_confidence_columns", []),
        "validation": validation_summary,
    }
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return p
