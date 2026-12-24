"""Data cleaning, resampling, NaN/duplicate handling, and schema alignment."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt, zoom

from fireline.config import CHANNELS, GridContract


def compute_slope_deg(elevation_m: np.ndarray, cell_size_m: float = 100.0) -> np.ndarray:
    """Compute terrain slope in degrees from a 2D elevation raster."""
    elev = np.asarray(elevation_m, dtype=np.float32)
    grad_r, grad_c = np.gradient(elev, cell_size_m)
    mag = np.sqrt(grad_r**2 + grad_c**2)
    return np.degrees(np.arctan(mag)).astype(np.float32)


def fill_missing_2d(arr: np.ndarray, fallback: float = 0.0) -> tuple[np.ndarray, int]:
    """Fill NaN/Inf values in a 2D array via nearest-valid-cell imputation."""
    data = np.asarray(arr, dtype=np.float32).copy()
    bad_mask = ~np.isfinite(data)
    n_bad = int(bad_mask.sum())
    if n_bad == 0:
        return data, 0
    if n_bad == data.size:
        data.fill(fallback)
        return data, n_bad
    _, indices = distance_transform_edt(bad_mask, return_distances=True, return_indices=True)
    data[bad_mask] = data[tuple(idx[bad_mask] for idx in indices)]
    return data, n_bad


def resample_2d(arr: np.ndarray, target_shape: tuple[int, int], order: int = 1) -> np.ndarray:
    """Resample a 2D array onto target_shape using scipy.ndimage.zoom."""
    if arr.shape == target_shape:
        return arr.astype(np.float32, copy=False)
    zr = target_shape[0] / float(arr.shape[0])
    zc = target_shape[1] / float(arr.shape[1])
    return zoom(arr.astype(np.float32), (zr, zc), order=order).astype(np.float32)


def clean_tabular_records(
    df: pd.DataFrame, key_cols: list[str] | None = None
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Standardize column names, drop duplicate records, and report missing values."""
    cleaned = df.copy()
    cleaned.columns = [str(c).strip().lower().replace(" ", "_") for c in cleaned.columns]
    raw_rows = len(cleaned)
    raw_missing = int(cleaned.isna().sum().sum())

    if key_cols:
        valid_keys = [k for k in key_cols if k in cleaned.columns]
        if valid_keys:
            cleaned = cleaned.drop_duplicates(subset=valid_keys, keep="last")
    else:
        cleaned = cleaned.drop_duplicates()

    # Coerce numeric columns cleanly and fill numeric NaNs with median
    for col in cleaned.columns:
        if cleaned[col].dtype == object:
            converted = pd.to_numeric(cleaned[col], errors="coerce")
            if converted.notna().mean() > 0.7:
                cleaned[col] = converted
        if pd.api.types.is_numeric_dtype(cleaned[col]):
            median_val = float(cleaned[col].median()) if cleaned[col].notna().any() else 0.0
            cleaned[col] = cleaned[col].fillna(median_val)

    stats = {
        "rows_in": raw_rows,
        "rows_out": len(cleaned),
        "duplicates_removed": raw_rows - len(cleaned),
        "missing_cells_before": raw_missing,
        "missing_cells_after": int(cleaned.isna().sum().sum()),
    }
    return cleaned, stats


def align_to_schema(
    raw_arrays: dict[str, np.ndarray],
    contract: GridContract | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Resample, impute, clip, and derive missing channels to match the internal schema."""
    contract = contract or GridContract()
    target = contract.shape
    out: dict[str, np.ndarray] = {}
    imputed_counts: dict[str, int] = {}
    resampled_flags: dict[str, bool] = {}

    defaults: dict[str, float] = {
        "elevation_m": 1200.0,
        "slope_deg": 0.0,
        "fuel_density": 0.5,
        "fuel_moisture": 0.16,
        "wind_u_mps": 0.0,
        "wind_v_mps": 0.0,
        "prior_fire_mask": 0.0,
        "ignition_risk": 0.25,
    }

    for ch in CHANNELS:
        if ch in raw_arrays and raw_arrays[ch] is not None:
            arr = np.asarray(raw_arrays[ch], dtype=np.float32)
            if arr.ndim != 2:
                raise ValueError(f"Channel '{ch}' expected 2D array, got shape {arr.shape}")
            filled, n_bad = fill_missing_2d(arr, fallback=defaults[ch])
            imputed_counts[ch] = n_bad
            order = 0 if ch == "prior_fire_mask" else 1
            resampled_flags[ch] = filled.shape != target
            out[ch] = resample_2d(filled, target, order=order)
        else:
            imputed_counts[ch] = int(target[0] * target[1])
            resampled_flags[ch] = False
            out[ch] = np.full(target, defaults[ch], dtype=np.float32)

    # Derive slope from elevation if slope was absent
    if "slope_deg" not in raw_arrays or raw_arrays["slope_deg"] is None:
        out["slope_deg"] = compute_slope_deg(out["elevation_m"], contract.cell_size_m)
        imputed_counts["slope_deg"] = 0

    # Enforce physical value bounds
    out["slope_deg"] = np.clip(out["slope_deg"], 0.0, 89.0)
    out["fuel_density"] = np.clip(out["fuel_density"], 0.0, 1.0)
    out["fuel_moisture"] = np.clip(out["fuel_moisture"], 0.01, 1.0)
    out["prior_fire_mask"] = (out["prior_fire_mask"] > 0.5).astype(np.float32)
    out["ignition_risk"] = np.clip(out["ignition_risk"], 0.0, 1.0)

    report = data_quality_report(
        out, imputed_counts=imputed_counts, resampled_flags=resampled_flags
    )
    return out, report


def stack_channels(
    arrays: dict[str, np.ndarray], channels: tuple[str, ...] = CHANNELS
) -> np.ndarray:
    """Stack schema dict into float32 tensor of shape (C, H, W)."""
    return np.stack([np.asarray(arrays[ch], dtype=np.float32) for ch in channels], axis=0)


def data_quality_report(
    arrays: dict[str, np.ndarray],
    imputed_counts: dict[str, int] | None = None,
    resampled_flags: dict[str, bool] | None = None,
) -> dict[str, Any]:
    """Summarize data completeness and summary statistics for the scorecard."""
    imputed_counts = imputed_counts or {}
    resampled_flags = resampled_flags or {}
    total_cells = 0
    total_imputed = 0
    channel_stats: dict[str, dict[str, float]] = {}

    for ch, arr in arrays.items():
        if arr.ndim != 2:
            continue
        total_cells += int(arr.size)
        total_imputed += int(imputed_counts.get(ch, 0))
        channel_stats[ch] = {
            "min": float(np.min(arr)),
            "max": float(np.max(arr)),
            "mean": float(np.mean(arr)),
            "std": float(np.std(arr)),
            "imputed": int(imputed_counts.get(ch, 0)),
            "resampled": bool(resampled_flags.get(ch, False)),
        }

    completeness = 1.0 - (total_imputed / max(total_cells, 1))
    return {
        "channels_present": len(channel_stats),
        "total_cells_checked": total_cells,
        "total_imputed_cells": total_imputed,
        "completeness_ratio": round(float(np.clip(completeness, 0.0, 1.0)), 4),
        "channel_stats": channel_stats,
    }
