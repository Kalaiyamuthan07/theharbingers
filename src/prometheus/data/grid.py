"""Spatial resampling and alignment onto the fixed 64x64 / 100 m grid."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt, zoom

from prometheus.data.schema import CATEGORICAL_CHANNELS


def impute_raster_nearest(arr: np.ndarray, fallback: float = 0.0) -> tuple[np.ndarray, int]:
    """Fill NaN/Inf cells in a 2D raster via nearest-valid-cell imputation."""
    out = np.asarray(arr, dtype=np.float32).copy()
    bad = ~np.isfinite(out)
    n_bad = int(bad.sum())
    if n_bad == 0:
        return out, 0
    if n_bad == out.size:
        out.fill(fallback)
        return out, n_bad
    _, idx = distance_transform_edt(bad, return_distances=True, return_indices=True)
    out[bad] = out[tuple(i[bad] for i in idx)]
    return out, n_bad


def resample_raster(
    arr: np.ndarray,
    target_shape: tuple[int, int] = (64, 64),
    categorical: bool = False,
) -> np.ndarray:
    """Resample 2D array to target_shape (mean/bilinear continuous, nearest/mode categorical)."""
    data = np.asarray(arr, dtype=np.float32)
    if data.shape == target_shape:
        return data
    zh = target_shape[0] / float(data.shape[0])
    zw = target_shape[1] / float(data.shape[1])
    if categorical:
        # Mode via nearest-neighbour down/upsampling
        return zoom(data, (zh, zw), order=0).astype(np.float32)
    return zoom(data, (zh, zw), order=1).astype(np.float32)


def tabular_to_grid(
    df: pd.DataFrame,
    channels: list[str] | None = None,
    height: int = 64,
    width: int = 64,
) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    """Aggregate cleaned tabular (row, col, ...) records onto a (height, width) raster stack.

    Uses mean for continuous channels and mode for categorical channels.
    """
    if "row" not in df.columns or "col" not in df.columns:
        raise ValueError("Cleaned DataFrame must contain 'row' and 'col' columns to rasterise.")

    work = df.copy()
    work["row"] = np.clip(work["row"].round().astype(int), 0, height - 1)
    work["col"] = np.clip(work["col"].round().astype(int), 0, width - 1)

    target_cols = channels or [
        c for c in work.columns if c not in {"row", "col", "timestamp", "is_synthetic"}
    ]
    rasters: dict[str, np.ndarray] = {}
    imputed_counts: dict[str, int] = {}

    grouped = work.groupby(["row", "col"])
    for ch in target_cols:
        if ch not in work.columns:
            continue
        grid = np.full((height, width), np.nan, dtype=np.float32)
        if ch in CATEGORICAL_CHANNELS:
            agg = grouped[ch].agg(lambda s: s.mode().iloc[0] if not s.mode().empty else np.nan)
        else:
            agg = grouped[ch].mean()
        for (r, c), val in agg.items():
            grid[int(r), int(c)] = float(val) if pd.notna(val) else np.nan
        filled, n_bad = impute_raster_nearest(grid, fallback=0.0)
        rasters[ch] = filled
        imputed_counts[ch] = n_bad

    return rasters, imputed_counts
