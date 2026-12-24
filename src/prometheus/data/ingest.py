"""Multi-format data ingestion and profiling for Prometheus (offline-first).

Supports CSV, TSV, JSON, NPY, NPZ out of the box, plus XLSX, GeoTIFF, and
NetCDF when the optional dependencies (`openpyxl`, `rasterio`, `netCDF4`) are
installed. Never modifies files in `data/raw/`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def profile_dataframe(df: pd.DataFrame) -> dict[str, Any]:
    """Return column dtypes, value ranges, missing %, and duplicate count."""
    missing_pct: dict[str, float] = {}
    ranges: dict[str, dict[str, float | None]] = {}
    for col in df.columns:
        ser = df[col]
        missing_pct[str(col)] = round(float(ser.isna().mean() * 100.0), 2)
        num = pd.to_numeric(ser, errors="coerce")
        if num.notna().any():
            ranges[str(col)] = {
                "min": float(num.min()),
                "max": float(num.max()),
                "mean": float(num.mean()),
            }
        else:
            ranges[str(col)] = {"min": None, "max": None, "mean": None}

    return {
        "rows": int(len(df)),
        "cols": int(len(df.columns)),
        "columns": [str(c) for c in df.columns],
        "dtypes": {str(c): str(dt) for c, dt in df.dtypes.items()},
        "missing_pct": missing_pct,
        "ranges": ranges,
        "duplicate_rows": int(df.duplicated().sum()),
    }


def read_tabular(path: str | Path) -> pd.DataFrame:
    """Read CSV, TSV, JSON, or XLSX into a pandas DataFrame."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Input file not found: {p}")

    ext = p.suffix.lower()
    if ext == ".csv":
        return pd.read_csv(p)
    if ext == ".tsv":
        return pd.read_csv(p, sep="\t")
    if ext == ".json":
        raw = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(raw, list):
            return pd.DataFrame(raw)
        if isinstance(raw, dict):
            return pd.DataFrame(raw)
        raise ValueError(f"Unsupported JSON structure in {p}")
    if ext in {".xlsx", ".xls"}:
        try:
            return pd.read_excel(p)
        except ImportError as exc:
            raise ImportError(
                "Reading Excel files requires optional dependency 'openpyxl'."
            ) from exc
    raise ValueError(f"Unsupported tabular format: {ext}")


def read_raster(path: str | Path) -> dict[str, np.ndarray]:
    """Read NPY, NPZ, GeoTIFF, or NetCDF into a dict of named numpy arrays."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Raster file not found: {p}")

    ext = p.suffix.lower()
    if ext == ".npy":
        return {p.stem: np.asarray(np.load(p))}
    if ext == ".npz":
        data = np.load(p)
        return {k: np.asarray(data[k]) for k in data.files}
    if ext in {".tif", ".tiff"}:
        try:
            import rasterio  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "Reading GeoTIFF files requires optional extra 'geo' (rasterio)."
            ) from exc
        with rasterio.open(p) as src:
            return {f"band_{i + 1}": src.read(i + 1) for i in range(src.count)}
    if ext in {".nc", ".nc4"}:
        try:
            import netCDF4  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "Reading NetCDF files requires optional extra 'geo' (netCDF4)."
            ) from exc
        with netCDF4.Dataset(p, "r") as ds:
            return {k: np.asarray(v[:]) for k, v in ds.variables.items()}
    raise ValueError(f"Unsupported raster format: {ext}")


def load_source(path: str | Path) -> tuple[str, pd.DataFrame | dict[str, np.ndarray]]:
    """Auto-dispatch reader based on file extension."""
    ext = Path(path).suffix.lower()
    if ext in {".csv", ".tsv", ".json", ".xlsx", ".xls"}:
        return "tabular", read_tabular(path)
    if ext in {".npy", ".npz", ".tif", ".tiff", ".nc", ".nc4"}:
        return "raster", read_raster(path)
    raise ValueError(f"Unsupported file extension: {ext}")
