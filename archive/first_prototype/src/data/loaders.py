"""Dataset-agnostic adapter interface for core, supplementary, and hour-12 data."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from fireline.config import GridContract, load_scenario
from fireline.data.preprocess import align_to_schema, clean_tabular_records
from fireline.data.synthetic import generate_scenario


class DatasetAdapter(ABC):
    """All external/organiser datasets map to the internal 8-channel 64x64 schema."""

    name: str = "base"

    @abstractmethod
    def load(
        self, source: str | Path | None = None, contract: GridContract | None = None
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        """Return (schema_dict, quality_report)."""


class SyntheticScenarioAdapter(DatasetAdapter):
    """Adapter backed by the offline procedural generator."""

    name = "synthetic"

    def load(
        self, source: str | Path | None = None, contract: GridContract | None = None
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        cfg = load_scenario(source) if source else None
        landscape = generate_scenario(scenario_cfg=cfg, contract=contract)
        return align_to_schema(landscape.as_tensor_dict(), contract=landscape.contract)


class GenericTabularOrNumpyAdapter(DatasetAdapter):
    """Plug-and-play adapter for organiser CSV/NPZ/NPY drops (e.g., hour-12 dropzone).

    Supports:
      - `.npz` containing any subset of internal channel names (or common aliases)
      - `.npy` shape `(C, H, W)` or `(H, W)`
      - `.csv` with `(row, col, ...)` columns
    """

    name = "generic_dropzone"

    ALIASES: dict[str, tuple[str, ...]] = {
        "elevation_m": ("elevation_m", "elevation", "dem", "elev", "height"),
        "slope_deg": ("slope_deg", "slope"),
        "fuel_density": ("fuel_density", "fuel", "vegetation", "veg", "ndvi", "fuel_load"),
        "fuel_moisture": ("fuel_moisture", "moisture", "humidity", "fuel_humidity"),
        "wind_u_mps": ("wind_u_mps", "wind_u", "u_wind", "u10"),
        "wind_v_mps": ("wind_v_mps", "wind_v", "v_wind", "v10"),
        "prior_fire_mask": (
            "prior_fire_mask",
            "fire_mask",
            "prev_fire_mask",
            "active_fire",
            "fire",
        ),
        "ignition_risk": ("ignition_risk", "risk", "ignition_prob"),
    }

    def _canonical_key(self, raw_key: str) -> str | None:
        lk = raw_key.strip().lower()
        for canon, aliases in self.ALIASES.items():
            if lk in aliases:
                return canon
        return None

    def load(
        self, source: str | Path | None = None, contract: GridContract | None = None
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        contract = contract or GridContract()
        if source is None:
            raise ValueError("GenericTabularOrNumpyAdapter requires a file path.")
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"Dataset file not found: {path}")

        raw_arrays: dict[str, np.ndarray] = {}
        tabular_stats: dict[str, int] = {}

        if path.suffix.lower() == ".npz":
            data = np.load(path)
            for key in data.files:
                canon = self._canonical_key(key)
                if canon:
                    raw_arrays[canon] = np.asarray(data[key], dtype=np.float32)
        elif path.suffix.lower() == ".npy":
            arr = np.load(path)
            if arr.ndim == 2:
                raw_arrays["prior_fire_mask"] = arr.astype(np.float32)
            elif arr.ndim == 3:
                for idx, canon in enumerate(contract.channels[: arr.shape[0]]):
                    raw_arrays[canon] = arr[idx].astype(np.float32)
            else:
                raise ValueError(f"Unsupported .npy shape {arr.shape}")
        elif path.suffix.lower() == ".csv":
            df = pd.read_csv(path)
            cleaned, tabular_stats = clean_tabular_records(df, key_cols=["row", "col"])
            if "row" not in cleaned.columns or "col" not in cleaned.columns:
                raise ValueError("CSV must contain 'row' and 'col' columns for grid mapping.")
            h, w = contract.shape
            rows = np.clip(cleaned["row"].astype(int).to_numpy(), 0, h - 1)
            cols = np.clip(cleaned["col"].astype(int).to_numpy(), 0, w - 1)
            for col_name in cleaned.columns:
                canon = self._canonical_key(col_name)
                if canon:
                    grid = np.full((h, w), np.nan, dtype=np.float32)
                    grid[rows, cols] = cleaned[col_name].astype(float).to_numpy()
                    raw_arrays[canon] = grid
        else:
            raise ValueError(f"Unsupported dropzone format: {path.suffix}")

        aligned, report = align_to_schema(raw_arrays, contract=contract)
        if tabular_stats:
            report["tabular_cleaning"] = tabular_stats
        report["source_file"] = str(path)
        return aligned, report


ADAPTER_REGISTRY: dict[str, type[DatasetAdapter]] = {
    SyntheticScenarioAdapter.name: SyntheticScenarioAdapter,
    GenericTabularOrNumpyAdapter.name: GenericTabularOrNumpyAdapter,
}


def get_adapter(name: str) -> DatasetAdapter:
    if name not in ADAPTER_REGISTRY:
        raise KeyError(f"Unknown adapter '{name}'. Available: {sorted(ADAPTER_REGISTRY)}")
    return ADAPTER_REGISTRY[name]()
