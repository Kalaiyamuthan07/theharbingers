"""Adapter mapping organizer mission files onto the canonical Prometheus schema."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from prometheus.data.ingest import load_source, profile_dataframe
from prometheus.data.schema import ColumnMapping, infer_schema_mapping


@dataclass
class MissionProfile:
    """Profile + column mapping report returned before human confirmation."""

    source_file: str
    kind: str
    profile: dict[str, Any]
    mappings: list[ColumnMapping]
    low_confidence_columns: list[str]
    raw_df: pd.DataFrame | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_file": self.source_file,
            "kind": self.kind,
            "profile": self.profile,
            "mappings": [m.to_dict() for m in self.mappings],
            "low_confidence_columns": self.low_confidence_columns,
            "needs_human_confirmation": len(self.low_confidence_columns) > 0,
        }


def profile_mission_file(
    path: str | Path,
    low_confidence_threshold: float = 0.65,
) -> MissionProfile:
    """Profile an organizer file and infer canonical column + unit mappings."""
    p = Path(path)
    kind, data = load_source(p)
    if kind == "tabular":
        assert isinstance(data, pd.DataFrame)
        prof = profile_dataframe(data)
        mappings = infer_schema_mapping(data, low_confidence_threshold=low_confidence_threshold)
        low_conf = [m.raw_column for m in mappings if m.needs_confirmation]
        return MissionProfile(
            source_file=str(p),
            kind=kind,
            profile=prof,
            mappings=mappings,
            low_confidence_columns=low_conf,
            raw_df=data,
        )

    # Raster dict fallback (.npz/.npy/.tif/.nc)
    assert isinstance(data, dict)
    summary = {k: {"shape": list(v.shape), "dtype": str(v.dtype)} for k, v in data.items()}
    return MissionProfile(
        source_file=str(p),
        kind=kind,
        profile={"channels": summary},
        mappings=[],
        low_confidence_columns=[],
        raw_df=None,
    )
