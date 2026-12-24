"""Adapter mapping unknown external files onto the canonical Prometheus schema.

Enforces upload safety limits (allowed extensions + max file size) and never
executes uploaded content.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from prometheus.data.ingest import load_source, profile_dataframe
from prometheus.data.schema import ColumnMapping, infer_schema_mapping

ALLOWED_EXTENSIONS: frozenset[str] = frozenset(
    {".csv", ".tsv", ".json", ".npy", ".npz", ".xlsx", ".xls", ".tif", ".tiff", ".nc", ".nc4"}
)
MAX_UPLOAD_BYTES: int = 25 * 1024 * 1024  # 25 MB hard cap


class UnsafeUploadError(ValueError):
    """Raised when an uploaded/imported file violates safety type or size limits."""


def sanitize_scenario_id(raw_name: str) -> str:
    stem = Path(raw_name).stem.lower()
    cleaned = re.sub(r"[^a-z0-9_-]+", "_", stem).strip("_")
    return cleaned or "imported_scenario"


def validate_upload_safety(filename: str, size_bytes: int) -> None:
    """Reject disallowed extensions or oversized files before parsing."""
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise UnsafeUploadError(
            f"Unsupported/disallowed file extension '{ext}'. Allowed: {sorted(ALLOWED_EXTENSIONS)}"
        )
    if size_bytes > MAX_UPLOAD_BYTES:
        raise UnsafeUploadError(
            f"File too large ({size_bytes} bytes > max {MAX_UPLOAD_BYTES} bytes)."
        )


@dataclass
class ScenarioProfile:
    """Profile + column mapping report returned before human confirmation."""

    scenario_id: str
    source_file: str
    kind: str
    profile: dict[str, Any]
    mappings: list[ColumnMapping]
    low_confidence_columns: list[str]
    raw_df: pd.DataFrame | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "scenario_id": self.scenario_id,
            "source_file": self.source_file,
            "kind": self.kind,
            "profile": self.profile,
            "mappings": [m.to_dict() for m in self.mappings],
            "low_confidence_columns": self.low_confidence_columns,
            "needs_human_confirmation": len(self.low_confidence_columns) > 0,
        }


def profile_scenario_file(
    path: str | Path,
    scenario_id: str | None = None,
    low_confidence_threshold: float = 0.65,
) -> ScenarioProfile:
    """Validate file safety, profile contents, and infer canonical column + unit mappings."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Scenario file not found: {p}")
    validate_upload_safety(p.name, p.stat().st_size)

    sid = sanitize_scenario_id(scenario_id or p.name)
    kind, data = load_source(p)
    if kind == "tabular":
        assert isinstance(data, pd.DataFrame)
        prof = profile_dataframe(data)
        mappings = infer_schema_mapping(data, low_confidence_threshold=low_confidence_threshold)
        low_conf = [m.raw_column for m in mappings if m.needs_confirmation]
        return ScenarioProfile(
            scenario_id=sid,
            source_file=str(p),
            kind=kind,
            profile=prof,
            mappings=mappings,
            low_confidence_columns=low_conf,
            raw_df=data,
        )

    assert isinstance(data, dict)
    summary = {k: {"shape": list(v.shape), "dtype": str(v.dtype)} for k, v in data.items()}
    return ScenarioProfile(
        scenario_id=sid,
        source_file=str(p),
        kind=kind,
        profile={"channels": summary},
        mappings=[],
        low_confidence_columns=[],
        raw_df=None,
    )
