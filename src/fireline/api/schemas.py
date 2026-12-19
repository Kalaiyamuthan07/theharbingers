"""Pydantic request and response schemas for the Fireline FastAPI backend."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str = "ok"
    offline_ready: bool = True
    version: str = "0.2.0"


class MissionRunRequest(BaseModel):
    source_file: str = Field(..., description="Path to uploaded/dropped organizer file.")
    mission_id: str = "mission_day"
    n_ensemble: int = 8
    n_seeds: int = 4
    max_steps: int = 36


class MissionRunResponse(BaseModel):
    mission_id: str
    generated_at_utc: str
    data_quality: dict[str, Any]
    prediction: dict[str, Any]
    strategy_kpis: dict[str, Any]
    low_confidence_columns: list[str]
    prob_grid_downsampled: list[list[float]]
    timestamped_log: list[str]
    exports: dict[str, str]
