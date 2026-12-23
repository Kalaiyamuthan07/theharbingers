"""Build-time Adaption Labs integration (https://docs.adaptionlabs.ai).

Rules (from AGENTS.md & Fireline 2 BUILD_PLAN.md):
- Reads API key strictly from environment variable ``ADAPTION_API_KEY``.
- Build-time ONLY (creating & training the text report reader). Never called at runtime.
- REFUSES to upload anything from ``data/01_raw/``, ``BLIND01``, or ``BLIND02``.
- Gated behind ``ADAPTION_ENABLED=true`` and explicit user approval before any paid run.
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

_FORBIDDEN_SUBSTRINGS = ("data/01_raw", "data\\01_raw", "blind01", "blind02", "calibration_truth")


def _assert_safe_upload_path(path: str | Path) -> Path:
    p = Path(path)
    norm = str(p.as_posix()).lower()
    for bad in _FORBIDDEN_SUBSTRINGS:
        if bad.replace("\\", "/") in norm:
            raise ValueError(
                f"Refusing to upload forbidden path '{p}'. "
                "Never upload organiser or blind data to Adaption."
            )
    if not p.exists():
        raise FileNotFoundError(f"Upload file not found: {p}")
    return p


class AdaptionClient:
    """Wrapper around the official ``adaption`` Python SDK (>=0.7.0)."""

    def __init__(self) -> None:
        self.enabled = os.getenv("ADAPTION_ENABLED", "false").lower() == "true"
        self.api_key = os.getenv("ADAPTION_API_KEY", "")
        self._sdk_client: Any | None = None

    def _require_enabled(self) -> Any:
        if not self.enabled:
            raise RuntimeError(
                "Adaption integration is disabled. "
                "Set ADAPTION_ENABLED=true and ADAPTION_API_KEY to run."
            )
        if not self.api_key:
            raise RuntimeError(
                "Missing ADAPTION_API_KEY environment variable. "
                "Export it in your shell (never commit keys)."
            )
        if self._sdk_client is None:
            try:
                from adaption import Adaption
            except ImportError as exc:
                raise RuntimeError(
                    "The 'adaption' SDK is not installed. "
                    "Install with: uv pip install 'adaption>=0.7.0'"
                ) from exc
            self._sdk_client = Adaption(api_key=self.api_key)
        return self._sdk_client

    def upload_raw_dataset(
        self,
        path: str | Path,
        prompt_col: str = "prompt",
        completion_col: str = "completion",
        wait_seconds: int = 120,
    ) -> dict[str, Any]:
        """Upload a generated synthetic CSV dataset using ``processing_mode='raw'``."""
        safe_path = _assert_safe_upload_path(path)
        client = self._require_enabled()
        ds = client.datasets.upload_file(
            str(safe_path),
            processing_mode="raw",
            column_mapping={"prompt": prompt_col, "completion": completion_col},
        )
        dataset_id = ds.dataset_id
        deadline = time.time() + wait_seconds
        row_count = None
        while time.time() < deadline:
            status = client.datasets.get_status(dataset_id)
            if getattr(status, "row_count", None) is not None:
                row_count = status.row_count
                break
            time.sleep(2)
        return {"dataset_id": dataset_id, "row_count": row_count, "path": str(safe_path.as_posix())}

    def start_autoscientist_run(
        self,
        dataset_id: str,
        max_iterations: int | None = None,
        target_win_rate: float | None = None,
    ) -> dict[str, Any]:
        """Launch an AutoScientist fine-tuning run on an uploaded synthetic dataset."""
        client = self._require_enabled()
        kwargs: dict[str, Any] = {"dataset_id": dataset_id}
        if max_iterations is not None:
            kwargs["max_iterations"] = max_iterations
        if target_win_rate is not None:
            kwargs["target_win_rate"] = target_win_rate
        run = client.autoscientist.create(**kwargs)
        return {"experiment_id": getattr(run, "experiment_id", None), "dataset_id": dataset_id}

    def list_datasets(self) -> list[dict[str, Any]]:
        client = self._require_enabled()
        items = client.datasets.list()
        return [
            {"dataset_id": getattr(i, "dataset_id", None), "name": getattr(i, "name", None)}
            for i in (items or [])
        ]
