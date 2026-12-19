"""Optional Adaption Labs Adaptive Data wrapper (disabled by default: ADAPTION_ENABLED=false).

Reads API key strictly from environment variable `ADAPTION_API_KEY`.
Never called in the core offline simulation/model/API path.
"""

from __future__ import annotations

import os
from typing import Any


class AdaptionClient:
    """Thin stub client gated by ADAPTION_ENABLED=false."""

    def __init__(self) -> None:
        self.enabled = os.getenv("ADAPTION_ENABLED", "false").lower() == "true"
        self.api_key = os.getenv("ADAPTION_API_KEY", "")

    def _require_enabled(self) -> None:
        if not self.enabled:
            raise RuntimeError(
                "Adaption integration is disabled (set ADAPTION_ENABLED=true and ADAPTION_API_KEY)."
            )
        if not self.api_key:
            raise RuntimeError("Missing ADAPTION_API_KEY environment variable.")

    def upload(self, path: str) -> dict[str, Any]:
        self._require_enabled()
        raise NotImplementedError("Confirm SDK method name against docs.adaptionlabs.ai.")

    def run(self, dataset_id: str, recipe: dict[str, Any]) -> dict[str, Any]:
        self._require_enabled()
        raise NotImplementedError("Confirm SDK method name against docs.adaptionlabs.ai.")

    def evaluate(self, run_id: str) -> dict[str, Any]:
        self._require_enabled()
        raise NotImplementedError("Confirm SDK method name against docs.adaptionlabs.ai.")

    def download(self, dataset_id: str, out_path: str) -> str:
        self._require_enabled()
        raise NotImplementedError("Confirm SDK method name against docs.adaptionlabs.ai.")
