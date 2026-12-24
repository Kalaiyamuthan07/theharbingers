"""Local offline MLflow tracking and champion alias helper (`file:./mlruns`)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import mlflow


def setup_mlflow(
    tracking_uri: str = "sqlite:///mlruns/mlflow.db", experiment_name: str = "prometheus"
) -> None:
    """Configure MLflow to log strictly to a local SQLite/file store (works offline)."""
    if tracking_uri.startswith("sqlite:///"):
        db_path = Path(tracking_uri.replace("sqlite:///", ""))
        db_path.parent.mkdir(parents=True, exist_ok=True)
    elif tracking_uri.startswith("file:"):
        Path(tracking_uri.replace("file:", "")).mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)


def log_model_run(
    run_name: str,
    params: dict[str, Any],
    metrics: dict[str, float],
    tags: dict[str, str] | None = None,
    artifact_path: str | Path | None = None,
) -> str:
    """Log params, metrics, tags, and optional local artifact file to MLflow."""
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params(params)
        mlflow.log_metrics({k: float(v) for k, v in metrics.items()})
        if tags:
            mlflow.set_tags(tags)
        if artifact_path and Path(artifact_path).exists():
            mlflow.log_artifact(str(artifact_path))
        return str(run.info.run_id)
