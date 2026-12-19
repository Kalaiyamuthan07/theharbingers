"""Evaluation metrics and baseline-vs-optimised scorecard generation."""

from fireline.evaluation.metrics import (
    compute_run_metrics,
    evaluate_comparison,
    save_scorecard,
)

__all__ = ["compute_run_metrics", "evaluate_comparison", "save_scorecard"]
