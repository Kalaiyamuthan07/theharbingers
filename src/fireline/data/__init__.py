"""Data ingestion, preprocessing, and synthetic scenario generation."""

from fireline.data.loaders import (
    ADAPTER_REGISTRY,
    DatasetAdapter,
    GenericTabularOrNumpyAdapter,
    SyntheticScenarioAdapter,
    get_adapter,
)
from fireline.data.preprocess import align_to_schema, compute_slope_deg, data_quality_report
from fireline.data.synthetic import SyntheticLandscape, generate_scenario

__all__ = [
    "ADAPTER_REGISTRY",
    "DatasetAdapter",
    "GenericTabularOrNumpyAdapter",
    "SyntheticLandscape",
    "SyntheticScenarioAdapter",
    "align_to_schema",
    "compute_slope_deg",
    "data_quality_report",
    "generate_scenario",
    "get_adapter",
]
