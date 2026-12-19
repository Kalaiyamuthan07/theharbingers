"""End-to-end tests of ingest, schema adapter, cleaning, and validation on fake organizer data."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fireline.data.clean import clean_dataframe
from fireline.data.grid import tabular_to_grid
from fireline.data.ingest import load_source, profile_dataframe
from fireline.data.schema import infer_schema_mapping
from fireline.data.validate import (
    SchemaValidationError,
    validate_cleaned_dataframe,
    validate_raster_stack,
    write_data_quality_report,
)


def _make_fake_organizer_csv(tmp_path: Path) -> Path:
    """Create a messy fake organizer dataset with renamed columns, mixed units, NaNs & dups."""
    rows = [
        {
            "obs_time": "2026-12-19 08:00:00",
            "iy": 10,
            "ix": 12,
            "ELEV_FT": 5249.34,       # ~1600 m
            "WSPD_KMH": 18.0,         # 5.0 m/s
            "wind_towards": 45.0,     # mathematical towards -> 225 deg FROM
            "TEMP_F": 86.0,           # 30.0 C
            "RH_PCT": 40.0,           # 0.40 fraction
            "fuel_class": 2,
            "fuel_kg_m2": 1.4,
            "ndvi": 0.65,
        },
        {
            "obs_time": "2026-12-19 08:10:00",
            "iy": 10,
            "ix": 13,
            "ELEV_FT": np.nan,        # missing elevation
            "WSPD_KMH": np.nan,       # missing wind
            "wind_towards": 45.0,
            "TEMP_F": 89.6,           # 32.0 C
            "RH_PCT": 35.0,           # 0.35 fraction
            "fuel_class": 2,
            "fuel_kg_m2": np.nan,     # missing fuel load (impute by fuel class)
            "ndvi": 0.70,
        },
        {
            "obs_time": "2026-12-19 08:10:00",  # duplicate cell + timestamp
            "iy": 10,
            "ix": 13,
            "ELEV_FT": 5300.0,
            "WSPD_KMH": 21.6,         # 6.0 m/s
            "wind_towards": 50.0,
            "TEMP_F": 89.6,
            "RH_PCT": 150.0,          # impossible >100% -> flagged & imputed
            "fuel_class": 2,
            "fuel_kg_m2": 1.6,
            "ndvi": 0.72,
        },
        {
            "obs_time": "2026-12-19 08:20:00",
            "iy": 11,
            "ix": 14,
            "ELEV_FT": 5400.0,
            "WSPD_KMH": 25.2,         # 7.0 m/s
            "wind_towards": 90.0,     # 270 deg FROM
            "TEMP_F": 91.4,           # 33.0 C
            "RH_PCT": 30.0,           # 0.30 fraction
            "fuel_class": 3,
            "fuel_kg_m2": 2.5,
            "ndvi": 0.82,
        },
    ]
    csv_path = tmp_path / "fake_organizer_drop.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    return csv_path


def test_fake_organizer_pipeline_end_to_end(tmp_path: Path):
    csv_path = _make_fake_organizer_csv(tmp_path)
    kind, raw_df = load_source(csv_path)
    assert kind == "tabular"
    assert isinstance(raw_df, pd.DataFrame)

    prof = profile_dataframe(raw_df)
    assert prof["rows"] == 4
    assert prof["missing_pct"]["ELEV_FT"] > 0

    mappings = infer_schema_mapping(raw_df)
    mapped_names = {m.canonical_name for m in mappings}
    assert {
        "timestamp",
        "row",
        "col",
        "elevation",
        "wind_speed",
        "wind_dir",
        "temperature",
        "humidity",
        "fuel_model",
        "fuel_load",
        "veg_density",
    }.issubset(mapped_names)

    result = clean_dataframe(raw_df, mappings=mappings, duplicate_strategy="keep_latest")
    clean_df = result.dataframe

    # Duplicates removed (4 -> 3)
    assert len(clean_df) == 3
    assert result.log["duplicates_removed"] == 1
    # Impossible humidity (150% -> 1.50) flagged and nulled before imputation
    assert result.log["outliers_flagged_and_nulled"]["humidity"] == 1
    # Units converted properly
    assert clean_df["elevation"].iloc[0] == pytest.approx(1600.0, abs=0.5)
    assert clean_df["wind_speed"].iloc[0] == pytest.approx(5.0, abs=0.05)
    assert clean_df["wind_dir"].iloc[0] == pytest.approx(225.0, abs=0.5)
    assert clean_df["temperature"].iloc[0] == pytest.approx(30.0, abs=0.05)
    assert clean_df["humidity"].iloc[0] == pytest.approx(0.40, abs=0.01)

    # Validation succeeds loudly
    val_summary = validate_cleaned_dataframe(clean_df)
    assert val_summary["valid"] is True

    # Audit artifacts saved
    log_path = result.save_log(tmp_path / "cleaning_log.json")
    dq_path = write_data_quality_report(
        result.log, val_summary, tmp_path / "data_quality_report.json"
    )
    assert json.loads(log_path.read_text(encoding="utf-8"))["duplicates_removed"] == 1
    assert json.loads(dq_path.read_text(encoding="utf-8"))["valid"] is True

    # Rasterise onto fixed 64x64 grid
    rasters, _ = tabular_to_grid(clean_df, height=64, width=64)
    r_val = validate_raster_stack(rasters, expected_shape=(64, 64))
    assert r_val["valid"] is True
    assert rasters["elevation"].shape == (64, 64)


def test_validation_fails_loudly_on_out_of_bounds():
    bad_df = pd.DataFrame({"row": [0], "col": [0], "humidity": [1.8]})
    with pytest.raises(SchemaValidationError):
        validate_cleaned_dataframe(bad_df)
