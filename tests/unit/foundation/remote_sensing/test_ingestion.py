"""Tests for observation-frame ingestion/normalization."""

from __future__ import annotations

import pandas as pd
import pytest

from hazard_platform.foundation.remote_sensing.ingestion import (
    ingest_observation_frame,
    ingest_raster,
)


def _raw() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "h3_index_res9": ["a", "b"],
            "date": pd.to_datetime(["2025-06-01", "2025-06-01"]),
            "variable": ["ndvi", "ndvi"],
            "observation_value": [0.5, 0.6],
            "retrieval_quality": ["good", "poor"],
        }
    )


@pytest.mark.unit
def test_stamps_source_and_defaults_flags() -> None:
    out = ingest_observation_frame(_raw(), source_sensor="MODIS", source_product="MOD13Q1")
    assert (out["source_sensor"] == "MODIS").all()
    assert (out["source_product"] == "MOD13Q1").all()
    for flag in ("cloud_flag", "snow_flag", "water_flag", "interpolation_flag"):
        assert (out[flag] == 0).all()


@pytest.mark.unit
def test_confidence_derived_from_quality() -> None:
    out = ingest_observation_frame(
        _raw(), source_sensor="MODIS", source_product="MOD13Q1",
        quality_confidence={"good": 0.9, "poor": 0.3},
    )
    assert out.loc[out["retrieval_quality"] == "good", "observation_confidence"].iloc[0] == 0.9
    assert out.loc[out["retrieval_quality"] == "poor", "observation_confidence"].iloc[0] == 0.3


@pytest.mark.unit
def test_confidence_defaults_to_one_without_quality() -> None:
    raw = _raw().drop(columns=["retrieval_quality"])
    out = ingest_observation_frame(raw, source_sensor="X", source_product="Y")
    assert (out["observation_confidence"] == 1.0).all()


@pytest.mark.unit
def test_raster_path_still_raises() -> None:
    with pytest.raises(NotImplementedError, match="ingest_raster"):
        ingest_raster("/tmp/x.tif", source_product="MODIS")
