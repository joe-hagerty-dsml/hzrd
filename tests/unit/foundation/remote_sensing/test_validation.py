"""Tests for observation-frame validation."""

from __future__ import annotations

import pandas as pd
import pytest

from hazard_platform.foundation.remote_sensing.validation import (
    validate_observation_frame,
)


def _valid() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "h3_index_res9": ["a"],
            "date": pd.to_datetime(["2025-06-01"]),
            "variable": ["ndvi"],
            "source_sensor": ["MODIS"],
            "source_product": ["MOD13Q1"],
            "observation_value": [0.5],
            "observation_confidence": [0.9],
            "cloud_flag": [0],
        }
    )


@pytest.mark.unit
def test_valid_frame_passes() -> None:
    assert len(validate_observation_frame(_valid())) == 1


@pytest.mark.unit
def test_missing_column_raises() -> None:
    bad = _valid().drop(columns=["source_sensor"])
    with pytest.raises(ValueError, match="missing required columns"):
        validate_observation_frame(bad)


@pytest.mark.unit
def test_bad_flag_value_raises() -> None:
    bad = _valid()
    bad["cloud_flag"] = [2]
    with pytest.raises(ValueError, match="must be 0/1"):
        validate_observation_frame(bad)


@pytest.mark.unit
def test_confidence_out_of_range_raises() -> None:
    bad = _valid()
    bad["observation_confidence"] = [1.5]
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        validate_observation_frame(bad)
