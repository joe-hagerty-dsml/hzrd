"""Tests for temporal compositing."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hazard_platform.foundation.remote_sensing.compositing import (
    composite_daily,
    composite_window,
)


def _obs() -> pd.DataFrame:
    dates = pd.date_range("2025-06-01", periods=8, freq="D")
    return pd.DataFrame(
        {
            "h3_index_res9": ["a"] * 8,
            "variable": ["ndvi"] * 8,
            "date": dates,
            "observation_value": [0.5, 0.6, np.nan, 0.7, 0.4, 0.9, 0.8, 0.6],
        }
    )


@pytest.mark.unit
def test_window_collapses_to_one_bucket() -> None:
    out = composite_window(_obs(), window="8d", method="mean")
    assert len(out) == 1
    # Mean ignores the NaN.
    assert out["observation_value"].iloc[0] == pytest.approx(np.nanmean(
        [0.5, 0.6, 0.7, 0.4, 0.9, 0.8, 0.6]
    ))


@pytest.mark.unit
def test_max_value_method() -> None:
    out = composite_window(_obs(), window="8d", method="max_value")
    assert out["observation_value"].iloc[0] == pytest.approx(0.9)


@pytest.mark.unit
def test_nearest_date_takes_last_valid() -> None:
    out = composite_window(_obs(), window="8d", method="nearest_date")
    assert out["observation_value"].iloc[0] == pytest.approx(0.6)  # last day's value


@pytest.mark.unit
def test_daily_keeps_per_day_rows() -> None:
    out = composite_daily(_obs())
    # 8 days, but one is fully NaN -> still a row, value NaN.
    assert len(out) == 8


@pytest.mark.unit
def test_unknown_method_raises() -> None:
    with pytest.raises(ValueError, match="method must be one of"):
        composite_window(_obs(), window="8d", method="p95")


@pytest.mark.unit
def test_empty_returns_empty() -> None:
    empty = pd.DataFrame(columns=["h3_index_res9", "variable", "date", "observation_value"])
    assert composite_window(empty, window="8d", method="mean").empty
