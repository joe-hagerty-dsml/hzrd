"""Tests for temporal harmonization."""

from __future__ import annotations

import datetime

import pandas as pd
import pytest

from hazard_platform.temporal.harmonize import assign_temporal_bounds, generate_daily_range


class TestTemporalBounds:
    def test_snapshot_strategy(self):
        df = pd.DataFrame({"value": [1, 2, 3]})
        result = assign_temporal_bounds(df, strategy="snapshot")
        assert "valid_from" in result.columns
        assert "valid_to" in result.columns
        assert result["valid_from"].iloc[0] == datetime.date(2020, 1, 1)
        assert result["valid_to"].iloc[0] is None

    def test_time_series_strategy(self):
        df = pd.DataFrame({
            "date": pd.to_datetime(["2023-01-01", "2023-01-02"]),
            "value": [1, 2],
        })
        result = assign_temporal_bounds(df, strategy="time_series", date_col="date")
        assert "valid_from" in result.columns
        assert "date" not in result.columns

    def test_time_series_requires_date_col(self):
        df = pd.DataFrame({"value": [1]})
        with pytest.raises(ValueError, match="date_col"):
            assign_temporal_bounds(df, strategy="time_series")

    def test_unknown_strategy(self):
        df = pd.DataFrame({"value": [1]})
        with pytest.raises(ValueError, match="Unknown"):
            assign_temporal_bounds(df, strategy="invalid")


class TestDailyRange:
    def test_generate_range(self):
        dates = generate_daily_range(datetime.date(2023, 1, 1), datetime.date(2023, 1, 5))
        assert len(dates) == 5
        assert dates[0] == datetime.date(2023, 1, 1)
        assert dates[-1] == datetime.date(2023, 1, 5)

    def test_single_day(self):
        dates = generate_daily_range(datetime.date(2023, 6, 15), datetime.date(2023, 6, 15))
        assert len(dates) == 1

    def test_invalid_range(self):
        with pytest.raises(ValueError, match="start_date"):
            generate_daily_range(datetime.date(2023, 12, 31), datetime.date(2023, 1, 1))
