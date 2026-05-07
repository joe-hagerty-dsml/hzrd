"""Unit tests for foundation/temporal/calendar.py."""

from __future__ import annotations

import pandas as pd
import pytest

from hazard_platform.foundation.temporal import calendar


@pytest.mark.unit
class TestDayOfYear:
    def test_basic(self) -> None:
        out = calendar.day_of_year(pd.to_datetime(["2026-01-01", "2026-12-31"]))
        assert out.tolist() == [1, 365]


@pytest.mark.unit
class TestSeasonLabel:
    def test_winter_summer(self) -> None:
        out = calendar.season_label(
            pd.to_datetime(["2026-01-15", "2026-04-15", "2026-07-15", "2026-10-15"])
        )
        assert out.tolist() == ["DJF", "MAM", "JJA", "SON"]


@pytest.mark.unit
class TestWaterYear:
    def test_oct_starts_new_water_year(self) -> None:
        out = calendar.water_year(
            pd.to_datetime(["2026-09-30", "2026-10-01", "2027-08-15"])
        )
        assert out.tolist() == [2026, 2027, 2027]
