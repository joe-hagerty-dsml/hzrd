"""Unit tests for foundation/forecast/kernels.py."""

from __future__ import annotations

import numpy as np
import pytest

from hazard_platform.foundation.forecast import kernels


@pytest.mark.unit
class TestHorizonBucketFromHours:
    def test_short_term_boundary(self) -> None:
        h = np.array([0.0, 24.0, 72.0])
        out = kernels.horizon_bucket_from_hours(
            h, short_term_max_hours=72, medium_term_max_hours=336,
        )
        assert list(out) == ["short_term", "short_term", "short_term"]

    def test_medium_and_long(self) -> None:
        h = np.array([100.0, 336.0, 500.0, 1000.0])
        out = kernels.horizon_bucket_from_hours(
            h, short_term_max_hours=72, medium_term_max_hours=336,
        )
        assert list(out) == ["medium_term", "medium_term", "long_term", "long_term"]

    def test_nan_maps_to_historical(self) -> None:
        h = np.array([np.nan, 12.0])
        out = kernels.horizon_bucket_from_hours(
            h, short_term_max_hours=72, medium_term_max_hours=336,
        )
        assert out[0] == "historical"
        assert out[1] == "short_term"


@pytest.mark.unit
class TestEnsembleExceedanceProbability:
    def test_simple_case(self) -> None:
        members = np.array(
            [
                [1.0, 5.0, 10.0],
                [2.0, 6.0, 11.0],
                [0.5, 7.0, 9.0],
                [3.0, 4.0, 12.0],
            ]
        )  # 4 members x 3 obs
        out = kernels.ensemble_exceedance_probability(members, threshold=5.0)
        assert out[0] == pytest.approx(0.0)
        # at obs 1 (col 1): values 5,6,7,4 → 6,7 > 5 → 2/4
        assert out[1] == pytest.approx(0.5)
        # at obs 2 (col 2): all > 5 → 1.0
        assert out[2] == pytest.approx(1.0)

    def test_nan_members_dropped(self) -> None:
        members = np.array([[1.0, np.nan], [3.0, 5.0]])
        out = kernels.ensemble_exceedance_probability(members, threshold=2.0)
        # col 0: members 1,3, only 3>2 → 1/2
        # col 1: only 5 valid, 5>2 → 1.0
        assert out[0] == pytest.approx(0.5)
        assert out[1] == pytest.approx(1.0)

    def test_all_nan_column_returns_nan(self) -> None:
        members = np.array([[np.nan, 1.0], [np.nan, 2.0]])
        out = kernels.ensemble_exceedance_probability(members, threshold=0.5)
        assert np.isnan(out[0])
        assert out[1] == pytest.approx(1.0)

    def test_requires_2d(self) -> None:
        with pytest.raises(ValueError, match="2-D"):
            kernels.ensemble_exceedance_probability(np.array([1.0, 2.0]), threshold=0.0)


@pytest.mark.unit
class TestAlignValidTime:
    def test_basic(self) -> None:
        issue = np.array(["2026-01-01T00", "2026-01-01T12"], dtype="datetime64[ns]")
        horizons = np.array([24.0, 6.0])
        out = kernels.align_valid_time(issue, horizons)
        assert out[0] == np.datetime64("2026-01-02T00")
        assert out[1] == np.datetime64("2026-01-01T18")

    def test_nan_horizon_returns_nat(self) -> None:
        issue = np.array(["2026-01-01"], dtype="datetime64[ns]")
        horizons = np.array([np.nan])
        out = kernels.align_valid_time(issue, horizons)
        assert np.isnat(out[0])


@pytest.mark.unit
class TestStateInitialize:
    def test_picks_latest_at_or_before_issue(self) -> None:
        dates = np.array(
            ["2026-01-01", "2026-02-01", "2026-03-01"], dtype="datetime64[ns]",
        )
        values = np.array([10.0, 20.0, 30.0])
        issue = np.datetime64("2026-02-15")
        v, t = kernels.state_initialize(dates, values, issue)
        assert v == pytest.approx(20.0)
        assert t == np.datetime64("2026-02-01")

    def test_no_history_returns_nan_nat(self) -> None:
        dates = np.array(["2026-03-01"], dtype="datetime64[ns]")
        values = np.array([99.0])
        issue = np.datetime64("2026-01-01")
        v, t = kernels.state_initialize(dates, values, issue)
        assert np.isnan(v)
        assert np.isnat(t)


@pytest.mark.unit
class TestHorizonIndexRanges:
    def test_groups_min_max_per_bucket(self) -> None:
        issues = np.array(
            ["2026-01-01", "2026-01-01", "2026-01-01"], dtype="datetime64[ns]",
        )
        valids = np.array(
            ["2026-01-02", "2026-01-04", "2026-01-10"], dtype="datetime64[ns]",
        )
        buckets = np.array(["short_term", "short_term", "medium_term"])
        out = kernels.horizon_index_ranges(issues, valids, buckets)
        key_short = (issues[0], "short_term")
        key_med = (issues[0], "medium_term")
        assert out[key_short] == (np.datetime64("2026-01-02"), np.datetime64("2026-01-04"))
        assert out[key_med] == (np.datetime64("2026-01-10"), np.datetime64("2026-01-10"))

    def test_empty_input(self) -> None:
        out = kernels.horizon_index_ranges(
            np.array([], dtype="datetime64[ns]"),
            np.array([], dtype="datetime64[ns]"),
            np.array([]),
        )
        assert out == {}


@pytest.mark.unit
class TestQualitySummaryByGroup:
    def test_group_pass_fractions(self) -> None:
        flags = np.array(["ok", "ok", "stale", "ok", "missing"])
        groups = np.array(["temp", "temp", "temp", "precip", "precip"])
        out = kernels.quality_summary_by_group(flags, groups)
        assert out["temp"][0] == pytest.approx(2 / 3)
        assert out["temp"][1] == "stale"
        assert out["precip"][0] == pytest.approx(0.5)
        assert "missing" in out["precip"][1]

    def test_all_ok(self) -> None:
        flags = np.array(["ok", "ok"])
        groups = np.array(["a", "a"])
        out = kernels.quality_summary_by_group(flags, groups)
        assert out["a"] == (1.0, "")
