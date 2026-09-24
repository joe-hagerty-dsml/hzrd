"""Unit tests for foundation/climatology/kernels.py."""

from __future__ import annotations

import numpy as np
import pytest

from hazard_platform.foundation.climatology import kernels


@pytest.mark.unit
class TestSeasonFromMonth:
    def test_known_months(self) -> None:
        months = np.array([1, 2, 3, 5, 6, 8, 9, 11, 12])
        seasons = kernels.season_from_month(months)
        assert list(seasons) == ["DJF", "DJF", "MAM", "MAM", "JJA", "JJA", "SON", "SON", "DJF"]

    def test_invalid_month_returns_empty_string(self) -> None:
        seasons = kernels.season_from_month(np.array([0, 13]))
        assert list(seasons) == ["", ""]


@pytest.mark.unit
class TestMonthlyClimatology:
    def test_per_month_mean(self) -> None:
        # 24 months: each month has values [m, m+12], so mean is m+6.
        months = np.tile(np.arange(1, 13), 2)
        values = np.concatenate([np.arange(1, 13).astype(float),
                                 np.arange(13, 25).astype(float)])
        clim = kernels.monthly_climatology(values, months)
        expected = np.arange(1, 13) + 6.0
        assert np.allclose(clim, expected)

    def test_missing_month_returns_nan(self) -> None:
        months = np.array([1, 1, 5])
        values = np.array([2.0, 4.0, 10.0])
        clim = kernels.monthly_climatology(values, months)
        assert clim[0] == pytest.approx(3.0)  # Jan
        assert np.isnan(clim[1])  # Feb missing
        assert clim[4] == pytest.approx(10.0)  # May

    def test_nan_values_ignored(self) -> None:
        months = np.array([3, 3, 3])
        values = np.array([2.0, np.nan, 4.0])
        clim = kernels.monthly_climatology(values, months)
        assert clim[2] == pytest.approx(3.0)


@pytest.mark.unit
class TestMonthlyClimatologyStd:
    def test_per_month_std(self) -> None:
        months = np.array([1, 1, 1, 1])
        values = np.array([2.0, 4.0, 4.0, 6.0])  # std (ddof=1) = sqrt(8/3)
        std = kernels.monthly_climatology_std(values, months)
        assert std[0] == pytest.approx(np.std(values, ddof=1))

    def test_single_observation_returns_zero(self) -> None:
        months = np.array([5])
        values = np.array([10.0])
        std = kernels.monthly_climatology_std(values, months)
        assert std[4] == pytest.approx(0.0)


@pytest.mark.unit
class TestSeasonalClimatology:
    def test_keys_are_all_four_seasons(self) -> None:
        seasons = np.array(["DJF", "MAM", "JJA", "SON"])
        values = np.array([1.0, 2.0, 3.0, 4.0])
        out = kernels.seasonal_climatology(values, seasons)
        assert set(out.keys()) == {"DJF", "MAM", "JJA", "SON"}
        assert out["DJF"] == pytest.approx(1.0)
        assert out["MAM"] == pytest.approx(2.0)

    def test_missing_season_is_nan(self) -> None:
        seasons = np.array(["DJF", "MAM"])
        values = np.array([1.0, 2.0])
        out = kernels.seasonal_climatology(values, seasons)
        assert np.isnan(out["JJA"])
        assert np.isnan(out["SON"])


@pytest.mark.unit
class TestAnomaly:
    def test_basic_subtraction(self) -> None:
        clim = np.array([10.0] * 12)
        values = np.array([12.0, 9.0, 11.0])
        months = np.array([1, 6, 12])
        a = kernels.anomaly(values, months, clim)
        assert np.allclose(a, [2.0, -1.0, 1.0])


@pytest.mark.unit
class TestZAnomaly:
    def test_standardization(self) -> None:
        clim_mean = np.full(12, 10.0)
        clim_std = np.full(12, 2.0)
        values = np.array([12.0, 8.0])
        months = np.array([1, 6])
        z = kernels.z_anomaly(values, months, clim_mean, clim_std)
        assert np.allclose(z, [1.0, -1.0])

    def test_zero_std_uses_floor(self) -> None:
        clim_mean = np.array([10.0])
        clim_std = np.array([0.0])
        z = kernels.z_anomaly(
            np.array([10.0001]), np.array([1]), clim_mean, clim_std, sigma_floor=1e-3,
        )
        # 0.0001 / 1e-3 = 0.1
        assert z[0] == pytest.approx(0.1, rel=1e-3)


@pytest.mark.unit
class TestEmpiricalPercentile:
    def test_monotonic_with_values(self) -> None:
        v = np.array([5.0, 1.0, 3.0, 4.0, 2.0])
        p = kernels.empirical_percentile(v)
        # Smallest -> 0.2; largest -> 1.0.
        assert p[1] == pytest.approx(0.2)  # value 1
        assert p[0] == pytest.approx(1.0)  # value 5
        assert p[4] == pytest.approx(0.4)  # value 2

    def test_ties_get_average_rank(self) -> None:
        v = np.array([1.0, 1.0, 2.0, 3.0])
        p = kernels.empirical_percentile(v)
        # Ranks: 1,1 -> avg 1.5; 2 -> 3; 3 -> 4. Percentiles /4.
        assert p[0] == pytest.approx(1.5 / 4)
        assert p[1] == pytest.approx(1.5 / 4)
        assert p[2] == pytest.approx(3 / 4)

    def test_nan_passes_through(self) -> None:
        v = np.array([1.0, np.nan, 3.0])
        p = kernels.empirical_percentile(v)
        assert np.isnan(p[1])
        assert p[0] == pytest.approx(0.5)
        assert p[2] == pytest.approx(1.0)


@pytest.mark.unit
class TestThresholdExceedance:
    def test_basic(self) -> None:
        v = np.array([1.0, 5.0, 2.0, 7.0])
        e = kernels.threshold_exceedance(v, 3.0)
        assert list(e) == [0, 1, 0, 1]

    def test_nan_maps_to_zero(self) -> None:
        v = np.array([1.0, np.nan, 5.0])
        e = kernels.threshold_exceedance(v, 3.0)
        assert list(e) == [0, 0, 1]


@pytest.mark.unit
class TestEventSegments:
    def test_simple_segmentation(self) -> None:
        e = np.array([0, 1, 1, 0, 0, 1, 0])
        ids = kernels.event_segments(e, gap_tolerance=0)
        assert list(ids) == [-1, 0, 0, -1, -1, 1, -1]

    def test_gap_tolerance_bridges_short_gap(self) -> None:
        e = np.array([1, 1, 0, 1, 1])
        ids = kernels.event_segments(e, gap_tolerance=1)
        assert list(ids) == [0, 0, 0, 0, 0]

    def test_gap_tolerance_does_not_bridge_long_gap(self) -> None:
        e = np.array([1, 1, 0, 0, 0, 1, 1])
        ids = kernels.event_segments(e, gap_tolerance=2)
        assert list(ids) == [0, 0, -1, -1, -1, 1, 1]

    def test_negative_tolerance_raises(self) -> None:
        with pytest.raises(ValueError, match="gap_tolerance"):
            kernels.event_segments(np.array([1, 0]), gap_tolerance=-1)

    def test_empty_input(self) -> None:
        ids = kernels.event_segments(np.array([], dtype=int), gap_tolerance=1)
        assert ids.size == 0


@pytest.mark.unit
class TestEventFeatures:
    def test_one_event(self) -> None:
        v = np.array([1.0, 5.0, 7.0, 4.0, 1.0])
        ids = np.array([-1, 0, 0, 0, -1])
        feats = kernels.event_features(v, ids)
        assert len(feats) == 1
        f = feats[0]
        assert f.event_id == 0
        assert f.start_idx == 1
        assert f.end_idx == 3
        assert f.duration == 3
        assert f.max_intensity == pytest.approx(7.0)
        assert f.cumulative_intensity == pytest.approx(16.0)

    def test_antecedent_state_window(self) -> None:
        v = np.array([2.0, 4.0, 10.0, 12.0])  # event at idx 2..3
        ids = np.array([-1, -1, 0, 0])
        feats = kernels.event_features(v, ids, antecedent_window=2)
        assert feats[0].antecedent_state == pytest.approx(3.0)  # mean of [2.0, 4.0]

    def test_no_events_returns_empty(self) -> None:
        v = np.array([1.0, 2.0])
        ids = np.array([-1, -1])
        assert kernels.event_features(v, ids) == []


@pytest.mark.unit
class TestRollingExceedanceCount:
    def test_window_count(self) -> None:
        e = np.array([0, 1, 1, 0, 1, 0, 0])
        out = kernels.rolling_exceedance_count(e, window=3)
        # trailing 3-day counts at each idx
        assert list(out) == [0, 1, 2, 2, 2, 1, 1]

    def test_window_one_equals_input(self) -> None:
        e = np.array([0, 1, 0, 1, 1])
        out = kernels.rolling_exceedance_count(e, window=1)
        assert list(out) == [0, 1, 0, 1, 1]

    def test_zero_window_raises(self) -> None:
        with pytest.raises(ValueError, match="window"):
            kernels.rolling_exceedance_count(np.array([0]), window=0)


@pytest.mark.unit
class TestReturnPeriodProxy:
    def test_largest_value_has_longest_rp(self) -> None:
        v = np.array([1.0, 2.0, 5.0, 3.0])
        rp = kernels.return_period_proxy(v, n_years=4.0)
        # rank-1 (5.0) -> RP = (4+1)/1 * 4/4 = 5.0
        # rank-2 (3.0) -> RP = (4+1)/2 * 1 = 2.5
        # rank-3 (2.0) -> RP = (4+1)/3 ~ 1.667
        # rank-4 (1.0) -> RP = (4+1)/4 = 1.25
        idx_max = np.argmax(v)
        assert rp[idx_max] == pytest.approx(5.0)
        assert rp[np.argmin(v)] == pytest.approx(1.25)

    def test_nan_passthrough(self) -> None:
        v = np.array([1.0, np.nan, 3.0])
        rp = kernels.return_period_proxy(v, n_years=3.0)
        assert np.isnan(rp[1])
        assert np.isfinite(rp[0])
        assert np.isfinite(rp[2])


# ---------------------------------------------------------------------------
# Dict-keyed derived-series API (added in Phase 4c)
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestMonthlyClimatologyDict:
    def test_dict_keys_are_one_to_twelve(self) -> None:
        v = np.array([10.0, 20.0, 30.0, 40.0])
        m = np.array([1, 2, 1, 3])
        out = kernels.monthly_climatology_dict(v, m)
        assert set(out.keys()) == set(range(1, 13))

    def test_present_month_means(self) -> None:
        v = np.array([10.0, 20.0, 30.0, 40.0])
        m = np.array([1, 2, 1, 3])
        out = kernels.monthly_climatology_dict(v, m)
        assert out[1] == pytest.approx(20.0)
        assert out[2] == pytest.approx(20.0)
        assert out[3] == pytest.approx(40.0)

    def test_missing_month_default_zero(self) -> None:
        v = np.array([10.0])
        m = np.array([1])
        out = kernels.monthly_climatology_dict(v, m)
        for month in (2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12):
            assert out[month] == 0.0

    def test_custom_default(self) -> None:
        out = kernels.monthly_climatology_dict(
            np.array([5.0]), np.array([6]), default=-99.0,
        )
        assert out[1] == -99.0
        assert out[6] == 5.0

    def test_nan_ignored(self) -> None:
        v = np.array([10.0, np.nan, 30.0])
        m = np.array([1, 1, 1])
        out = kernels.monthly_climatology_dict(v, m)
        assert out[1] == pytest.approx(20.0)


@pytest.mark.unit
class TestMonthlyClimatologyStdDict:
    def test_default_ddof_zero(self) -> None:
        """Legacy hazard convention: population std (ddof=0)."""
        v = np.array([10.0, 20.0, 30.0])
        m = np.array([1, 1, 1])
        out = kernels.monthly_climatology_std_dict(v, m)
        # Population std of [10, 20, 30] = sqrt(200/3) ~ 8.165
        assert out[1] == pytest.approx(np.std([10.0, 20.0, 30.0], ddof=0))

    def test_undersampled_month_returns_default(self) -> None:
        v = np.array([10.0])
        m = np.array([1])
        out = kernels.monthly_climatology_std_dict(v, m, min_obs=2)
        assert out[1] == 1.0  # default
        for month in range(2, 13):
            assert out[month] == 1.0

    def test_custom_min_obs_and_default(self) -> None:
        out = kernels.monthly_climatology_std_dict(
            np.array([5.0, 6.0]), np.array([1, 1]),
            min_obs=3, default=42.0,
        )
        assert out[1] == 42.0

    def test_ddof_one_matches_sample_std(self) -> None:
        v = np.array([10.0, 20.0, 30.0])
        m = np.array([1, 1, 1])
        out = kernels.monthly_climatology_std_dict(v, m, ddof=1)
        assert out[1] == pytest.approx(np.std(v, ddof=1))


@pytest.mark.unit
class TestAnomalyFromDict:
    def test_subtracts_month_mean(self) -> None:
        v = np.array([12.0, 25.0, 8.0])
        m = np.array([1, 2, 1])
        clim = {1: 10.0, 2: 20.0}
        out = kernels.anomaly_from_dict(v, m, clim)
        np.testing.assert_allclose(out, [2.0, 5.0, -2.0])

    def test_nan_preserved(self) -> None:
        v = np.array([12.0, np.nan, 8.0])
        m = np.array([1, 1, 1])
        clim = {1: 10.0}
        out = kernels.anomaly_from_dict(v, m, clim)
        assert np.isnan(out[1])
        assert out[0] == pytest.approx(2.0)

    def test_missing_month_default(self) -> None:
        v = np.array([5.0])
        m = np.array([7])  # month 7 not in clim dict
        out = kernels.anomaly_from_dict(v, m, {1: 10.0}, default_mean=3.0)
        assert out[0] == pytest.approx(2.0)


@pytest.mark.unit
class TestNormalizedAnomalyFromDict:
    def test_divides_by_month_std(self) -> None:
        a = np.array([2.0, 5.0])
        m = np.array([1, 2])
        std = {1: 1.0, 2: 2.5}
        out = kernels.normalized_anomaly_from_dict(a, m, std)
        np.testing.assert_allclose(out, [2.0, 2.0])

    def test_sigma_floor_prevents_div_by_zero(self) -> None:
        a = np.array([1.0])
        m = np.array([1])
        out = kernels.normalized_anomaly_from_dict(
            a, m, {1: 0.0}, sigma_floor=1e-6,
        )
        assert out[0] == pytest.approx(1e6)

    def test_nan_preserved(self) -> None:
        a = np.array([np.nan])
        m = np.array([1])
        out = kernels.normalized_anomaly_from_dict(a, m, {1: 1.0})
        assert np.isnan(out[0])


@pytest.mark.unit
class TestEmpiricalPercentileRank100:
    def test_range_zero_to_hundred(self) -> None:
        v = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        out = kernels.empirical_percentile_rank_100(v)
        assert out.min() >= 0.0
        assert out.max() <= 100.0
        assert out[-1] == pytest.approx(100.0)
        assert out[0] == pytest.approx(20.0)

    def test_nan_preserved(self) -> None:
        v = np.array([1.0, np.nan, 3.0])
        out = kernels.empirical_percentile_rank_100(v)
        assert np.isnan(out[1])
        assert out[0] == pytest.approx(50.0)
        assert out[2] == pytest.approx(100.0)

    def test_empty_input_returns_nan_array(self) -> None:
        v = np.full(5, np.nan)
        out = kernels.empirical_percentile_rank_100(v)
        assert np.isnan(out).all()


# ---------------------------------------------------------------------------
# Panel API
# ---------------------------------------------------------------------------
#
# The ``*_panel`` kernels compute the same quantities as their dict-keyed
# counterparts for a whole ``(n_cells, n_steps)`` panel at once. The
# contract is equivalence, so these tests assert the panel result against
# the dict API row by row rather than against hand-computed constants -
# the dict API already has its own value tests above.


def _months(n_steps: int = 24) -> np.ndarray:
    """Two calendar years, so every month has more than one sample."""
    return np.array([(i % 12) + 1 for i in range(n_steps)], dtype=np.int64)


def _values_panel() -> np.ndarray:
    """A 3x24 panel: a ramp, a NaN-riddled row, and a constant row."""
    rng = np.random.default_rng(404)
    ramp = np.arange(24, dtype=np.float64)
    noisy = rng.normal(10.0, 4.0, 24)
    noisy[[0, 5, 6, 17, 23]] = np.nan
    return np.vstack([ramp, noisy, np.full(24, 7.5)])


@pytest.mark.unit
class TestMonthlyClimatologyPanel:
    def test_matches_dict_api_bitwise(self) -> None:
        """Bitwise, not approximate - see the kernel's docstring.

        A vectorized ``block.mean(axis=1)`` would be ~30x faster and
        agree to ~1 ULP, but that difference tips ``round(x, 2)`` on a
        couple of percent of rows downstream, so the panel kernel is
        required to reduce exactly as the dict version does.
        """
        values, months = _values_panel(), _months()
        got = kernels.monthly_climatology_panel(values, months)
        assert got.shape == (3, 12)
        for i in range(values.shape[0]):
            expected = kernels.monthly_climatology_dict(values[i], months)
            for month in range(1, 13):
                assert got[i, month - 1] == expected[month]

    @pytest.mark.parametrize("n_steps", [12, 90, 365, 400])
    def test_bitwise_across_record_lengths(self, n_steps: int) -> None:
        """Record length changes NumPy's reduction blocking; stay exact."""
        rng = np.random.default_rng(31)
        months = np.array([(i % 12) + 1 for i in range(n_steps)], dtype=np.int64)
        values = rng.normal(5.0, 8.0, (6, n_steps))
        values[::3, ::7] = np.nan
        got = kernels.monthly_climatology_panel(values, months)
        for i in range(values.shape[0]):
            expected = kernels.monthly_climatology_dict(values[i], months)
            for month in range(1, 13):
                assert got[i, month - 1] == expected[month]

    def test_month_with_no_valid_samples_takes_default(self) -> None:
        """An all-NaN month falls back, matching the dict API's default."""
        months = np.array([1, 1, 2, 2], dtype=np.int64)
        values = np.array([[np.nan, np.nan, 3.0, 5.0]])
        got = kernels.monthly_climatology_panel(values, months, default=-99.0)
        assert got[0, 0] == pytest.approx(-99.0)   # January: no valid data
        assert got[0, 1] == pytest.approx(4.0)     # February: mean(3, 5)
        # Months absent from the record entirely also take the default.
        assert got[0, 6] == pytest.approx(-99.0)

    def test_cells_are_independent(self) -> None:
        values, months = _values_panel(), _months()
        order = [2, 0, 1]
        np.testing.assert_allclose(
            kernels.monthly_climatology_panel(values[order], months),
            kernels.monthly_climatology_panel(values, months)[order],
        )

    def test_one_row_panel_matches_1d_input(self) -> None:
        values, months = _values_panel(), _months()
        np.testing.assert_allclose(
            kernels.monthly_climatology_panel(values[1], months),
            kernels.monthly_climatology_panel(values[1][None, :], months),
        )

    def test_months_length_mismatch_raises(self) -> None:
        with pytest.raises(ValueError, match="months length"):
            kernels.monthly_climatology_panel(
                np.zeros((2, 5)), np.array([1, 2, 3]),
            )


@pytest.mark.unit
class TestMonthlyClimatologySeriesPanel:
    def test_broadcasts_each_cells_month_back_onto_time(self) -> None:
        months = np.array([3, 3, 7, 12], dtype=np.int64)
        clim = np.zeros((2, 12))
        clim[0, 2], clim[0, 6], clim[0, 11] = 1.0, 2.0, 3.0
        clim[1, 2], clim[1, 6], clim[1, 11] = -1.0, -2.0, -3.0
        got = kernels.monthly_climatology_series_panel(clim, months)
        assert got.shape == (2, 4)
        assert got[0].tolist() == [1.0, 1.0, 2.0, 3.0]
        assert got[1].tolist() == [-1.0, -1.0, -2.0, -3.0]


@pytest.mark.unit
class TestAnomalyFromPanel:
    def test_matches_dict_api_row_by_row(self) -> None:
        values, months = _values_panel(), _months()
        clim = kernels.monthly_climatology_panel(values, months)
        got = kernels.anomaly_from_panel(values, months, clim)
        assert got.shape == values.shape
        for i in range(values.shape[0]):
            expected = kernels.anomaly_from_dict(
                values[i], months,
                kernels.monthly_climatology_dict(values[i], months),
            )
            np.testing.assert_allclose(got[i], expected, equal_nan=True)

    def test_nan_inputs_stay_nan(self) -> None:
        months = np.array([1, 1, 2], dtype=np.int64)
        values = np.array([[np.nan, 4.0, 6.0]])
        clim = kernels.monthly_climatology_panel(values, months)
        got = kernels.anomaly_from_panel(values, months, clim)
        assert np.isnan(got[0, 0])
        assert got[0, 1] == pytest.approx(0.0)  # only January sample
        assert got[0, 2] == pytest.approx(0.0)  # only February sample


@pytest.mark.unit
class TestEmpiricalPercentileRank100Panel:
    def test_matches_1d_api_row_by_row(self) -> None:
        values = _values_panel()
        got = kernels.empirical_percentile_rank_100_panel(values)
        assert got.shape == values.shape
        for i in range(values.shape[0]):
            expected = kernels.empirical_percentile_rank_100(values[i])
            np.testing.assert_allclose(got[i], expected, equal_nan=True)

    def test_ties_all_take_the_run_end_rank(self) -> None:
        """The "right"-side convention: tied values share the top rank."""
        values = np.array([[1.0, 2.0, 2.0, 2.0, 3.0]])
        got = kernels.empirical_percentile_rank_100_panel(values)
        # Three 2.0s occupy sorted positions 1-3, so all rank 4/5.
        assert got[0].tolist() == pytest.approx([20.0, 80.0, 80.0, 80.0, 100.0])

    def test_constant_row_is_all_100(self) -> None:
        got = kernels.empirical_percentile_rank_100_panel(np.full((1, 6), 4.0))
        assert got[0].tolist() == pytest.approx([100.0] * 6)

    def test_nan_denominator_uses_valid_count_only(self) -> None:
        values = np.array([[1.0, np.nan, 2.0, np.nan]])
        got = kernels.empirical_percentile_rank_100_panel(values)
        assert np.isnan(got[0, 1]) and np.isnan(got[0, 3])
        # Two valid samples, so ranks are 1/2 and 2/2 - NaNs never count.
        assert got[0, 0] == pytest.approx(50.0)
        assert got[0, 2] == pytest.approx(100.0)

    def test_all_nan_row_stays_nan(self) -> None:
        got = kernels.empirical_percentile_rank_100_panel(np.full((1, 4), np.nan))
        assert np.all(np.isnan(got))

    def test_rows_do_not_pool_their_distributions(self) -> None:
        """Row 1's large values must not depress row 0's ranks."""
        values = np.array([[1.0, 2.0, 3.0], [100.0, 200.0, 300.0]])
        got = kernels.empirical_percentile_rank_100_panel(values)
        np.testing.assert_allclose(got[0], got[1])

    def test_empty_time_axis(self) -> None:
        got = kernels.empirical_percentile_rank_100_panel(np.zeros((2, 0)))
        assert got.shape == (2, 0)


@pytest.mark.unit
class TestMonthlyClimatologyStdPanel:
    def test_matches_dict_api_bitwise(self) -> None:
        values, months = _values_panel(), _months()
        got = kernels.monthly_climatology_std_panel(values, months)
        assert got.shape == (3, 12)
        for i in range(values.shape[0]):
            expected = kernels.monthly_climatology_std_dict(values[i], months)
            for month in range(1, 13):
                assert got[i, month - 1] == expected[month]

    def test_min_obs_falls_back_to_default(self) -> None:
        """A month with one sample is not enough for a std."""
        months = np.array([1, 2, 2, 2], dtype=np.int64)
        values = np.array([[5.0, 1.0, 3.0, 5.0]])
        got = kernels.monthly_climatology_std_panel(values, months, default=-7.0)
        assert got[0, 0] == pytest.approx(-7.0)          # January: 1 sample
        assert got[0, 1] == pytest.approx(np.std([1.0, 3.0, 5.0]))
        assert got[0, 6] == pytest.approx(-7.0)          # July: absent

    def test_ddof_is_honoured(self) -> None:
        months = np.array([1, 1, 1, 1], dtype=np.int64)
        values = np.array([[1.0, 2.0, 3.0, 4.0]])
        pop = kernels.monthly_climatology_std_panel(values, months, ddof=0)
        sample = kernels.monthly_climatology_std_panel(values, months, ddof=1)
        assert pop[0, 0] == pytest.approx(np.std([1.0, 2.0, 3.0, 4.0]))
        assert sample[0, 0] == pytest.approx(np.std([1.0, 2.0, 3.0, 4.0], ddof=1))

    def test_nans_are_excluded_from_the_sample(self) -> None:
        months = np.array([1, 1, 1, 1], dtype=np.int64)
        values = np.array([[1.0, np.nan, 3.0, 5.0]])
        got = kernels.monthly_climatology_std_panel(values, months)
        assert got[0, 0] == kernels.monthly_climatology_std_dict(
            values[0], months,
        )[1]

    def test_months_length_mismatch_raises(self) -> None:
        with pytest.raises(ValueError, match="months length"):
            kernels.monthly_climatology_std_panel(
                np.zeros((2, 5)), np.array([1, 2, 3]),
            )


@pytest.mark.unit
class TestNormalizedAnomalyFromPanel:
    def test_matches_dict_api_row_by_row(self) -> None:
        values, months = _values_panel(), _months()
        clim = kernels.monthly_climatology_panel(values, months)
        std = kernels.monthly_climatology_std_panel(values, months)
        anom = kernels.anomaly_from_panel(values, months, clim)
        got = kernels.normalized_anomaly_from_panel(anom, months, std)
        for i in range(values.shape[0]):
            dm = kernels.monthly_climatology_dict(values[i], months)
            ds = kernels.monthly_climatology_std_dict(values[i], months)
            expected = kernels.normalized_anomaly_from_dict(
                kernels.anomaly_from_dict(values[i], months, dm), months, ds,
            )
            np.testing.assert_array_equal(got[i], expected)

    def test_sigma_floor_prevents_blowup(self) -> None:
        months = np.array([1, 1], dtype=np.int64)
        anom = np.array([[1.0, -1.0]])
        std = np.zeros((1, 12))
        got = kernels.normalized_anomaly_from_panel(
            anom, months, std, sigma_floor=0.5,
        )
        assert got[0].tolist() == pytest.approx([2.0, -2.0])

    def test_nan_anomalies_stay_nan(self) -> None:
        months = np.array([1, 1], dtype=np.int64)
        got = kernels.normalized_anomaly_from_panel(
            np.array([[np.nan, 2.0]]), months, np.ones((1, 12)),
        )
        assert np.isnan(got[0, 0]) and got[0, 1] == pytest.approx(2.0)
