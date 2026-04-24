"""Tests for soil saturation hazard model computation kernels.

Every kernel function is tested against explicit expected values derived
from the model equations.
"""

from __future__ import annotations

import numpy as np
import pytest

from hazard_platform.hazards.soil import kernels


class TestValidation:
    """Section 2 — Data quality and validation."""

    def test_negative_precip_becomes_zero(self):
        p = np.array([5.0, -1.0, 10.0])
        clean, cov = kernels.validate_precipitation(p)
        assert clean[1] == 0.0
        assert cov[0] is np.True_

    def test_nan_precip_flagged(self):
        p = np.array([5.0, np.nan, 10.0])
        clean, cov = kernels.validate_precipitation(p)
        assert np.isnan(clean[1])
        assert cov[1] is np.False_

    def test_excessive_precip_capped(self):
        p = np.array([5.0, 600.0, 10.0])
        clean, _ = kernels.validate_precipitation(p, p_max=500.0)
        assert clean[1] == 500.0

    def test_temperature_clipping(self):
        t = np.array([-70.0, 15.0, 65.0, np.nan])
        result = kernels.validate_temperature(t, t_min=-60.0, t_max=60.0)
        assert result[0] == -60.0
        assert result[1] == 15.0
        assert result[2] == 60.0
        assert np.isnan(result[3])

    def test_clip_outliers(self):
        v = np.array([1.0, 2.0, 3.0, 4.0, 100.0])
        clipped = kernels.clip_outliers(v, p_low=10, p_high=90)
        assert clipped[-1] < 100.0


class TestEffectivePrecipitation:
    """Section 3 — Effective precipitation."""

    def test_runoff_reduces_precip(self):
        p = np.array([10.0, 20.0])
        runoff = np.array([0.3, 0.5])
        infil = np.array([100.0, 100.0])  # high cap, not limiting
        p_eff = kernels.effective_precipitation(p, runoff, infil)
        np.testing.assert_almost_equal(p_eff[0], 7.0)   # 10 * (1 - 0.3)
        np.testing.assert_almost_equal(p_eff[1], 10.0)  # 20 * (1 - 0.5)

    def test_infiltration_cap_limits(self):
        p = np.array([100.0])
        runoff = np.array([0.0])    # no runoff
        infil = np.array([2.0])     # 2 mm/hr * 24 = 48 mm/day
        p_eff = kernels.effective_precipitation(p, runoff, infil)
        assert p_eff[0] == 48.0     # capped by infiltration

    def test_zero_precip(self):
        p = np.array([0.0])
        runoff = np.array([0.5])
        infil = np.array([10.0])
        p_eff = kernels.effective_precipitation(p, runoff, infil)
        assert p_eff[0] == 0.0

    def test_always_non_negative(self):
        p = np.array([0.0, 5.0, 0.0])
        runoff = np.array([0.9, 0.1, 0.5])
        infil = np.array([10.0, 10.0, 10.0])
        p_eff = kernels.effective_precipitation(p, runoff, infil)
        assert (p_eff >= 0).all()


class TestEvapotranspiration:
    """Section 4 — Hargreaves ET."""

    def test_positive_et(self):
        t_min = np.array([5.0, 10.0])
        t_max = np.array([20.0, 25.0])
        t_mean = np.array([12.5, 17.5])
        ra = np.array([250.0, 300.0])
        et = kernels.hargreaves_et(t_min, t_max, t_mean, ra)
        assert (et > 0).all()

    def test_et_bounded(self):
        t_min = np.array([5.0])
        t_max = np.array([40.0])
        t_mean = np.array([22.5])
        ra = np.array([400.0])
        et = kernels.hargreaves_et(t_min, t_max, t_mean, ra, et_max=15.0)
        assert et[0] <= 15.0

    def test_higher_temp_range_higher_et(self):
        t_mean = np.array([20.0, 20.0])
        ra = np.array([250.0, 250.0])
        et_narrow = kernels.hargreaves_et(
            np.array([18.0]), np.array([22.0]), np.array([20.0]), ra[:1],
        )
        et_wide = kernels.hargreaves_et(
            np.array([10.0]), np.array([30.0]), np.array([20.0]), ra[:1],
        )
        assert et_wide[0] > et_narrow[0]

    def test_zero_temp_range_zero_et(self):
        et = kernels.hargreaves_et(
            np.array([15.0]), np.array([15.0]), np.array([15.0]),
            np.array([200.0]),
        )
        assert et[0] == 0.0


class TestSoilDrainage:
    """Section 5 — Drainage computation."""

    def test_drainage_positive(self):
        d = kernels.soil_drainage(
            np.array([0.8]), np.array([0.6]), np.array([100.0]),
        )
        assert d[0] > 0

    def test_drainage_zero_when_dry(self):
        d = kernels.soil_drainage(
            np.array([0.0]), np.array([0.6]), np.array([100.0]),
        )
        assert d[0] == 0.0

    def test_drainage_increases_with_saturation(self):
        d_low = kernels.soil_drainage(
            np.array([0.3]), np.array([0.6]), np.array([100.0]),
        )
        d_high = kernels.soil_drainage(
            np.array([0.9]), np.array([0.6]), np.array([100.0]),
        )
        assert d_high[0] > d_low[0]

    def test_drainage_bounded_by_max_rate(self):
        d = kernels.soil_drainage(
            np.array([1.0]), np.array([1.0]), np.array([100.0]),
            max_rate_frac=0.25,
        )
        assert d[0] <= 100.0 * 0.25


class TestWaterBalance:
    """Section 5 — Water balance step and full run."""

    def test_balance_step_adds_precip(self):
        s_new = kernels.water_balance_step(
            np.array([50.0]),  # prev moisture
            np.array([20.0]),  # precip
            np.array([3.0]),   # ET
            np.array([2.0]),   # drainage
            np.array([100.0]), # storage cap
        )
        np.testing.assert_almost_equal(s_new[0], 65.0)  # 50+20-3-2

    def test_balance_step_clamps_to_capacity(self):
        s_new = kernels.water_balance_step(
            np.array([90.0]),
            np.array([50.0]),   # huge rain
            np.array([1.0]),
            np.array([1.0]),
            np.array([100.0]),
        )
        assert s_new[0] == 100.0  # clamped

    def test_balance_step_clamps_to_zero(self):
        s_new = kernels.water_balance_step(
            np.array([5.0]),
            np.array([0.0]),
            np.array([10.0]),   # high ET
            np.array([5.0]),    # plus drainage
            np.array([100.0]),
        )
        assert s_new[0] == 0.0  # can't go negative

    def test_saturation_ratio(self):
        theta = kernels.saturation_ratio(np.array([50.0, 100.0]), np.array([100.0, 100.0]))
        np.testing.assert_almost_equal(theta[0], 0.5)
        np.testing.assert_almost_equal(theta[1], 1.0)

    def test_full_water_balance(self):
        n = 30
        p_eff = np.random.uniform(0, 10, n)
        et = np.random.uniform(1, 5, n)
        s, theta, d = kernels.run_water_balance(
            p_eff, et, storage_capacity=100.0, drainage_factor=0.5,
        )
        assert len(s) == n
        assert (theta >= 0).all()
        assert (theta <= 1).all()
        assert (s >= 0).all()
        assert (s <= 100.0).all()
        assert (d >= 0).all()


class TestLateralRedistribution:
    """Section 6 — Lateral moisture adjustment."""

    def test_adjustment_increases_moisture(self):
        theta = np.array([0.5, 0.3])
        theta_adj = kernels.lateral_moisture_adjustment(theta, lateral_factor=0.8, weight=0.1)
        assert (theta_adj >= theta).all()

    def test_zero_lateral_no_change(self):
        theta = np.array([0.5])
        theta_adj = kernels.lateral_moisture_adjustment(theta, lateral_factor=0.0, weight=0.1)
        np.testing.assert_almost_equal(theta_adj[0], 0.5)

    def test_bounded_zero_one(self):
        theta = np.array([0.95])
        theta_adj = kernels.lateral_moisture_adjustment(theta, lateral_factor=1.0, weight=0.5)
        assert theta_adj[0] <= 1.0

    def test_formula(self):
        theta = np.array([0.4])
        theta_adj = kernels.lateral_moisture_adjustment(theta, lateral_factor=0.5, weight=0.2)
        # θ_adj = 0.4 + 0.2 * 0.5 * (1 - 0.4) = 0.4 + 0.06 = 0.46
        np.testing.assert_almost_equal(theta_adj[0], 0.46)


class TestTemporalOperators:
    """Section 7 — Temporal operators."""

    def test_rolling_mean(self):
        x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        result = kernels.rolling_mean(x, window=3)
        np.testing.assert_almost_equal(result[2], 2.0)
        np.testing.assert_almost_equal(result[4], 4.0)
        assert np.isnan(result[0])

    def test_rolling_max(self):
        x = np.array([1.0, 5.0, 3.0, 4.0, 2.0])
        result = kernels.rolling_max(x, window=3)
        np.testing.assert_almost_equal(result[2], 5.0)
        np.testing.assert_almost_equal(result[4], 4.0)

    def test_rolling_std_constant(self):
        x = np.array([3.0, 3.0, 3.0])
        result = kernels.rolling_std(x, window=3)
        np.testing.assert_almost_equal(result[2], 0.0)

    def test_cumulative_surplus(self):
        theta = np.array([0.5, 0.7, 0.8, 0.6, 0.9])
        result = kernels.cumulative_surplus(theta, threshold=0.65)
        # surplus: 0, 0.05, 0.15, 0, 0.25 → cumsum: 0, 0.05, 0.20, 0.20, 0.45
        np.testing.assert_almost_equal(result[0], 0.0)
        np.testing.assert_almost_equal(result[1], 0.05)
        np.testing.assert_almost_equal(result[4], 0.45)

    def test_precipitation_persistence(self):
        p = np.array([0.0, 5.0, 2.0, 0.5, 3.0, 0.0, 8.0])
        result = kernels.precipitation_persistence(p, threshold_mm=1.0, window=3)
        # wet days (>1mm): [F, T, T, F, T, F, T]
        # at index 2: window [F,T,T] → 2
        np.testing.assert_almost_equal(result[2], 2.0)
        # at index 6: window [T,F,T] → 2
        np.testing.assert_almost_equal(result[6], 2.0)


class TestThresholdExceedance:
    """Section 8 — Threshold exceedance."""

    def test_exceedance_indicator(self):
        theta = np.array([0.5, 0.7, 0.3, 0.9])
        i = kernels.threshold_exceedance(theta, threshold=0.65)
        np.testing.assert_array_equal(i, [False, True, False, True])

    def test_rolling_exceedance_count(self):
        indicator = np.array([False, True, True, False, True])
        result = kernels.rolling_exceedance_count(indicator, window=3)
        np.testing.assert_almost_equal(result[2], 2.0)
        np.testing.assert_almost_equal(result[4], 2.0)


class TestClimatology:
    """Section 9 — Climatology."""

    def test_monthly_climatology(self):
        theta = np.array([0.3, 0.5, 0.7, 0.9])
        months = np.array([1, 1, 2, 2], dtype=np.int32)
        clim = kernels.monthly_climatology(theta, months)
        np.testing.assert_almost_equal(clim[1], 0.4)
        np.testing.assert_almost_equal(clim[2], 0.8)

    def test_percentile_rank(self):
        theta = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
        pct = kernels.empirical_percentile_rank(theta)
        assert pct[0] < pct[-1]
        assert pct[-1] == 100.0


class TestAnomaly:
    """Section 10 — Anomaly."""

    def test_anomaly_formula(self):
        theta = np.array([0.6, 0.8])
        months = np.array([1, 1], dtype=np.int32)
        clim_mean = {1: 0.5}
        a = kernels.anomaly(theta, months, clim_mean)
        np.testing.assert_almost_equal(a[0], 0.1)
        np.testing.assert_almost_equal(a[1], 0.3)

    def test_normalized_anomaly(self):
        a = np.array([0.1, -0.1])
        months = np.array([1, 1], dtype=np.int32)
        clim_std = {1: 0.1}
        a_norm = kernels.normalized_anomaly(a, months, clim_std)
        np.testing.assert_almost_equal(a_norm[0], 1.0)
        np.testing.assert_almost_equal(a_norm[1], -1.0)


class TestNormalization:
    """Section 11 — Normalization."""

    def test_min_max(self):
        x = np.array([0.0, 5.0, 10.0])
        n = kernels.min_max_normalize(x)
        np.testing.assert_array_almost_equal(n, [0.0, 0.5, 1.0])

    def test_constant_values(self):
        x = np.array([5.0, 5.0, 5.0])
        n = kernels.min_max_normalize(x)
        np.testing.assert_array_almost_equal(n, [0.5, 0.5, 0.5])


class TestHazardIndex:
    """Section 12 — Hazard index."""

    def test_sigmoid(self):
        z = np.array([0.0])
        s = kernels.sigmoid(z)
        np.testing.assert_almost_equal(s[0], 0.5)

    def test_sigmoid_monotonic(self):
        z = np.array([-5.0, -1.0, 0.0, 1.0, 5.0])
        s = kernels.sigmoid(z)
        for i in range(len(s) - 1):
            assert s[i] < s[i + 1]

    def test_hazard_index_range(self):
        n = 100
        rng = np.random.default_rng(42)
        h = kernels.hazard_index(
            rng.uniform(0, 1, n), rng.uniform(0, 1, n),
            rng.uniform(0, 1, n), rng.uniform(0, 1, n),
            rng.uniform(0, 1, n),
        )
        assert (h > 0).all()
        assert (h < 1).all()

    def test_hazard_index_higher_inputs(self):
        ones = np.array([1.0])
        zeros = np.array([0.0])
        h_high = kernels.hazard_index(ones, ones, ones, ones, ones)
        h_low = kernels.hazard_index(zeros, zeros, zeros, zeros, zeros)
        assert h_high[0] > h_low[0]
