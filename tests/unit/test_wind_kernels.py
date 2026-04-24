"""Tests for wind hazard model computation kernels.

Every kernel function is tested against explicit expected values derived
from the model equations.
"""

from __future__ import annotations

import numpy as np
import pytest

from hazard_platform.hazards.wind import kernels


class TestValidation:
    """Section 2 — Data quality and validation."""

    def test_negative_speed_becomes_nan(self):
        v = np.array([5.0, -1.0, 10.0])
        clean, cov = kernels.validate_wind_speed(v)
        assert np.isnan(clean[1])
        assert cov[0] is np.True_
        assert cov[1] is np.False_

    def test_anomalous_speed_flagged(self):
        v = np.array([5.0, 150.0, 10.0])
        clean, cov = kernels.validate_wind_speed(v, v_max=100.0)
        assert cov[1] is np.False_  # flagged as anomaly

    def test_direction_normalization(self):
        theta = np.array([0.0, 360.0, -90.0, 450.0, np.nan])
        result = kernels.validate_wind_direction(theta)
        assert result[0] == 0.0
        assert result[1] == 0.0     # 360 % 360 = 0
        assert result[2] == 270.0   # -90 % 360 = 270
        assert result[3] == 90.0    # 450 % 360 = 90
        assert np.isnan(result[4])

    def test_clip_outliers(self):
        v = np.array([1.0, 2.0, 3.0, 4.0, 100.0])
        clipped = kernels.clip_outliers(v, p_low=10, p_high=90)
        assert clipped[-1] < 100.0  # extreme value clipped

    def test_direction_to_radians(self):
        # North (0°) → 270° mathematical → 3π/2 rad
        theta = np.array([0.0, 90.0, 180.0, 270.0])
        rad = kernels.direction_to_radians(theta)
        np.testing.assert_almost_equal(rad[0], np.radians(270), decimal=5)
        np.testing.assert_almost_equal(rad[1], np.radians(180), decimal=5)
        np.testing.assert_almost_equal(rad[2], np.radians(90), decimal=5)
        np.testing.assert_almost_equal(rad[3], np.radians(0), decimal=5)

    def test_direction_to_radians_in_range(self):
        theta = np.random.uniform(0, 360, 100)
        rad = kernels.direction_to_radians(theta)
        assert (rad >= 0).all()
        assert (rad < 2 * np.pi).all()


class TestTerrainAdjustment:
    """Section 3 — Terrain + roughness adjustment."""

    def test_roughness_factor_formula(self):
        z0 = np.array([0.001, 0.1, 1.0])
        f_r = kernels.roughness_factor(z0, z_ref=10.0, beta=0.15)
        # f_r = (10/z0)^0.15
        expected_0 = (10.0 / 0.001) ** 0.15
        np.testing.assert_almost_equal(f_r[0], expected_0, decimal=3)

    def test_roughness_higher_z0_lower_factor(self):
        z0 = np.array([0.01, 0.1, 1.0, 2.0])
        f_r = kernels.roughness_factor(z0, z_ref=10.0, beta=0.15)
        # Higher roughness → lower wind amplification
        for i in range(len(f_r) - 1):
            assert f_r[i] > f_r[i + 1]

    def test_z0_clipping(self):
        z0 = np.array([0.00001, 10.0])
        f_r = kernels.roughness_factor(z0, z_ref=10.0, beta=0.15, z0_min=0.0001, z0_max=2.0)
        # Values should be clipped before computation
        expected_min = (10.0 / 0.0001) ** 0.15
        expected_max = (10.0 / 2.0) ** 0.15
        np.testing.assert_almost_equal(f_r[0], expected_min, decimal=3)
        np.testing.assert_almost_equal(f_r[1], expected_max, decimal=3)

    def test_slope_factor_formula(self):
        slope = np.array([0.0, 0.1, 0.5, 1.0])
        f_s = kernels.slope_factor(slope, gamma=0.5)
        np.testing.assert_almost_equal(f_s[0], 1.0)
        np.testing.assert_almost_equal(f_s[1], 1.05)
        np.testing.assert_almost_equal(f_s[2], 1.25)

    def test_slope_factor_clipping(self):
        slope = np.array([5.0])  # very steep
        f_s = kernels.slope_factor(slope, gamma=0.5, f_s_max=2.0)
        assert f_s[0] == 2.0

    def test_exposure_factor_bounds(self):
        f_r = np.array([0.1, 5.0])
        f_s = np.array([1.0, 1.0])
        f_e = kernels.exposure_factor(f_r, f_s, f_e_min=0.5, f_e_max=3.0)
        assert f_e[0] == 0.5  # clipped up
        assert f_e[1] == 3.0  # clipped down

    def test_terrain_adjusted_speed(self):
        v = np.array([10.0, 20.0])
        f_e = np.array([1.5, 1.5])
        v1 = kernels.terrain_adjusted_speed(v, f_e)
        np.testing.assert_array_equal(v1, [15.0, 30.0])


class TestCoastalAmplification:
    """Section 4 — Coastal amplification."""

    def test_marine_exposure_at_zero_distance(self):
        d = np.array([0.0])
        m = kernels.marine_exposure(d, lambda_decay=0.1)
        np.testing.assert_almost_equal(m[0], 1.0)

    def test_marine_exposure_decays(self):
        d = np.array([0.0, 100.0, 1000.0, 10000.0])
        m = kernels.marine_exposure(d, lambda_decay=0.001)
        for i in range(len(m) - 1):
            assert m[i] > m[i + 1]

    def test_coastal_amplification_formula(self):
        m = np.array([1.0, 0.5, 0.0])
        f_c = kernels.coastal_amplification(m, alpha=0.3)
        np.testing.assert_almost_equal(f_c[0], 1.3)
        np.testing.assert_almost_equal(f_c[1], 1.15)
        np.testing.assert_almost_equal(f_c[2], 1.0)

    def test_coastal_amplification_clipping(self):
        m = np.array([10.0])  # extreme
        f_c = kernels.coastal_amplification(m, alpha=0.3, f_c_max=1.5)
        assert f_c[0] == 1.5


class TestGustModel:
    """Section 5 — Gust model."""

    def test_gust_speed_formula(self):
        v2 = np.array([10.0])
        g = np.array([1.5])
        v_g = kernels.gust_speed(v2, g)
        np.testing.assert_almost_equal(v_g[0], 15.0)

    def test_gust_factor_clipping(self):
        v2 = np.array([10.0])
        g = np.array([0.5])  # too low
        v_g = kernels.gust_speed(v2, g, g_min=1.1, g_max=2.0)
        np.testing.assert_almost_equal(v_g[0], 11.0)  # 1.1 * 10


class TestDynamicPressure:
    """Section 6 — Dynamic pressure."""

    def test_dynamic_pressure_formula(self):
        v_g = np.array([10.0, 20.0])
        q = kernels.dynamic_pressure(v_g, rho=1.225)
        np.testing.assert_almost_equal(q[0], 0.5 * 1.225 * 100, decimal=2)
        np.testing.assert_almost_equal(q[1], 0.5 * 1.225 * 400, decimal=2)

    def test_zero_speed_zero_pressure(self):
        v_g = np.array([0.0])
        q = kernels.dynamic_pressure(v_g)
        assert q[0] == 0.0


class TestVectorDecomposition:
    """Section 7 — Vector decomposition."""

    def test_eastward_wind(self):
        v_g = np.array([10.0])
        theta = np.array([0.0])  # pointing east
        u, v = kernels.vector_components(v_g, theta)
        np.testing.assert_almost_equal(u[0], 10.0, decimal=3)
        np.testing.assert_almost_equal(v[0], 0.0, decimal=3)

    def test_northward_wind(self):
        v_g = np.array([10.0])
        theta = np.array([np.pi / 2])  # pointing north
        u, v = kernels.vector_components(v_g, theta)
        np.testing.assert_almost_equal(u[0], 0.0, decimal=3)
        np.testing.assert_almost_equal(v[0], 10.0, decimal=3)


class TestTemporalOperators:
    """Section 8 — Temporal operators."""

    def test_rolling_mean(self):
        q = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        result = kernels.rolling_mean(q, window=3)
        np.testing.assert_almost_equal(result[2], 2.0)  # mean(1,2,3)
        np.testing.assert_almost_equal(result[4], 4.0)  # mean(3,4,5)
        assert np.isnan(result[0])  # incomplete window

    def test_rolling_max(self):
        q = np.array([1.0, 5.0, 3.0, 4.0, 2.0])
        result = kernels.rolling_max(q, window=3)
        np.testing.assert_almost_equal(result[2], 5.0)  # max(1,5,3)
        np.testing.assert_almost_equal(result[4], 4.0)  # max(3,4,2)

    def test_rolling_variance(self):
        q = np.array([2.0, 2.0, 2.0])
        result = kernels.rolling_variance(q, window=3)
        np.testing.assert_almost_equal(result[2], 0.0)  # constant = 0 var

    def test_cumulative_exposure(self):
        q = np.array([1.0, 2.0, 3.0])
        result = kernels.cumulative_exposure(q)
        np.testing.assert_array_equal(result, [1.0, 3.0, 6.0])

    def test_windowed_cumulative(self):
        q = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        result = kernels.windowed_cumulative(q, window=3)
        np.testing.assert_almost_equal(result[2], 6.0)   # 1+2+3
        np.testing.assert_almost_equal(result[4], 12.0)  # 3+4+5


class TestExtremeEvents:
    """Section 9 — Extreme event detection."""

    def test_extreme_indicator(self):
        v_g = np.array([20.0, 30.0, 10.0, 40.0])
        i = kernels.extreme_indicator(v_g, threshold=25.0)
        np.testing.assert_array_equal(i, [False, True, False, True])

    def test_rolling_exceedance_count(self):
        indicator = np.array([False, True, True, False, True])
        result = kernels.rolling_exceedance_count(indicator, window=3)
        np.testing.assert_almost_equal(result[2], 2.0)  # 0+1+1
        np.testing.assert_almost_equal(result[4], 2.0)  # 1+0+1


class TestVariability:
    """Section 10 — Variability and persistence."""

    def test_constant_direction_persistence(self):
        theta = np.full(10, np.pi / 4)
        p = kernels.directional_persistence(theta, window=5)
        # Constant direction → cos(0) = 1 for all offsets
        np.testing.assert_almost_equal(p[9], 1.0, decimal=3)

    def test_opposing_direction_low_persistence(self):
        theta = np.array([0.0, np.pi, 0.0, np.pi, 0.0, np.pi, 0.0, np.pi])
        p = kernels.directional_persistence(theta, window=4)
        # Alternating 0/π → cos(0-π)=-1, cos(0-0)=1 → mixed
        assert p[7] < 0.5


class TestClimatology:
    """Section 12 — Climatology."""

    def test_monthly_climatology(self):
        q = np.array([10.0, 20.0, 30.0, 40.0])
        months = np.array([1, 1, 2, 2], dtype=np.int32)
        clim = kernels.monthly_climatology(q, months)
        np.testing.assert_almost_equal(clim[1], 15.0)
        np.testing.assert_almost_equal(clim[2], 35.0)

    def test_empirical_percentile_rank(self):
        q = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        pct = kernels.empirical_percentile_rank(q)
        assert pct[0] < pct[-1]
        assert pct[-1] == 100.0  # max value = 100th percentile


class TestAnomaly:
    """Section 13 — Anomaly."""

    def test_anomaly_formula(self):
        q = np.array([15.0, 25.0])
        months = np.array([1, 1], dtype=np.int32)
        clim_mean = {1: 20.0}
        a = kernels.anomaly(q, months, clim_mean)
        np.testing.assert_almost_equal(a[0], -5.0)
        np.testing.assert_almost_equal(a[1], 5.0)

    def test_normalized_anomaly(self):
        a = np.array([-5.0, 5.0])
        months = np.array([1, 1], dtype=np.int32)
        clim_std = {1: 5.0}
        a_norm = kernels.normalized_anomaly(a, months, clim_std)
        np.testing.assert_almost_equal(a_norm[0], -1.0)
        np.testing.assert_almost_equal(a_norm[1], 1.0)


class TestNormalization:
    """Section 14 — Normalization."""

    def test_min_max(self):
        x = np.array([0.0, 5.0, 10.0])
        n = kernels.min_max_normalize(x)
        np.testing.assert_array_almost_equal(n, [0.0, 0.5, 1.0])

    def test_z_score(self):
        x = np.array([2.0, 4.0, 6.0])
        z = kernels.z_score_normalize(x)
        np.testing.assert_almost_equal(np.mean(z[~np.isnan(z)]), 0.0, decimal=5)


class TestFatigue:
    """Section 15 — Fatigue functional."""

    def test_fatigue_formula(self):
        q = np.array([2.0, 3.0])
        d = kernels.fatigue_damage(q, kappa=2.0)
        # D[0] = 2^2 = 4, D[1] = 4 + 3^2 = 13
        np.testing.assert_almost_equal(d[0], 4.0)
        np.testing.assert_almost_equal(d[1], 13.0)


class TestHazardIndex:
    """Section 16 — Hazard index."""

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
        q_n = np.random.uniform(0, 1, n)
        e_n = np.random.uniform(0, 1, n)
        v_n = np.random.uniform(0, 1, n)
        w_n = np.random.uniform(0, 1, n)
        d_n = np.random.uniform(0, 1, n)
        h = kernels.hazard_index(q_n, e_n, v_n, w_n, d_n)
        assert (h > 0).all()
        assert (h < 1).all()

    def test_hazard_index_weights(self):
        ones = np.array([1.0])
        zeros = np.array([0.0])
        h_high = kernels.hazard_index(ones, ones, ones, ones, ones)
        h_low = kernels.hazard_index(zeros, zeros, zeros, zeros, zeros)
        assert h_high[0] > h_low[0]
