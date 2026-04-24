"""Tests for thermal stress hazard model kernels."""

from __future__ import annotations

import numpy as np
import pytest

from hazard_platform.hazards.thermal import kernels


class TestValidation:
    def test_temperature_clipped(self):
        t = np.array([-70.0, 20.0, 70.0])
        r = kernels.validate_temperature(t)
        assert r[0] == -60.0
        assert r[2] == 60.0

    def test_radiation_nonneg(self):
        r = np.array([-10.0, 200.0, 600.0])
        result = kernels.validate_radiation(r)
        assert result[0] == 0.0
        assert result[2] == 500.0


class TestCoreDerived:
    def test_mean_temperature(self):
        t_min = np.array([0.0, 10.0])
        t_max = np.array([10.0, 30.0])
        result = kernels.mean_temperature(t_min, t_max)
        np.testing.assert_allclose(result, [5.0, 20.0])

    def test_diurnal_range_nonneg(self):
        t_min = np.array([5.0, 15.0])
        t_max = np.array([20.0, 25.0])
        result = kernels.diurnal_range(t_min, t_max)
        assert np.all(result >= 0)
        np.testing.assert_allclose(result, [15.0, 10.0])

    def test_diurnal_range_clipped(self):
        result = kernels.diurnal_range(np.array([-10.0]), np.array([50.0]), clip_max=40.0)
        assert result[0] == 40.0


class TestDegreeDays:
    def test_hdd(self):
        t_mean = np.array([5.0, 18.3, 25.0])
        result = kernels.heating_degree_days(t_mean, 18.3)
        np.testing.assert_allclose(result, [13.3, 0.0, 0.0])

    def test_cdd(self):
        t_mean = np.array([5.0, 18.3, 30.0])
        result = kernels.cooling_degree_days(t_mean, 18.3)
        np.testing.assert_allclose(result, [0.0, 0.0, 11.7])

    def test_nonneg(self):
        t = np.linspace(-20, 40, 50)
        assert np.all(kernels.heating_degree_days(t) >= 0)
        assert np.all(kernels.cooling_degree_days(t) >= 0)


class TestThresholds:
    def test_hot_day(self):
        t_max = np.array([25.0, 33.0, 40.0])
        result = kernels.hot_day_indicator(t_max, 32.2)
        assert not result[0]
        assert result[1]
        assert result[2]

    def test_freeze(self):
        t_min = np.array([5.0, -1.0, -10.0])
        result = kernels.freeze_indicator(t_min, 0.0)
        assert not result[0]
        assert result[1]
        assert result[2]

    def test_extreme_hot(self):
        assert not kernels.extreme_hot_indicator(np.array([35.0]))[0]
        assert kernels.extreme_hot_indicator(np.array([40.0]))[0]

    def test_hard_freeze(self):
        assert not kernels.hard_freeze_indicator(np.array([-5.0]))[0]
        assert kernels.hard_freeze_indicator(np.array([-10.0]))[0]


class TestSolarLoading:
    def test_bounded(self):
        rad = np.array([100.0, 200.0, 300.0])
        t = np.array([5.0, 20.0, 35.0])
        vpd = np.array([0.5, 2.0, 4.0])
        result = kernels.solar_thermal_loading(rad, t, vpd)
        assert np.all(result >= 0)
        assert np.all(result <= 1)


class TestThermalCycle:
    def test_freeze_thaw(self):
        t_min = np.array([-2.0, 5.0, -10.0])
        t_max = np.array([5.0, 10.0, -2.0])
        result = kernels.freeze_thaw_cycle(t_min, t_max, 0.0)
        assert result[0]  # crosses 0
        assert not result[1]  # both above
        assert not result[2]  # both below

    def test_chronic_cycle_monotonic(self):
        dt = np.array([5.0, 10.0, 8.0, 12.0])
        result = kernels.chronic_cycle_functional(dt, kappa=1.3)
        assert np.all(np.diff(result) >= 0)


class TestBaselineFavorability:
    def test_output_range(self):
        n = 5
        args = [np.random.default_rng(42).uniform(0, 1, n) for _ in range(5)]
        result = kernels.thermal_baseline_favorability(*args)
        assert np.all(result >= 0)
        assert np.all(result <= 1.1)  # weighted sum of [0,1] values


class TestTemporalOperators:
    def test_rolling_sum(self):
        x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        result = kernels.rolling_sum(x, 3)
        assert np.isnan(result[0])
        assert abs(result[2] - 6.0) < 0.01
        assert abs(result[4] - 12.0) < 0.01

    def test_rolling_mean(self):
        x = np.array([2.0, 4.0, 6.0])
        result = kernels.rolling_mean(x, 3)
        assert abs(result[2] - 4.0) < 0.01

    def test_rolling_count_true(self):
        ind = np.array([True, False, True, True, False])
        result = kernels.rolling_count_true(ind, 3)
        assert abs(result[2] - 2.0) < 0.01  # 2 True in [T, F, T]
        assert abs(result[4] - 2.0) < 0.01  # 2 True in [T, T, F]


class TestClimatology:
    def test_monthly_means(self):
        values = np.array([10.0, 20.0, 30.0, 40.0])
        months = np.array([1, 1, 7, 7], dtype=np.int32)
        clim = kernels.monthly_climatology(values, months)
        assert abs(clim[1] - 15.0) < 0.01
        assert abs(clim[7] - 35.0) < 0.01

    def test_anomaly_sign(self):
        values = np.array([20.0, 10.0])
        months = np.array([1, 1], dtype=np.int32)
        clim = kernels.monthly_climatology(values, months)
        anom = kernels.anomaly(values, months, clim)
        assert anom[0] > 0
        assert anom[1] < 0

    def test_percentile_bounded(self):
        v = np.random.default_rng(42).uniform(0, 1, 100)
        result = kernels.empirical_percentile_rank(v)
        assert np.all(result >= 0)
        assert np.all(result <= 100)


class TestChronicFatigue:
    def test_monotonic(self):
        t_base = np.array([0.1, 0.5, 0.3, 0.8])
        result = kernels.chronic_baseline_functional(t_base, 1.5)
        assert np.all(np.diff(result) >= 0)


class TestHazardIndex:
    def test_bounded(self):
        rng = np.random.default_rng(42)
        args = [rng.uniform(0, 1, 100) for _ in range(8)]
        result = kernels.thermal_hazard_index(*args)
        assert np.all(result > 0)
        assert np.all(result < 1)

    def test_higher_inputs_higher_index(self):
        low = [np.array([0.1])] * 8
        high = [np.array([0.9])] * 8
        r_low = kernels.thermal_hazard_index(*low)
        r_high = kernels.thermal_hazard_index(*high)
        assert r_high[0] > r_low[0]

    def test_nan_safe(self):
        args = [np.array([0.5] * 5) for _ in range(8)]
        args[0][0] = np.nan
        result = kernels.thermal_hazard_index(*args)
        assert not np.any(np.isnan(result))


class TestSigmoid:
    def test_zero_half(self):
        assert abs(kernels.sigmoid(np.array([0.0]))[0] - 0.5) < 0.001

    def test_bounds(self):
        assert kernels.sigmoid(np.array([100.0]))[0] > 0.99
        assert kernels.sigmoid(np.array([-100.0]))[0] < 0.01
