"""Tests for atmospheric corrosion hazard model kernels."""

from __future__ import annotations

import numpy as np
import pytest

from hazard_platform.hazards.corrosion import kernels


# ===========================================================================
# Validation
# ===========================================================================


class TestValidateDeposition:
    def test_negative_clipped(self):
        d = np.array([-1.0, 5.0, 100.0])
        result, cov = kernels.validate_deposition(d)
        assert result[0] == 0.0
        assert cov.all()

    def test_max_clipped(self):
        d = np.array([600.0])
        result, _ = kernels.validate_deposition(d, d_max=500.0)
        assert result[0] == 500.0

    def test_nan_preserved(self):
        d = np.array([np.nan, 5.0])
        result, cov = kernels.validate_deposition(d)
        assert np.isnan(result[0])
        assert not cov[0]
        assert cov[1]


class TestValidateHumidity:
    def test_clipped(self):
        rh = np.array([-10.0, 50.0, 110.0])
        result = kernels.validate_humidity(rh)
        assert result[0] == 0.0
        assert result[1] == 50.0
        assert result[2] == 100.0


class TestValidateTemperature:
    def test_clipped(self):
        t = np.array([-70.0, 20.0, 70.0])
        result = kernels.validate_temperature(t)
        assert result[0] == -60.0
        assert result[2] == 60.0


class TestValidatePrecipitation:
    def test_negative_zeroed(self):
        p = np.array([-5.0, 10.0])
        result = kernels.validate_precipitation(p)
        assert result[0] == 0.0


class TestClipOutliers:
    def test_clips(self):
        v = np.array([1.0, 2.0, 3.0, 100.0])
        result = kernels.clip_outliers(v, 10, 90)
        assert result[-1] < 100.0


# ===========================================================================
# Time-of-Wetness
# ===========================================================================


class TestWetnessIndicator:
    def test_high_humidity_is_wet(self):
        rh = np.array([90.0])
        p = np.array([0.0])
        t = np.array([20.0])
        result = kernels.wetness_indicator(rh, p, t, rh_wet=80.0)
        assert result[0]

    def test_precipitation_is_wet(self):
        rh = np.array([50.0])
        p = np.array([5.0])
        t = np.array([20.0])
        result = kernels.wetness_indicator(rh, p, t, precip_wet=0.5)
        assert result[0]

    def test_frozen_not_wet(self):
        rh = np.array([95.0])
        p = np.array([5.0])
        t = np.array([-5.0])
        result = kernels.wetness_indicator(rh, p, t)
        assert not result[0]

    def test_dry_conditions(self):
        rh = np.array([50.0])
        p = np.array([0.0])
        t = np.array([20.0])
        result = kernels.wetness_indicator(rh, p, t)
        assert not result[0]


class TestTimeOfWetnessDaily:
    def test_bounded_zero_one(self):
        rh_mean = np.array([30.0, 60.0, 80.0, 95.0])
        rh_max = np.array([40.0, 75.0, 90.0, 100.0])
        precip = np.array([0.0, 0.0, 5.0, 20.0])
        temp = np.array([20.0, 20.0, 20.0, 20.0])
        result = kernels.time_of_wetness_daily(rh_mean, rh_max, precip, temp)
        assert np.all(result >= 0)
        assert np.all(result <= 1)

    def test_high_humidity_high_tow(self):
        rh_low = np.array([40.0])
        rh_high = np.array([95.0])
        rh_max = np.array([100.0])
        p = np.array([0.0])
        t = np.array([20.0])
        low = kernels.time_of_wetness_daily(rh_low, rh_max, p, t)
        high = kernels.time_of_wetness_daily(rh_high, rh_max, p, t)
        assert high[0] > low[0]

    def test_freezing_reduces_tow(self):
        rh = np.array([90.0])
        rh_max = np.array([95.0])
        p = np.array([5.0])
        warm = kernels.time_of_wetness_daily(rh, rh_max, p, np.array([20.0]))
        cold = kernels.time_of_wetness_daily(rh, rh_max, p, np.array([-5.0]))
        assert cold[0] < warm[0]


class TestTOWRolling:
    def test_rolling_sum(self):
        tow = np.array([0.5, 0.8, 0.3, 0.9, 0.1])
        result = kernels.tow_rolling(tow, 3)
        assert np.isnan(result[0])
        assert np.isnan(result[1])
        assert abs(result[2] - 1.6) < 0.01

    def test_rolling_norm_bounded(self):
        tow = np.ones(10) * 0.5
        result = kernels.tow_rolling_norm(tow, 5)
        assert np.all(result[4:] <= 1.0)
        assert np.all(result[4:] >= 0.0)


# ===========================================================================
# Chloride Loading
# ===========================================================================


class TestChlorideLoading:
    def test_nonneg(self):
        result = kernels.chloride_loading(
            np.array([5.0]), np.array([3.0]),
            np.array([8.0]), np.array([1.0]),
        )
        assert result[0] >= 0

    def test_weights_applied(self):
        cl_dry = np.array([10.0])
        zeros = np.array([0.0])
        r1 = kernels.chloride_loading(cl_dry, zeros, zeros, zeros, w_dry=1.0, w_wet=0, w_total=0, w_conc=0)
        r2 = kernels.chloride_loading(cl_dry, zeros, zeros, zeros, w_dry=0.5, w_wet=0, w_total=0, w_conc=0)
        assert r1[0] > r2[0]

    def test_nan_handled(self):
        result = kernels.chloride_loading(
            np.array([np.nan]), np.array([5.0]),
            np.array([5.0]), np.array([1.0]),
        )
        assert result[0] >= 0


# ===========================================================================
# Sulfur Loading
# ===========================================================================


class TestSulfurLoading:
    def test_nonneg(self):
        result = kernels.sulfur_loading(np.array([5.0]), np.array([3.0]))
        assert result[0] >= 0

    def test_zero_inputs_zero_output(self):
        result = kernels.sulfur_loading(np.array([0.0]), np.array([0.0]))
        assert result[0] == 0.0


# ===========================================================================
# Marine Enhancement
# ===========================================================================


class TestMarineEnhancement:
    def test_zero_exposure_no_amplification(self):
        cl = np.array([10.0])
        result = kernels.marine_enhanced_chloride(cl, marine_exposure=0.0)
        np.testing.assert_allclose(result, cl)

    def test_full_exposure_amplified(self):
        cl = np.array([10.0])
        result = kernels.marine_enhanced_chloride(cl, marine_exposure=1.0, alpha=0.5)
        assert result[0] == 15.0  # 10 * (1 + 0.5*1)

    def test_nonneg(self):
        cl = np.array([0.0, 5.0])
        result = kernels.marine_enhanced_chloride(cl, marine_exposure=0.5)
        assert np.all(result >= 0)


# ===========================================================================
# Wet-Dry Cycling
# ===========================================================================


class TestWetDryTransitions:
    def test_no_transitions(self):
        w = np.array([True, True, True, True])
        result = kernels.wet_dry_transitions(w)
        assert result[-1] == 0

    def test_counts_transitions(self):
        w = np.array([True, False, True, False, True])
        result = kernels.wet_dry_transitions(w)
        assert result[-1] == 4

    def test_single_transition(self):
        w = np.array([True, True, False, False])
        result = kernels.wet_dry_transitions(w)
        assert result[-1] == 1


class TestWetDryCycleCount:
    def test_nonneg(self):
        w = np.array([True, False, True, True, False, True] * 10)
        result = kernels.wet_dry_cycle_count(w, window=10)
        assert np.all(result[~np.isnan(result)] >= 0)

    def test_no_transitions_zero(self):
        w = np.array([True] * 50)
        result = kernels.wet_dry_cycle_count(w, window=30)
        assert np.all(result[~np.isnan(result)] == 0)


# ===========================================================================
# Temperature Modulation
# ===========================================================================


class TestTemperatureFactor:
    def test_reference_is_one(self):
        result = kernels.temperature_factor(np.array([25.0]), t_ref=25.0)
        np.testing.assert_allclose(result[0], 1.0, atol=0.01)

    def test_warmer_higher(self):
        warm = kernels.temperature_factor(np.array([35.0]))
        cold = kernels.temperature_factor(np.array([5.0]))
        assert warm[0] > cold[0]

    def test_bounded_positive(self):
        t = np.linspace(-60, 60, 100)
        result = kernels.temperature_factor(t)
        assert np.all(result >= 0)
        assert np.all(result <= 5)


# ===========================================================================
# Corrosion Baseline
# ===========================================================================


class TestCorrosionBaseline:
    def test_nonneg(self):
        tow = np.array([0.5, 0.8])
        cl = np.array([10.0, 50.0])
        s = np.array([5.0, 20.0])
        f_t = np.array([1.0, 1.2])
        result = kernels.corrosion_baseline(tow, cl, s, f_t)
        assert np.all(result >= 0)

    def test_zero_tow_zero_baseline(self):
        tow = np.array([0.0])
        cl = np.array([50.0])
        s = np.array([20.0])
        f_t = np.array([1.5])
        result = kernels.corrosion_baseline(tow, cl, s, f_t)
        assert result[0] == 0.0

    def test_higher_inputs_higher_baseline(self):
        tow_low = np.array([0.1, 0.9])
        cl = np.array([10.0, 50.0])
        s = np.array([5.0, 20.0])
        f_t = np.array([0.8, 1.2])
        result = kernels.corrosion_baseline(tow_low, cl, s, f_t)
        assert result[1] > result[0]


# ===========================================================================
# Cumulative Exposure
# ===========================================================================


class TestCumulativeExposure:
    def test_monotonically_increasing(self):
        c_base = np.array([0.1, 0.2, 0.3, 0.4])
        result = kernels.cumulative_exposure(c_base)
        assert np.all(np.diff(result) >= 0)

    def test_rolling_bounded(self):
        c_base = np.ones(100) * 0.1
        result = kernels.rolling_cumulative_exposure(c_base, 30)
        assert np.all(result[29:] <= 3.01)  # 30 * 0.1


# ===========================================================================
# Climatology and Anomaly
# ===========================================================================


class TestClimatology:
    def test_monthly_means(self):
        values = np.array([1.0, 2.0, 3.0, 4.0])
        months = np.array([1, 1, 6, 6], dtype=np.int32)
        clim = kernels.monthly_climatology(values, months)
        assert abs(clim[1] - 1.5) < 0.01
        assert abs(clim[6] - 3.5) < 0.01

    def test_anomaly_sign(self):
        values = np.array([5.0, 1.0])
        months = np.array([1, 1], dtype=np.int32)
        clim = kernels.monthly_climatology(values, months)
        anom = kernels.anomaly(values, months, clim)
        assert anom[0] > 0  # above mean
        assert anom[1] < 0  # below mean

    def test_percentile_rank_bounded(self):
        values = np.random.default_rng(42).uniform(0, 1, 100)
        result = kernels.empirical_percentile_rank(values)
        assert np.all(result >= 0)
        assert np.all(result <= 100)


# ===========================================================================
# Chronic Corrosion Functional
# ===========================================================================


class TestChronicFunctional:
    def test_monotonically_increasing(self):
        c_base = np.array([0.1, 0.5, 0.3, 0.8])
        result = kernels.chronic_corrosion_functional(c_base, kappa=1.5)
        assert np.all(np.diff(result) >= 0)

    def test_kappa_emphasis(self):
        c_base = np.array([0.1, 0.9])
        r_low = kernels.chronic_corrosion_functional(c_base, kappa=1.0)
        r_high = kernels.chronic_corrosion_functional(c_base, kappa=2.0)
        # Higher kappa emphasizes high values more
        ratio_low = r_low[-1]
        ratio_high = r_high[-1]
        # Both should be positive
        assert ratio_low > 0
        assert ratio_high > 0


# ===========================================================================
# Hazard Index
# ===========================================================================


class TestHazardIndex:
    def test_bounded_zero_one(self):
        n = 100
        rng = np.random.default_rng(42)
        args = [rng.uniform(0, 1, n) for _ in range(7)]
        result = kernels.corrosion_hazard_index(*args)
        assert np.all(result > 0)
        assert np.all(result < 1)

    def test_higher_inputs_higher_index(self):
        low = np.array([0.1] * 7)
        high = np.array([0.9] * 7)
        r_low = kernels.corrosion_hazard_index(
            low[0:1], low[1:2], low[2:3], low[3:4],
            low[4:5], low[5:6], low[6:7],
        )
        r_high = kernels.corrosion_hazard_index(
            high[0:1], high[1:2], high[2:3], high[3:4],
            high[4:5], high[5:6], high[6:7],
        )
        assert r_high[0] > r_low[0]

    def test_nan_handled(self):
        n = 5
        args = [np.array([0.5] * n) for _ in range(7)]
        args[0][0] = np.nan  # inject NaN
        result = kernels.corrosion_hazard_index(*args)
        assert not np.any(np.isnan(result))


class TestMinMaxNormalize:
    def test_output_range(self):
        x = np.array([1.0, 5.0, 10.0])
        result = kernels.min_max_normalize(x)
        assert result[0] == 0.0
        assert result[-1] == 1.0

    def test_constant_input(self):
        x = np.array([5.0, 5.0, 5.0])
        result = kernels.min_max_normalize(x)
        assert np.all(result == 0.5)


class TestSigmoid:
    def test_zero_is_half(self):
        assert abs(kernels.sigmoid(np.array([0.0]))[0] - 0.5) < 0.001

    def test_large_positive(self):
        assert kernels.sigmoid(np.array([100.0]))[0] > 0.99

    def test_large_negative(self):
        assert kernels.sigmoid(np.array([-100.0]))[0] < 0.01


# ===========================================================================
# Rolling utilities
# ===========================================================================


class TestRollingSum:
    def test_correct_sum(self):
        x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        result = kernels.rolling_sum(x, 3)
        assert abs(result[2] - 6.0) < 0.001
        assert abs(result[4] - 12.0) < 0.001

    def test_nan_padding(self):
        x = np.ones(5)
        result = kernels.rolling_sum(x, 3)
        assert np.isnan(result[0])
        assert np.isnan(result[1])
        assert not np.isnan(result[2])


class TestRollingMean:
    def test_correct_mean(self):
        x = np.array([2.0, 4.0, 6.0])
        result = kernels.rolling_mean(x, 3)
        assert abs(result[2] - 4.0) < 0.001
