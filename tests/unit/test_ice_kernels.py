"""Tests for ice accretion hazard model kernels."""

from __future__ import annotations

import numpy as np
import pytest

from hazard_platform.hazards.ice import kernels


class TestValidation:
    def test_temperature_clipped(self):
        r = kernels.validate_temperature(np.array([-70.0, 20.0, 70.0]))
        assert r[0] == -60.0 and r[2] == 60.0

    def test_precipitation_nonneg(self):
        r = kernels.validate_precipitation(np.array([-5.0, 10.0, 400.0]))
        assert r[0] == 0.0 and r[2] == 300.0

    def test_wind_nonneg(self):
        r = kernels.validate_wind(np.array([-1.0, 5.0, 80.0]))
        assert r[0] == 0.0 and r[2] == 60.0


class TestFreezingOpportunity:
    def test_bounded(self):
        r = kernels.freezing_opportunity(
            np.array([-15.0, -1.0, 0.0, 5.0, 25.0]),
            np.array([-20.0, -3.0, -1.0, 2.0, 20.0]),
            np.array([-10.0, 2.0, 3.0, 8.0, 30.0]),
        )
        assert np.all(r >= 0) and np.all(r <= 1)

    def test_peak_near_zero(self):
        r = kernels.freezing_opportunity(
            np.array([-20.0, 0.0, 25.0]),
            np.array([-25.0, -2.0, 20.0]),
            np.array([-15.0, 2.0, 30.0]),
        )
        assert r[1] > r[0] and r[1] > r[2]


class TestPhasePartition:
    def test_all_rain_warm(self):
        r = kernels.phase_fraction(np.array([10.0]))
        assert r[0] == pytest.approx(1.0)

    def test_all_snow_cold(self):
        r = kernels.phase_fraction(np.array([-10.0]))
        assert r[0] == pytest.approx(0.0)

    def test_mixed(self):
        r = kernels.phase_fraction(np.array([0.0]))
        assert 0.0 < r[0] < 1.0


class TestLiquidEquivalent:
    def test_all_rain(self):
        r = kernels.liquid_equivalent_precipitation(np.array([10.0]), np.array([1.0]))
        assert r[0] == pytest.approx(10.0)

    def test_all_snow_reduced(self):
        r = kernels.liquid_equivalent_precipitation(np.array([10.0]), np.array([0.0]), 0.1)
        assert r[0] == pytest.approx(1.0)

    def test_nonneg(self):
        r = kernels.liquid_equivalent_precipitation(np.array([0.0, 5.0]), np.array([0.5, 0.5]))
        assert np.all(r >= 0)


class TestNearFreezingPrecip:
    def test_zero_no_opportunity(self):
        r = kernels.near_freezing_precipitation(np.array([10.0]), np.array([0.0]))
        assert r[0] == 0.0

    def test_proportional(self):
        r = kernels.near_freezing_precipitation(np.array([10.0]), np.array([0.5]))
        assert r[0] == pytest.approx(5.0)


class TestWetnessRetention:
    def test_bounded(self):
        r = kernels.wetness_retention(
            np.array([50.0, 80.0, 95.0]),
            np.array([0.0, 0.5, 1.0]),
        )
        assert np.all(r >= 0) and np.all(r <= 1)

    def test_low_rh_low_retention(self):
        r = kernels.wetness_retention(np.array([40.0]), np.array([1.0]))
        assert r[0] < 0.1


class TestIcingEfficiency:
    def test_bounded(self):
        r = kernels.icing_efficiency(
            np.array([0.0, 0.5, 1.0]),
            np.array([50.0, 80.0, 95.0]),
            np.array([1.0, 5.0, 25.0]),
        )
        assert np.all(r >= 0) and np.all(r <= 1)

    def test_optimal_conditions(self):
        r = kernels.icing_efficiency(
            np.array([0.9]),  # high freezing opp
            np.array([90.0]),  # high RH
            np.array([5.0]),  # optimal wind
        )
        assert r[0] > 0.3


class TestIcingBaseline:
    def test_bounded(self):
        r = kernels.icing_baseline(
            np.array([0.0, 0.5, 1.0]),
            np.array([0.0, 0.5, 1.0]),
            np.array([0.0, 0.5, 1.0]),
        )
        assert np.all(r >= 0) and np.all(r <= 1)


class TestTemporalOperators:
    def test_rolling_sum(self):
        x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        r = kernels.rolling_sum(x, 3)
        assert np.isnan(r[0]) and abs(r[2] - 6.0) < 0.01

    def test_rolling_max(self):
        x = np.array([1.0, 5.0, 3.0, 2.0, 4.0])
        r = kernels.rolling_max(x, 3)
        assert r[2] == 5.0

    def test_exceedance_count(self):
        x = np.array([0.1, 0.5, 0.2, 0.6, 0.4])
        r = kernels.rolling_exceedance_count(x, 3, 0.3)
        assert r[2] == 1.0  # only 0.5 > 0.3 in [0.1, 0.5, 0.2]


class TestClimatology:
    def test_anomaly_sign(self):
        v = np.array([5.0, 1.0])
        m = np.array([1, 1], dtype=np.int32)
        clim = kernels.monthly_climatology(v, m)
        a = kernels.anomaly(v, m, clim)
        assert a[0] > 0 and a[1] < 0

    def test_percentile_bounded(self):
        v = np.random.default_rng(42).uniform(0, 1, 100)
        r = kernels.empirical_percentile_rank(v)
        assert np.all(r >= 0) and np.all(r <= 100)


class TestChronicFunctional:
    def test_monotonic(self):
        r = kernels.chronic_icing_functional(np.array([0.1, 0.5, 0.3, 0.8]))
        assert np.all(np.diff(r) >= 0)


class TestHazardIndex:
    def test_bounded(self):
        rng = np.random.default_rng(42)
        args = [rng.uniform(0, 1, 100) for _ in range(6)]
        r = kernels.ice_hazard_index(*args, radial_n=rng.uniform(0, 1, 100))
        assert np.all(r > 0) and np.all(r < 1)

    def test_higher_inputs_higher(self):
        low = [np.array([0.1])] * 6
        high = [np.array([0.9])] * 6
        assert (
            kernels.ice_hazard_index(*high, radial_n=np.array([0.9]))[0]
            > kernels.ice_hazard_index(*low, radial_n=np.array([0.1]))[0]
        )

    def test_nan_safe(self):
        args = [np.array([0.5] * 5) for _ in range(6)]
        args[0][0] = np.nan
        r = kernels.ice_hazard_index(*args, radial_n=np.array([0.5] * 5))
        assert not np.any(np.isnan(r))

    def test_a_weighted_but_absent_radial_term_is_refused(self):
        """The whole weight sits on ``radial_n``, so omitting it would make
        the index ``sigmoid(-center)`` everywhere - a constant that reads as
        plausible low hazard rather than as an error."""
        args = [np.array([0.5] * 5) for _ in range(6)]
        with pytest.raises(ValueError, match="radial_n was not supplied"):
            kernels.ice_hazard_index(*args)

    def test_the_kernel_defaults_match_the_shipped_config(self):
        """Two copies of the weights exist; a test keeps them one model.

        The wind kernel was left holding a retired weight set after its
        config changed, reachable only by a direct caller because the
        pipeline always passes the config explicitly.
        """
        import inspect

        from hazard_platform.hazards.ice.config import IceHazardModelConfig

        shipped = IceHazardModelConfig().hazard_index
        defaults = {
            name: parameter.default
            for name, parameter in inspect.signature(
                kernels.ice_hazard_index,
            ).parameters.items()
            if parameter.default is not inspect.Parameter.empty
        }
        assert defaults["d0"] == shipped.d0_radial
        assert defaults["d1"] == shipped.d1_precip
        assert defaults["d2"] == shipped.d2_retention
        assert defaults["d3"] == shipped.d3_efficiency
        assert defaults["d4"] == shipped.d4_cumulative
        assert defaults["d5"] == shipped.d5_chronic
        assert defaults["d6"] == shipped.d6_anomaly

    def test_sigmoid_zero_half(self):
        assert abs(kernels.sigmoid(np.array([0.0]))[0] - 0.5) < 0.001
