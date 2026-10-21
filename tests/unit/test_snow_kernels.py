"""Tests for snow accretion hazard kernels."""
from __future__ import annotations

import numpy as np
import pytest

from hazard_platform.hazards.snow import kernels


class TestValidation:
    def test_temperature_clipping(self):
        t = np.array([-100, -20, 0, 30, 100, np.nan])
        result = kernels.validate_temperature(t, -60, 60)
        assert result[0] == -60
        assert result[4] == 60
        assert np.isnan(result[5])

    def test_precipitation_clipping(self):
        p = np.array([-5, 0, 10, 500])
        result = kernels.validate_precipitation(p, 300)
        assert result[0] == 0
        assert result[3] == 300

    def test_wind_clipping(self):
        v = np.array([-1, 5, 100, np.nan])
        result = kernels.validate_wind(v, 60)
        assert result[0] == 0
        assert result[2] == 60
        assert result[3] == 0

class TestWetSnowBand:
    def test_peak_at_center(self):
        t = np.array([0.5])
        result = kernels.wet_snow_temp_band(t, t_wet=0.5, sigma=1.5)
        assert result[0] == pytest.approx(1.0, abs=0.01)

    def test_bounded(self):
        t = np.linspace(-20, 20, 100)
        result = kernels.wet_snow_temp_band(t)
        assert np.all(result >= 0)
        assert np.all(result <= 1)

class TestPhasePartition:
    def test_all_snow_cold(self):
        t = np.array([-10.0])
        sf = kernels.snow_phase_fraction(t)
        assert sf[0] == pytest.approx(1.0)

    def test_all_rain_warm(self):
        t = np.array([10.0])
        sf = kernels.snow_phase_fraction(t)
        assert sf[0] == pytest.approx(0.0)

    def test_mixed(self):
        t = np.array([0.0])
        sf = kernels.snow_phase_fraction(t)
        assert 0 < sf[0] < 1

class TestWetSnowPrecip:
    def test_nonneg(self):
        p = np.array([5.0, 0.0, 10.0])
        sf = np.array([0.8, 0.5, 0.3])
        wb = np.array([0.9, 0.1, 0.5])
        result = kernels.wet_snow_precipitation(p, sf, wb)
        assert np.all(result >= 0)

class TestStickingEfficiency:
    def test_bounded(self):
        wb = np.array([0.8, 0.5, 0.2])
        rh = np.array([90, 60, 80])
        wind = np.array([4.0, 15.0, 2.0])
        result = kernels.sticking_efficiency(wb, rh, wind)
        assert np.all(result >= 0)
        assert np.all(result <= 1)

class TestWetnessRetention:
    def test_bounded(self):
        rh = np.array([90, 50, 80])
        wb = np.array([0.8, 0.5, 0.3])
        result = kernels.wetness_retention(rh, wb)
        assert np.all(result >= 0)
        assert np.all(result <= 1)

class TestSnowDensity:
    def test_bounded(self):
        t = np.array([0.0, -10.0, 5.0])
        rh = np.array([90, 50, 80])
        result = kernels.snow_density_factor(t, rh)
        assert np.all(result >= 0)
        assert np.all(result <= 1)

class TestSnowBaseline:
    def test_bounded(self):
        result = kernels.snow_baseline(
            np.array([0.5, 0.8, 0.2]),
            np.array([0.6, 0.3, 0.9]),
            np.array([0.4, 0.7, 0.1]),
            np.array([0.5, 0.5, 0.5]),
        )
        assert np.all(result >= 0)
        assert np.all(result <= 1)

class TestTemporalOps:
    def test_rolling_sum(self):
        x = np.ones(10)
        result = kernels.rolling_sum(x, 3)
        assert result[2] == pytest.approx(3.0)

    def test_rolling_exceedance(self):
        x = np.array([0.1, 0.5, 0.2, 0.6, 0.4])
        result = kernels.rolling_exceedance_count(x, 3, 0.3)
        assert result[2] == pytest.approx(1.0)

class TestClimatology:
    def test_anomaly_sign(self):
        values = np.array([10.0, 5.0, 8.0])
        months = np.array([1, 1, 1], dtype=np.int32)
        clim = kernels.monthly_climatology(values, months)
        anom = kernels.anomaly(values, months, clim)
        assert anom[0] > 0  # above mean
        assert anom[1] < 0  # below mean

    def test_percentile_bounded(self):
        values = np.random.default_rng(0).random(100)
        result = kernels.empirical_percentile_rank(values)
        assert np.all(result[~np.isnan(result)] >= 0)
        assert np.all(result[~np.isnan(result)] <= 100)

class TestChronicFunctional:
    def test_monotonic(self):
        x = np.array([0.3, 0.5, 0.2, 0.8])
        result = kernels.chronic_snow_functional(x)
        assert np.all(np.diff(result) >= 0)

class TestHazardIndex:
    def test_bounded(self):
        n = 50
        args = [np.random.default_rng(i).random(n) for i in range(6)]
        swe = np.random.default_rng(6).random(n)
        result = kernels.snow_hazard_index(*args, swe_n=swe)
        assert np.all(result > 0)
        assert np.all(result < 1)

    def test_a_weighted_but_absent_swe_term_is_refused(self):
        """The whole weight sits on ``swe_n``, so omitting it would make
        the index ``sigmoid(-center)`` everywhere - a constant that looks
        like a plausible low hazard rather than an error."""
        n = 10
        args = [np.random.default_rng(i).random(n) for i in range(6)]
        with pytest.raises(ValueError, match="swe_n was not supplied"):
            kernels.snow_hazard_index(*args)

    def test_the_kernel_defaults_match_the_shipped_config(self):
        """Two copies of the weights exist; a test keeps them one model.

        The wind kernel was left holding a retired weight set after its
        config changed, and only a DIRECT caller would have seen the old
        model - the pipeline always passes the config explicitly.
        """
        import inspect

        from hazard_platform.hazards.snow.config import SnowHazardModelConfig

        shipped = SnowHazardModelConfig().hazard_index
        defaults = {
            name: parameter.default
            for name, parameter in inspect.signature(
                kernels.snow_hazard_index,
            ).parameters.items()
            if parameter.default is not inspect.Parameter.empty
        }
        assert defaults["d0"] == shipped.d0_swe
        assert defaults["d1"] == shipped.d1_precip
        assert defaults["d2"] == shipped.d2_sticking
        assert defaults["d3"] == shipped.d3_retention
        assert defaults["d4"] == shipped.d4_cumulative
        assert defaults["d5"] == shipped.d5_chronic
        assert defaults["d6"] == shipped.d6_anomaly

    def test_sigmoid_center(self):
        z = np.array([0.0])
        assert kernels.sigmoid(z)[0] == pytest.approx(0.5)
