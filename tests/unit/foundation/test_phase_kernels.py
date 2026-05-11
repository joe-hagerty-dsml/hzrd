"""Unit tests for foundation/phase/kernels.py."""

from __future__ import annotations

import numpy as np
import pytest

from hazard_platform.foundation.phase import kernels


@pytest.mark.unit
class TestNearFreezingSupport:
    def test_max_at_zero(self) -> None:
        out = kernels.near_freezing_support(np.array([-10.0, 0.0, 10.0]), sigma_c=1.5)
        assert out[1] == pytest.approx(1.0)
        assert out[0] < 0.01
        assert out[2] < 0.01

    def test_invalid_sigma_raises(self) -> None:
        with pytest.raises(ValueError, match="positive"):
            kernels.near_freezing_support(np.array([0.0]), sigma_c=0.0)


@pytest.mark.unit
class TestWetBulbProxyStull:
    def test_saturation_equals_dry_bulb(self) -> None:
        out = kernels.wet_bulb_proxy_stull(
            np.array([20.0]), np.array([100.0]),
        )
        # At 100% RH, T_wb should be very close to T_air.
        assert abs(out[0] - 20.0) < 1.0

    def test_dry_air_lower(self) -> None:
        out = kernels.wet_bulb_proxy_stull(
            np.array([30.0]), np.array([20.0]),
        )
        assert out[0] < 30.0


@pytest.mark.unit
class TestLiquidFraction:
    def test_at_phase_temperature_half(self) -> None:
        out = kernels.liquid_fraction(np.array([1.0]), t_phase_c=1.0, slope=1.5)
        assert out[0] == pytest.approx(0.5)

    def test_warm_high_liquid(self) -> None:
        out = kernels.liquid_fraction(np.array([10.0]), t_phase_c=1.0, slope=1.5)
        assert out[0] > 0.99

    def test_cold_low_liquid(self) -> None:
        out = kernels.liquid_fraction(np.array([-10.0]), t_phase_c=1.0, slope=1.5)
        assert out[0] < 0.01

    def test_invalid_slope_raises(self) -> None:
        with pytest.raises(ValueError, match="positive"):
            kernels.liquid_fraction(np.array([0.0]), t_phase_c=0.0, slope=0.0)


@pytest.mark.unit
class TestSnowFraction:
    def test_complement(self) -> None:
        out = kernels.snow_fraction(np.array([0.0, 0.3, 1.0]))
        assert out.tolist() == [1.0, 0.7, 0.0]


@pytest.mark.unit
class TestMixedPrecipSupport:
    def test_qualifying_day(self) -> None:
        out = kernels.mixed_precip_support(
            np.array([-1.0]), np.array([2.0]), np.array([1.0]),
            precip_threshold_mm=0.5,
        )
        assert out[0] == 1

    def test_no_precip_no_mixed(self) -> None:
        out = kernels.mixed_precip_support(
            np.array([-1.0]), np.array([2.0]), np.array([0.0]),
            precip_threshold_mm=0.5,
        )
        assert out[0] == 0


@pytest.mark.unit
class TestSurfaceFreezingSupport:
    def test_subzero_high(self) -> None:
        out = kernels.surface_freezing_support(np.array([-5.0, 5.0]), slope=1.0)
        assert out[0] > 0.99
        assert out[1] < 0.01


@pytest.mark.unit
class TestFreezingRainSupport:
    def test_product(self) -> None:
        out = kernels.freezing_rain_support(
            np.array([0.8]), np.array([0.9]), np.array([0.5]),
        )
        assert out[0] == pytest.approx(0.8 * 0.9 * 0.5)


@pytest.mark.unit
class TestWetSnowSupport:
    def test_product(self) -> None:
        out = kernels.wet_snow_support(
            np.array([0.7]), np.array([0.9]), np.array([0.6]),
        )
        assert out[0] == pytest.approx(0.7 * 0.9 * 0.6)


@pytest.mark.unit
class TestRainOnSnowSupport:
    def test_no_snow_zero(self) -> None:
        out = kernels.rain_on_snow_support(
            np.array([0.9]), np.array([0.0]),
        )
        assert out[0] == 0.0

    def test_with_snow_proportional(self) -> None:
        out = kernels.rain_on_snow_support(
            np.array([0.6]), np.array([1.0]),
        )
        assert out[0] == pytest.approx(0.6)


@pytest.mark.unit
class TestPhasePartitionConsistency:
    def test_phase_fractions_sum_to_one(self) -> None:
        t_wb = np.linspace(-10.0, 10.0, 5)
        f_liq = kernels.liquid_fraction(t_wb, t_phase_c=1.0, slope=1.5)
        f_snow = kernels.snow_fraction(f_liq)
        assert np.allclose(f_liq + f_snow, 1.0)

    def test_p_liq_plus_swe_equals_precip(self) -> None:
        t_wb = np.array([-5.0, 5.0, 10.0])
        precip = np.array([5.0, 10.0, 2.0])
        f_liq = kernels.liquid_fraction(t_wb, t_phase_c=1.0, slope=1.5)
        f_snow = kernels.snow_fraction(f_liq)
        p_liq = kernels.liquid_equivalent_precipitation(precip, f_liq)
        swe = kernels.snow_water_equivalent_proxy(precip, f_snow)
        assert np.allclose(p_liq + swe, precip)
