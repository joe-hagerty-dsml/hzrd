"""Unit tests for foundation/energy_balance/kernels.py."""

from __future__ import annotations

import numpy as np
import pytest

from hazard_platform.foundation.energy_balance import kernels


@pytest.mark.unit
class TestMeanTemperature:
    def test_basic(self) -> None:
        out = kernels.mean_temperature(np.array([0.0, -10.0]), np.array([10.0, 20.0]))
        assert out.tolist() == [5.0, 5.0]

    def test_shape_mismatch_raises(self) -> None:
        with pytest.raises(ValueError, match="shape"):
            kernels.mean_temperature(np.array([1.0]), np.array([1.0, 2.0]))


@pytest.mark.unit
class TestDiurnalRange:
    def test_basic(self) -> None:
        out = kernels.diurnal_range(np.array([5.0, 0.0]), np.array([15.0, 10.0]))
        assert out.tolist() == [10.0, 10.0]


@pytest.mark.unit
class TestNetRadiationProxy:
    def test_higher_radiation_more_net(self) -> None:
        a = np.array([0.2, 0.2])
        t = np.array([20.0, 20.0])
        h = np.array([0.5, 0.5])
        sw = np.array([400.0, 800.0])
        out = kernels.net_radiation_proxy(
            sw, albedo=a, t_mean_c=t, humidity_proxy=h,
            absorbed_fraction=0.7, longwave_temperature_coef=0.05,
            longwave_humidity_coef=20.0,
        )
        assert out[1] > out[0]


@pytest.mark.unit
class TestSolarWarmingSupport:
    def test_bounds(self) -> None:
        out = kernels.solar_warming_support(
            np.array([0.0, 0.5, 1.0]), np.array([1500.0, 800.0, 100.0]),
        )
        assert np.all((out >= 0.0) & (out <= 1.0))


@pytest.mark.unit
class TestWindCoolingSupport:
    def test_zero_wind_zero_cooling(self) -> None:
        out = kernels.wind_cooling_support(
            np.array([0.0, 0.0]), np.array([0.05, 1.0]), scale_mps=10.0,
        )
        assert out.tolist() == [0.0, 0.0]

    def test_higher_wind_more_cooling(self) -> None:
        out = kernels.wind_cooling_support(
            np.array([2.0, 20.0]), np.array([0.05, 0.05]), scale_mps=10.0,
        )
        assert out[1] > out[0]


@pytest.mark.unit
class TestWetnessCoolingSupport:
    def test_dry_zero(self) -> None:
        out = kernels.wetness_cooling_support(
            np.array([0.0, 1.0]), np.array([1.0, 0.0]),
        )
        assert out[0] == pytest.approx(0.0)  # zero saturation -> zero
        assert out[1] == pytest.approx(0.0)  # zero TOW -> zero

    def test_max_at_full_wet(self) -> None:
        out = kernels.wetness_cooling_support(np.array([1.0]), np.array([1.0]))
        assert out[0] == pytest.approx(1.0 - np.exp(-2.0))


@pytest.mark.unit
class TestSurfaceTemperatureProxy:
    def test_radiation_warms(self) -> None:
        kw = dict(
            t_mean_c=np.array([10.0, 10.0]),
            radiation_norm=np.array([0.0, 1.0]),
            solar_exposure=np.zeros(2),
            wind_cooling=np.zeros(2),
            wetness_cooling=np.zeros(2),
            land_cover_modifier=np.zeros(2),
            b1=2.0, b2=1.5, b3=0.5, b4=0.8, b5=0.5,
        )
        out = kernels.surface_temperature_proxy(**kw)
        assert out[1] > out[0]

    def test_wetness_cools(self) -> None:
        kw = dict(
            t_mean_c=np.array([20.0, 20.0]),
            radiation_norm=np.zeros(2),
            solar_exposure=np.zeros(2),
            wind_cooling=np.zeros(2),
            wetness_cooling=np.array([0.0, 1.0]),
            land_cover_modifier=np.zeros(2),
            b1=2.0, b2=1.5, b3=0.5, b4=0.8, b5=0.5,
        )
        out = kernels.surface_temperature_proxy(**kw)
        assert out[1] < out[0]


@pytest.mark.unit
class TestMeltSupport:
    def test_subzero_no_melt(self) -> None:
        out = kernels.melt_support(
            np.array([-5.0]), radiation_norm=np.array([0.0]),
            temp_scale_c=5.0, rad_weight=0.5,
        )
        assert out[0] == pytest.approx(0.0)

    def test_warm_full_melt(self) -> None:
        out = kernels.melt_support(
            np.array([10.0]), radiation_norm=np.array([1.0]),
            temp_scale_c=5.0, rad_weight=0.5,
        )
        assert out[0] == pytest.approx(1.0)


@pytest.mark.unit
class TestThawSupport:
    def test_warming_increases_thaw(self) -> None:
        out = kernels.thaw_support(
            t_surface_c=np.array([2.0, 2.0]),
            radiation_norm=np.array([0.5, 0.5]),
            warming_rate_c_per_day=np.array([0.0, 5.0]),
            temp_scale_c=8.0, rad_weight=0.3, warming_weight=0.4,
        )
        assert out[1] > out[0]


@pytest.mark.unit
class TestWarmingRate:
    def test_positive_increment(self) -> None:
        out = kernels.warming_rate(np.array([0.0, 1.0, 3.0]))
        assert out.tolist() == [0.0, 1.0, 2.0]

    def test_single_sample_zero(self) -> None:
        out = kernels.warming_rate(np.array([5.0]))
        assert out.tolist() == [0.0]


@pytest.mark.unit
class TestDryingEnergySupport:
    def test_bounds(self) -> None:
        out = kernels.drying_energy_support(
            radiation_norm=np.array([0.1, 1.0]),
            vpd_norm=np.array([0.1, 1.0]),
            wind_norm=np.array([0.1, 1.0]),
            t_surface_c=np.array([5.0, 30.0]),
            saturation=np.array([1.0, 0.0]),
        )
        assert np.all((out >= 0.0) & (out <= 1.0))
        assert out[1] > out[0]  # dry, hot, windy condition has more drying


@pytest.mark.unit
class TestEvaporativeDemand:
    def test_zero_radiation_gives_vpd_only(self) -> None:
        out = kernels.evaporative_demand(
            net_radiation=np.array([0.0]), vpd_kpa=np.array([2.0]),
        )
        assert out[0] == pytest.approx(1.0)


@pytest.mark.unit
class TestReferenceETSimplified:
    def test_increases_with_temperature(self) -> None:
        kw = dict(
            radiation_norm=np.array([0.5, 0.5]),
            vpd_norm=np.array([0.5, 0.5]),
            wind_norm=np.array([0.5, 0.5]),
            temperature_coef=0.2, radiation_coef=2.5,
            vpd_coef=1.5, wind_coef=0.1,
        )
        out = kernels.reference_et_simplified(
            t_mean_c=np.array([5.0, 25.0]), **kw,
        )
        assert out[1] > out[0]

    def test_negative_temperature_floored(self) -> None:
        out = kernels.reference_et_simplified(
            t_mean_c=np.array([-10.0]),
            radiation_norm=np.array([0.0]),
            vpd_norm=np.array([0.0]),
            wind_norm=np.array([0.0]),
            temperature_coef=0.2, radiation_coef=2.5,
            vpd_coef=1.5, wind_coef=0.1,
        )
        assert out[0] == pytest.approx(0.0)


@pytest.mark.unit
class TestReferenceETHargreaves:
    def test_basic(self) -> None:
        out = kernels.reference_et_hargreaves(
            t_mean_c=np.array([20.0]),
            t_min_c=np.array([15.0]),
            t_max_c=np.array([25.0]),
            extraterrestrial_radiation_mj_m2_day=np.array([30.0]),
        )
        # 0.0023 * 30 * sqrt(10) * 37.8 = 8.249
        assert out[0] == pytest.approx(0.0023 * 30 * np.sqrt(10) * 37.8, rel=1e-3)


@pytest.mark.unit
class TestFreezeThawTransitionSupport:
    def test_far_from_zero_low(self) -> None:
        ts = np.array([20.0, 21.0, 22.0])
        out = kernels.freeze_thaw_transition_support(ts, sigma_c=2.0)
        assert np.all(out < 0.01)

    def test_crossing_zero_high(self) -> None:
        ts = np.array([-1.0, 0.5, 0.0])
        out = kernels.freeze_thaw_transition_support(ts, sigma_c=2.0)
        # Mid-array sample is near zero with a 1.5 C jump -> non-trivial
        assert out[1] > 0.1


@pytest.mark.unit
class TestTimeDifferencingOnPanels:
    """``warming_rate`` and the freeze-thaw support difference in time.

    Both used first-axis indexing, which is correct for one series but
    differences cell against cell on a ``(n_cells, n_steps)`` panel.
    """

    def test_warming_rate_one_row_panel_matches_flat(self) -> None:
        rng = np.random.default_rng(19)
        ts = rng.normal(0.0, 6.0, 40)
        np.testing.assert_array_equal(
            kernels.warming_rate(ts[None, :])[0], kernels.warming_rate(ts),
        )

    def test_warming_rate_rows_are_independent(self) -> None:
        rng = np.random.default_rng(20)
        panel = rng.normal(0.0, 6.0, (4, 30))
        got = kernels.warming_rate(panel)
        assert got.shape == panel.shape
        for i in range(panel.shape[0]):
            np.testing.assert_array_equal(got[i], kernels.warming_rate(panel[i]))

    def test_warming_rate_constant_row_is_zero_beside_a_varying_row(self) -> None:
        """The first-axis bug would give the constant row a nonzero rate."""
        panel = np.vstack([np.full(10, 5.0), np.arange(10.0) * 3.0])
        got = kernels.warming_rate(panel)
        assert np.all(got[0] == 0.0)
        assert np.all(got[1][1:] == 3.0)

    def test_single_step_panel_is_all_zero(self) -> None:
        got = kernels.warming_rate(np.array([[4.0], [9.0]]))
        assert got.shape == (2, 1)
        assert np.all(got == 0.0)
