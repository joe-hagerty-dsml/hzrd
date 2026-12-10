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

    def test_subzero_no_melt_however_sunny(self) -> None:
        """What ``test_subzero_no_melt`` above could not see.

        It feeds ``radiation_norm=0.0`` - the only term that could break
        the gate is set to zero - so it passed throughout the period when
        radiation was added UNGATED and this kernel melted snow five
        degrees below freezing. A test calibrated around the defect it
        appears to cover.
        """
        out = kernels.melt_support(
            np.array([-5.0, -0.5, -20.0]), radiation_norm=np.ones(3),
            temp_scale_c=5.0, rad_weight=0.5,
        )
        assert out.tolist() == [0.0, 0.0, 0.0]

    def test_radiation_still_melts_an_isothermal_pack_at_zero(self) -> None:
        """The gate is a STEP, not a ramp, and this is why.

        A snowpack at 0 C melts readily under sun. Damping radiation to
        nothing as the temperature approached freezing would under-predict
        spring radiative melt, which is the regime that matters most.
        """
        out = kernels.melt_support(
            np.array([0.0]), radiation_norm=np.array([1.0]),
            temp_scale_c=5.0, rad_weight=0.5,
        )
        assert out[0] == pytest.approx(0.5)

    def test_every_day_at_or_above_freezing_is_unchanged(self) -> None:
        """The fix moves ONLY the sub-freezing days.

        Above the gate the result is the original additive form, so any
        change in a scored model is attributable to sub-freezing days
        alone rather than to a reshaped response.
        """
        ts = np.array([0.0, 0.5, 1.0, 2.5, 5.0, 12.0])
        rn = np.array([0.0, 0.2, 0.5, 1.0, 1.0, 0.3])
        out = kernels.melt_support(
            ts, radiation_norm=rn, temp_scale_c=5.0, rad_weight=0.3,
        )
        original = np.clip(np.clip(ts / 5.0, 0.0, 1.0) + 0.3 * rn, 0.0, 1.0)
        assert out == pytest.approx(original)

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

    def test_frozen_ground_cannot_thaw_however_sunny(self) -> None:
        """THE GATE. Radiation is a modulator, not an independent source.

        This used to be ``0.5*temp_term + w_r*R + w_w*warming``, so a sunny
        day at -9 C scored 0.27 - and in frost heave a regime held below
        freezing for 240 days outranked one that actually thawed, 0.73 to
        1, on ``thaw_weakening_index``. Latent heat must be supplied at the
        melting point; below it the energy warms frozen soil instead.

        The sibling test ``test_subzero_no_melt`` looks like it covers this
        for ``melt_support`` and does not: it passes ``radiation_norm=0.0``,
        so the only term that could break the gate is set to zero.
        """
        out = kernels.thaw_support(
            t_surface_c=np.array([-9.0, -0.5, 0.0]),
            radiation_norm=np.ones(3),
            warming_rate_c_per_day=np.full(3, 3.0),
            temp_scale_c=8.0, rad_weight=0.3, warming_weight=0.2,
        )
        assert out.tolist() == [0.0, 0.0, 0.0]

    def test_the_ceiling_is_unchanged_at_full_forcing(self) -> None:
        """Gating must not cost the top of the range."""
        out = kernels.thaw_support(
            t_surface_c=np.array([8.0, 30.0]),
            radiation_norm=np.ones(2),
            warming_rate_c_per_day=np.full(2, 8.0),
            temp_scale_c=8.0, rad_weight=0.3, warming_weight=0.2,
        )
        assert out == pytest.approx([1.0, 1.0])

    def test_it_rises_monotonically_with_surface_temperature(self) -> None:
        out = kernels.thaw_support(
            t_surface_c=np.array([-2.0, 0.0, 1.0, 4.0, 8.0]),
            radiation_norm=np.full(5, 0.5),
            warming_rate_c_per_day=np.zeros(5),
            temp_scale_c=8.0, rad_weight=0.3, warming_weight=0.2,
        )
        assert np.all(np.diff(out) >= 0.0)
        assert out[0] == 0.0
        assert out[-1] > 0.0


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


@pytest.mark.unit
class TestWindChill:
    """NWS wind chill, the quantity the cold label is named for.

    Added because thermal's cold arm is scored against
    ``"Extreme Cold/Wind Chill"`` and the pipeline did not read wind at
    all, so it could not compute the thing the label names. Expected
    values come from the published 2001 NWS/MSC formulation and its table,
    not from this implementation.
    """

    def test_it_matches_the_published_table(self) -> None:
        """-5 C at 30 km/h is -13 C in the NWS table.

        The anchor for the whole function: a value quoted from outside this
        codebase, so a transcription error in the coefficients cannot pass.
        """
        got = kernels.wind_chill_c(np.array([-5.0]), np.array([30.0 / 3.6]))
        assert got[0] == pytest.approx(-13.0, abs=0.05)

    def test_a_second_point_against_the_formula(self) -> None:
        """-20 C at 50 km/h is -35.40 C.

        Unlike the table anchor above this is the formula evaluated by
        hand, so it guards the arithmetic rather than the coefficients. It
        is here because my first guess at this value was -33 and the TEST
        was wrong, not the kernel - worth keeping the real number written
        down next to the one that can actually catch a transcription
        error.
        """
        got = kernels.wind_chill_c(np.array([-20.0]), np.array([50.0 / 3.6]))
        assert got[0] == pytest.approx(-35.40, abs=0.01)

    def test_wind_makes_it_colder_not_warmer(self) -> None:
        got = kernels.wind_chill_c(
            np.array([-10.0, -10.0, -10.0]),
            np.array([2.0, 6.0, 15.0]),
        )
        assert np.all(np.diff(got) < 0)

    def test_calm_air_returns_the_air_temperature(self) -> None:
        """OUTSIDE THE DOMAIN THE REGRESSION IS WRONG-SIGNED.

        At 0 C and 1 km/h the formula gives +1.75 C - warmer than the air
        it is chilling - because the constant stops being outweighed by
        the ``-11.37*V^0.16`` term. The published convention is to report
        the air temperature there, which is also the only safe answer.
        """
        got = kernels.wind_chill_c(
            np.array([0.0, -10.0]), np.array([0.0, 0.2]),
        )
        assert got.tolist() == [0.0, -10.0]

    def test_mild_air_returns_the_air_temperature(self) -> None:
        """The formula is fitted for T <= 10 C."""
        got = kernels.wind_chill_c(np.array([15.0, 25.0]), np.full(2, 10.0))
        assert got.tolist() == [15.0, 25.0]

    def test_it_never_reports_a_warming_anywhere(self) -> None:
        """Belt and braces over the domain test.

        A quantity named for a chill must not report a warming, so there
        is a hard ``minimum`` against the air temperature as well as the
        domain guard - swept here across the whole plausible range rather
        than trusting the two bounds to be exhaustive.
        """
        t = np.linspace(-45.0, 40.0, 60)
        for v in (0.0, 0.5, 1.3, 3.0, 10.0, 30.0):
            got = kernels.wind_chill_c(t, np.full_like(t, v))
            assert np.all(got <= t + 1e-9), v

    def test_a_nan_wind_does_not_propagate(self) -> None:
        """A missing wind must read as calm, not poison the column."""
        got = kernels.wind_chill_c(
            np.array([-10.0]), np.array([np.nan]),
        )
        assert got[0] == pytest.approx(-10.0)

    def test_the_bounds_are_a_domain_not_a_tuning_surface(self) -> None:
        """Recorded as an assertion so the intent survives.

        Widening them does not extend the model; it starts reporting
        numbers the regression was never fitted to.
        """
        assert kernels.WIND_CHILL_MAX_TEMP_C == 10.0
        assert kernels.WIND_CHILL_MIN_WIND_KMH == pytest.approx(4.8)
