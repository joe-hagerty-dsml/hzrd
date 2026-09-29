"""Pin-equivalence tests: flood kernels delegate to foundation canonicals.

Every wrapper in :mod:`hazard_platform.hazards.flood.kernels` must return
bit-identical output to the foundation kernel it wraps. If a wrapper ever
drifts into a private reimplementation, these fail.
"""

from __future__ import annotations

import numpy as np
import pytest

from hazard_platform.foundation.climatology import kernels as clim_kernels
from hazard_platform.foundation.energy_balance import kernels as eb_kernels
from hazard_platform.foundation.hydrology import kernels as hydro_kernels
from hazard_platform.foundation.phase import kernels as phase_kernels
from hazard_platform.foundation.temporal import rolling as temporal_rolling
from hazard_platform.foundation.terrain import kernels as terrain_kernels
from hazard_platform.hazards.flood import kernels


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(20240728)


class TestPhaseDelegation:
    """Section 2 wrappers -> foundation.phase."""

    def test_wet_bulb_matches_foundation(self, rng):
        t = rng.uniform(-10.0, 25.0, 64)
        rh = rng.uniform(20.0, 100.0, 64)
        np.testing.assert_array_equal(
            kernels.wet_bulb_proxy(t, rh),
            phase_kernels.wet_bulb_proxy_stull(t, rh),
        )

    def test_liquid_and_snow_fraction_match_foundation(self, rng):
        t_wet = rng.uniform(-8.0, 8.0, 64)
        f_liq = kernels.liquid_fraction(t_wet, t_phase_c=0.5, slope=2.0)
        np.testing.assert_array_equal(
            f_liq,
            phase_kernels.liquid_fraction(t_wet, t_phase_c=0.5, slope=2.0),
        )
        np.testing.assert_array_equal(
            kernels.snow_fraction(f_liq), phase_kernels.snow_fraction(f_liq),
        )

    def test_phase_split_conserves_precipitation_mass(self, rng):
        """``P_liq + SWE == P`` - the foundation partition is exhaustive."""
        precip = rng.uniform(0.0, 60.0, 64)
        f_liq = kernels.liquid_fraction(
            rng.uniform(-6.0, 6.0, 64), t_phase_c=0.5, slope=2.0,
        )
        f_snow = kernels.snow_fraction(f_liq)
        np.testing.assert_allclose(
            kernels.liquid_precipitation(precip, f_liq)
            + kernels.snowfall_swe(precip, f_snow),
            precip, rtol=1e-12, atol=1e-12,
        )

    def test_rain_on_snow_matches_foundation(self, rng):
        f_liq = rng.uniform(0.0, 1.0, 64)
        state = rng.uniform(0.0, 1.0, 64)
        np.testing.assert_array_equal(
            kernels.rain_on_snow_support(f_liq, state),
            phase_kernels.rain_on_snow_support(f_liq, state),
        )


class TestEnergyBalanceDelegation:
    """Section 3 wrapper -> foundation.energy_balance."""

    def test_melt_support_matches_foundation(self, rng):
        t_surf = rng.uniform(-10.0, 20.0, 64)
        rad = rng.uniform(0.0, 1.0, 64)
        np.testing.assert_array_equal(
            kernels.melt_support(
                t_surf, radiation_norm=rad, temp_scale_c=5.0, rad_weight=0.3,
            ),
            eb_kernels.melt_support(
                t_surf, radiation_norm=rad, temp_scale_c=5.0, rad_weight=0.3,
            ),
        )


class TestHydrologyDelegation:
    """Sections 4-6 wrappers -> foundation.hydrology."""

    def test_runoff_chain_matches_foundation(self, rng):
        hsg = np.array(["A", "B", "C", "D"] * 8, dtype=object)
        slope = rng.uniform(0.0, 20.0, 32)
        sat = rng.uniform(0.0, 1.0, 32)
        water = rng.uniform(0.0, 80.0, 32)
        hsg_to_base = {"A": 0.10, "B": 0.25, "C": 0.40, "D": 0.55}

        coef = kernels.runoff_coefficient(
            hsg=hsg, slope_deg=slope, saturation=sat,
            hsg_to_base=hsg_to_base, base_default=0.30,
            slope_factor=0.01, saturation_factor=0.35,
        )
        np.testing.assert_array_equal(
            coef,
            hydro_kernels.runoff_coefficient(
                hsg=hsg, slope_deg=slope, saturation=sat,
                hsg_to_base=hsg_to_base, base_default=0.30,
                slope_factor=0.01, saturation_factor=0.35,
            ),
        )
        runoff = kernels.surface_runoff(water, coef)
        np.testing.assert_array_equal(
            runoff, hydro_kernels.surface_runoff(water, coef),
        )
        np.testing.assert_array_equal(
            kernels.effective_precipitation(water, runoff),
            hydro_kernels.effective_precipitation(water, runoff),
        )

    def test_infiltration_and_storage_match_foundation(self, rng):
        p_eff = rng.uniform(0.0, 50.0, 32)
        i_cap = rng.uniform(5.0, 60.0, 32)
        remaining = rng.uniform(0.0, 120.0, 32)
        np.testing.assert_array_equal(
            kernels.actual_infiltration(
                p_eff_mm=p_eff, i_cap_mm=i_cap, capacity_remaining_mm=remaining,
            ),
            hydro_kernels.actual_infiltration(
                p_eff_mm=p_eff, i_cap_mm=i_cap, capacity_remaining_mm=remaining,
            ),
        )
        awc = rng.uniform(0.0, 250.0, 32)
        np.testing.assert_array_equal(
            kernels.storage_capacity(awc), hydro_kernels.storage_capacity(awc),
        )

    def test_antecedent_and_persistence_use_the_PARTIAL_foundation_kernels(
        self, rng,
    ):
        """Both feed the antecedent-wetness term, so spin-up must be defined.

        A plain trailing window is NaN for its first ``window - 1`` samples,
        which the composite reads as no antecedent rain. The steady state is
        unchanged, which the second pair of assertions pins.
        """
        precip = rng.uniform(0.0, 40.0, 90)
        sat = rng.uniform(0.0, 1.0, 90)
        np.testing.assert_array_equal(
            kernels.antecedent_precipitation(precip, 7),
            hydro_kernels.antecedent_precipitation_partial(precip, 7),
        )
        np.testing.assert_array_equal(
            kernels.wetness_persistence(sat, 14),
            hydro_kernels.wetness_persistence_partial(sat, 14),
        )
        np.testing.assert_array_equal(
            kernels.antecedent_precipitation(precip, 7)[6:],
            hydro_kernels.antecedent_precipitation(precip, 7)[6:],
        )
        np.testing.assert_array_equal(
            kernels.wetness_persistence(sat, 14)[13:],
            hydro_kernels.wetness_persistence(sat, 14)[13:],
        )

    def test_routing_proxies_match_foundation(self, rng):
        runoff = rng.uniform(0.0, 40.0, 32)
        accum = rng.uniform(1.0, 100.0, 32)
        slope = rng.uniform(0.0, 20.0, 32)
        twi = rng.uniform(2.0, 18.0, 32)

        flow = kernels.flow_concentration(runoff, accum)
        np.testing.assert_array_equal(
            flow, hydro_kernels.flow_concentration(runoff, accum),
        )
        np.testing.assert_array_equal(
            kernels.ponding_proxy(
                flow_concentration_mm=flow, slope_deg=slope, twi=twi,
            ),
            hydro_kernels.ponding_proxy(
                flow_concentration_mm=flow, slope_deg=slope, twi=twi,
            ),
        )

    def test_groundwater_series_matches_stepwise_foundation(self, rng):
        """The local series driver must reproduce the foundation recursion."""
        sat = rng.uniform(0.0, 1.0, 40)
        drain = rng.uniform(0.0, 30.0, 40)
        twi = rng.uniform(2.0, 18.0, 40)

        got = kernels.groundwater_series(sat, drain, twi, alpha=0.15, initial=0.0)

        expected = np.zeros(40)
        gw = np.array([0.0])
        for i in range(40):
            gw = hydro_kernels.shallow_groundwater_proxy(
                gw,
                saturation=sat[i:i + 1],
                drainage_mm=drain[i:i + 1],
                twi=twi[i:i + 1],
                alpha=0.15,
            )
            expected[i] = gw[0]
        np.testing.assert_array_equal(got, expected)


class TestTerrainDelegation:
    """Section 6 wrappers -> foundation.terrain."""

    def test_twi_matches_foundation(self, rng):
        accum = rng.uniform(1.0, 200.0, 32)
        slope = rng.uniform(0.0, 30.0, 32)
        np.testing.assert_array_equal(
            kernels.topographic_wetness_index(accum, slope, 0.01),
            terrain_kernels.topographic_wetness_index(accum, slope, 0.01),
        )

    def test_relief_position_matches_foundation(self, rng):
        elev = rng.uniform(0.0, 300.0, 32)
        np.testing.assert_array_equal(
            kernels.relief_position(elev, 100.0, 100.0),
            terrain_kernels.relief_position(elev, 100.0, 100.0),
        )


class TestTemporalDelegation:
    """Sections 7 + 10 wrappers -> foundation.temporal.rolling."""

    def test_rolling_water_input_uses_the_PARTIAL_sum(self, rng):
        """The burst screen reads these totals, so spin-up must be defined."""
        water = rng.uniform(0.0, 60.0, 90)
        np.testing.assert_array_equal(
            kernels.rolling_water_input(water, 3),
            temporal_rolling.rolling_sum_partial(water, window=3),
        )
        np.testing.assert_array_equal(
            kernels.rolling_water_input(water, 3)[2:],
            temporal_rolling.rolling_sum(water, window=3)[2:],
        )

    def test_peak_water_input_uses_the_PARTIAL_max(self, rng):
        """At the first sample the running peak is that sample, not NaN."""
        water = rng.uniform(0.0, 60.0, 90)
        np.testing.assert_array_equal(
            kernels.peak_water_input(water, 7),
            temporal_rolling.rolling_max_partial(water, window=7),
        )
        np.testing.assert_array_equal(
            kernels.peak_water_input(water, 7)[6:],
            temporal_rolling.rolling_max(water, window=7)[6:],
        )

    def test_chronic_functional_matches_foundation(self, rng):
        intensity = rng.uniform(0.0, 1.0, 90)
        np.testing.assert_array_equal(
            kernels.chronic_flood_functional(intensity, kappa=1.5),
            temporal_rolling.rolling_cumulative_exposure(intensity, exponent=1.5),
        )


class TestClimatologyDelegation:
    """Section 11 wrappers -> foundation.climatology."""

    def test_climatology_anomaly_percentile_match_foundation(self, rng):
        values = rng.uniform(0.0, 1.0, 120)
        months = np.tile(np.arange(1, 13, dtype=np.int32), 10)

        clim = kernels.monthly_climatology(values, months)
        assert clim == clim_kernels.monthly_climatology_dict(values, months)
        np.testing.assert_array_equal(
            kernels.anomaly(values, months, clim),
            clim_kernels.anomaly_from_dict(values, months, clim),
        )
        np.testing.assert_array_equal(
            kernels.empirical_percentile_rank(values),
            clim_kernels.empirical_percentile_rank_100(values),
        )
