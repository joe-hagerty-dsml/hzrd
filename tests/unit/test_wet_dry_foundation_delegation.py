"""Proves the wet-dry cycling kernels delegate to foundation canonicals.

Wet-Dry Cycling is a Phase-E greenfield hazard, so it consumes foundation
physics from the start. These tests pin the equivalence so a future
divergence trips a clear failure instead of silently forking the shared
physics.

Note what is *not* asserted here: the amplitude-resolved cycle accounting
has no foundation counterpart and is deliberately local. Its relationship
to the foundation binary counter - which it is meant to replace for the
soil term while still consuming for the surface term - is pinned in
``test_wet_dry_pipeline.py`` instead.
"""

from __future__ import annotations

import numpy as np
import pytest

from hazard_platform.foundation.climatology import kernels as clim_kernels
from hazard_platform.foundation.energy_balance import kernels as eb_kernels
from hazard_platform.foundation.hydrology import kernels as hydro_kernels
from hazard_platform.foundation.moisture import kernels as moisture_kernels
from hazard_platform.foundation.soil_state import kernels as soil_state_kernels
from hazard_platform.foundation.temporal import rolling as temporal_rolling
from hazard_platform.hazards.wet_dry import kernels


@pytest.mark.unit
class TestHydrologyDelegation:
    def test_storage_capacity_and_saturation(self) -> None:
        awc = np.array([40.0, 150.0, 250.0])
        np.testing.assert_array_equal(
            kernels.storage_capacity(awc), hydro_kernels.storage_capacity(awc),
        )
        capacity = hydro_kernels.storage_capacity(awc)
        storage = np.array([10.0, 75.0, 200.0])
        np.testing.assert_array_equal(
            kernels.soil_saturation(storage, capacity),
            hydro_kernels.soil_saturation(storage, capacity),
        )

    def test_infiltration_drainage_and_et(self) -> None:
        args = {
            "p_eff_mm": np.array([0.0, 8.0, 40.0]),
            "i_cap_mm": np.array([35.0, 35.0, 35.0]),
            "capacity_remaining_mm": np.array([100.0, 5.0, 0.0]),
        }
        np.testing.assert_array_equal(
            kernels.actual_infiltration(**args),
            hydro_kernels.actual_infiltration(**args),
        )
        storage = np.array([50.0, 120.0, 200.0])
        fc = np.array([97.5, 97.5, 97.5])
        np.testing.assert_array_equal(
            kernels.drainage_above_field_capacity(
                storage, field_capacity_mm=fc, k_drain=0.2,
            ),
            hydro_kernels.drainage_above_field_capacity(
                storage, field_capacity_mm=fc, k_drain=0.2,
            ),
        )
        et0, sat = np.array([1.0, 4.0, 7.0]), np.array([0.1, 0.5, 0.9])
        np.testing.assert_array_equal(
            kernels.actual_evapotranspiration(et0, sat),
            hydro_kernels.actual_evapotranspiration(et0, sat),
        )


@pytest.mark.unit
class TestMoistureDelegation:
    def test_wetness_indicator_and_time_of_wetness(self) -> None:
        rng = np.random.default_rng(1)
        rh = rng.uniform(20.0, 100.0, 90)
        precip = rng.gamma(0.5, 6.0, 90) * (rng.random(90) < 0.4)
        np.testing.assert_array_equal(
            kernels.wetness_indicator(
                rh, precip,
                rh_wet_threshold_pct=80.0, precip_wet_threshold_mm=0.2,
            ),
            moisture_kernels.wetness_indicator(
                rh, precip,
                rh_wet_threshold_pct=80.0, precip_wet_threshold_mm=0.2,
            ),
        )
        wetness = moisture_kernels.wetness_indicator(
            rh, precip, rh_wet_threshold_pct=80.0, precip_wet_threshold_mm=0.2,
        )
        # The PARTIAL variant: TOW feeds the favorability composite, so a
        # NaN spin-up propagates into the index.
        np.testing.assert_array_equal(
            kernels.time_of_wetness(wetness, 30),
            moisture_kernels.time_of_wetness_partial(wetness, 30),
        )
        np.testing.assert_array_equal(
            kernels.time_of_wetness(wetness, 30)[29:],
            moisture_kernels.time_of_wetness(wetness, 30)[29:],
        )

    def test_surface_cycle_count_is_the_foundation_counter(self) -> None:
        """The naive baseline is consumed, not reimplemented.

        In its PARTIAL form: the count feeds the material term, and a NaN
        spin-up would read as zero cycles for the first 89 days.
        """
        rng = np.random.default_rng(2)
        wetness = (rng.random(120) < 0.4).astype(np.float64)
        np.testing.assert_array_equal(
            kernels.wet_dry_cycle_count(wetness, 90),
            moisture_kernels.wet_dry_cycle_count_partial(wetness, 90),
        )
        np.testing.assert_array_equal(
            kernels.wet_dry_cycle_count(wetness, 90)[89:],
            moisture_kernels.wet_dry_cycle_count(wetness, 90)[89:],
        )

    def test_drying_rate_and_retention(self) -> None:
        rng = np.random.default_rng(3)
        n = 60
        dry_args = {
            "vpd_kpa": rng.uniform(0.0, 3.0, n),
            "wind_mps": rng.uniform(0.0, 12.0, n),
            "sw_in_w_m2": rng.uniform(10.0, 400.0, n),
            "t_surface_c": rng.uniform(-5.0, 35.0, n),
            "vpd_coef": 1.2, "wind_coef": 0.6, "radiation_coef": 0.8,
            "temp_coef": 0.5, "intercept": -1.2,
        }
        np.testing.assert_array_equal(
            kernels.drying_rate_proxy(**dry_args),
            moisture_kernels.drying_rate_proxy(**dry_args),
        )
        ret_args = {
            "wetness": rng.random(n),
            "rh_pct": rng.uniform(20.0, 100.0, n),
            "wind_mps": rng.uniform(0.0, 12.0, n),
            "sw_in_w_m2": rng.uniform(10.0, 400.0, n),
            "canopy_fraction": rng.random(n),
            "canopy_weight": 0.2,
        }
        np.testing.assert_array_equal(
            kernels.surface_retention(**ret_args),
            moisture_kernels.surface_retention(**ret_args),
        )


@pytest.mark.unit
class TestSoilStateDelegation:
    def test_shrink_swell_susceptibility(self) -> None:
        clay = np.linspace(0.0, 0.7, 40)
        np.testing.assert_array_equal(
            kernels.shrink_swell_susceptibility(
                clay, clay_threshold=0.2, clay_scale=0.3,
            ),
            soil_state_kernels.shrink_swell_susceptibility(
                clay, clay_threshold=0.2, clay_scale=0.3,
            ),
        )

    def test_moisture_cycle_amplitude_uses_the_PARTIAL_variant(self) -> None:
        """The amplitude carries c4_amplitude in the index.

        The plain form is NaN for 89 days on the default window, the
        composite reads that as zero amplitude, and the index steps 0.157 on
        the day the window fills. The steady state is unchanged.
        """
        rng = np.random.default_rng(4)
        sat = rng.random(200)
        np.testing.assert_array_equal(
            kernels.moisture_cycle_amplitude(sat, window=90),
            soil_state_kernels.moisture_cycle_amplitude_partial(
                sat, window=90,
            ),
        )
        np.testing.assert_array_equal(
            kernels.moisture_cycle_amplitude(sat, window=90)[89:],
            soil_state_kernels.moisture_cycle_amplitude(sat, window=90)[89:],
        )


@pytest.mark.unit
class TestEnergyBalanceDelegation:
    def test_mean_temperature(self) -> None:
        rng = np.random.default_rng(5)
        tn = rng.uniform(-10.0, 25.0, 50)
        tx = tn + rng.uniform(2.0, 14.0, 50)
        np.testing.assert_array_equal(
            kernels.mean_temperature(tn, tx), eb_kernels.mean_temperature(tn, tx),
        )

    def test_reference_et_hargreaves(self) -> None:
        rng = np.random.default_rng(6)
        n = 50
        tn = rng.uniform(-5.0, 20.0, n)
        tx = tn + rng.uniform(4.0, 16.0, n)
        args = {
            "t_mean_c": (tn + tx) / 2,
            "t_min_c": tn,
            "t_max_c": tx,
            "extraterrestrial_radiation_mj_m2_day": np.full(n, 22.0),
        }
        np.testing.assert_array_equal(
            kernels.reference_et_hargreaves(**args),
            eb_kernels.reference_et_hargreaves(**args),
        )


@pytest.mark.unit
class TestTemporalAndClimatologyDelegation:
    def test_rolling_operators(self) -> None:
        rng = np.random.default_rng(7)
        x = rng.random(200)
        np.testing.assert_array_equal(
            kernels.rolling_sum(x, 30), temporal_rolling.rolling_sum(x, window=30),
        )
        np.testing.assert_array_equal(
            kernels.rolling_mean(x, 7), temporal_rolling.rolling_mean(x, window=7),
        )
        np.testing.assert_array_equal(
            kernels.rolling_max(x, 90), temporal_rolling.rolling_max(x, window=90),
        )

    def test_chronic_functional_matches_cumulative_exposure(self) -> None:
        rng = np.random.default_rng(8)
        fav = rng.random(120)
        np.testing.assert_array_equal(
            kernels.chronic_wet_dry_functional(fav, 1.5),
            temporal_rolling.rolling_cumulative_exposure(fav, exponent=1.5),
        )

    def test_climatology_dict_and_panel_forms(self) -> None:
        rng = np.random.default_rng(9)
        months = np.array([(i % 12) + 1 for i in range(240)], dtype=np.int64)
        values = rng.random(240)
        assert kernels.monthly_climatology(values, months) == (
            clim_kernels.monthly_climatology_dict(values, months)
        )
        np.testing.assert_array_equal(
            kernels.empirical_percentile_rank(values),
            clim_kernels.empirical_percentile_rank_100(values),
        )
        panel = rng.random((4, 240))
        np.testing.assert_array_equal(
            kernels.monthly_climatology_panel(panel, months),
            clim_kernels.monthly_climatology_panel(panel, months),
        )
        np.testing.assert_array_equal(
            kernels.empirical_percentile_rank_panel(panel),
            clim_kernels.empirical_percentile_rank_100_panel(panel),
        )
