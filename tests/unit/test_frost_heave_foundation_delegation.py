"""Proves the frost heave kernels delegate to foundation canonicals.

Frost Heave is a Phase-E greenfield hazard, so it consumes foundation
physics from the start rather than being retrofitted. These tests pin
the equivalence, so a future divergence - someone "fixing" a wrapper by
reimplementing it - trips a clear failure instead of silently forking
the shared physics.
"""

from __future__ import annotations

import numpy as np
import pytest

from hazard_platform.foundation.climatology import kernels as clim_kernels
from hazard_platform.foundation.energy_balance import kernels as eb_kernels
from hazard_platform.foundation.hydrology import kernels as hydro_kernels
from hazard_platform.foundation.phase import kernels as phase_kernels
from hazard_platform.foundation.soil_state import kernels as soil_state_kernels
from hazard_platform.foundation.temporal import rolling as temporal_rolling
from hazard_platform.foundation.terrain import kernels as terrain_kernels
from hazard_platform.hazards.frost_heave import kernels


@pytest.mark.unit
class TestEnergyBalanceDelegation:
    def test_mean_temperature_and_diurnal_range(self) -> None:
        rng = np.random.default_rng(1)
        tn = rng.uniform(-25.0, 10.0, 80)
        tx = tn + rng.uniform(1.0, 14.0, 80)
        np.testing.assert_array_equal(
            kernels.mean_temperature(tn, tx), eb_kernels.mean_temperature(tn, tx),
        )
        np.testing.assert_array_equal(
            kernels.diurnal_range(tn, tx), eb_kernels.diurnal_range(tn, tx),
        )

    def test_surface_temperature_proxy(self) -> None:
        rng = np.random.default_rng(2)
        n = 50
        args = {
            "radiation_norm": rng.random(n),
            "solar_exposure": rng.random(n),
            "wind_cooling": rng.random(n),
            "wetness_cooling": rng.random(n),
            "land_cover_modifier": np.zeros(n),
            "b1": 2.0, "b2": 1.5, "b3": 1.0, "b4": 0.8, "b5": 0.5,
        }
        t_mean = rng.uniform(-20.0, 15.0, n)
        np.testing.assert_array_equal(
            kernels.surface_temperature_proxy(t_mean, **args),
            eb_kernels.surface_temperature_proxy(t_mean, **args),
        )

    def test_warming_rate_and_thaw_support(self) -> None:
        rng = np.random.default_rng(3)
        ts = rng.uniform(-15.0, 15.0, 60)
        np.testing.assert_array_equal(
            kernels.warming_rate(ts), eb_kernels.warming_rate(ts),
        )
        rad = rng.random(60)
        wr = eb_kernels.warming_rate(ts)
        np.testing.assert_array_equal(
            kernels.thaw_support(
                ts, radiation_norm=rad, warming_rate_c_per_day=wr,
                temp_scale_c=8.0, rad_weight=0.3, warming_weight=0.2,
            ),
            eb_kernels.thaw_support(
                ts, radiation_norm=rad, warming_rate_c_per_day=wr,
                temp_scale_c=8.0, rad_weight=0.3, warming_weight=0.2,
            ),
        )

    def test_freeze_thaw_transition_support(self) -> None:
        rng = np.random.default_rng(4)
        ts = rng.uniform(-10.0, 10.0, 90)
        np.testing.assert_array_equal(
            kernels.freeze_thaw_transition_support(ts, sigma_c=2.0),
            eb_kernels.freeze_thaw_transition_support(ts, sigma_c=2.0),
        )


@pytest.mark.unit
class TestSoilStateDelegation:
    def test_frost_susceptibility(self) -> None:
        rng = np.random.default_rng(5)
        silt, clay = rng.random(40), rng.random(40) * 0.5
        np.testing.assert_array_equal(
            kernels.frost_susceptibility(
                silt_fraction=silt, clay_fraction=clay,
                silt_weight=0.85, clay_weight=0.30,
            ),
            soil_state_kernels.frost_susceptibility(
                silt_fraction=silt, clay_fraction=clay,
                silt_weight=0.85, clay_weight=0.30,
            ),
        )

    def test_frozen_state_support(self) -> None:
        rng = np.random.default_rng(6)
        t, sat = rng.uniform(-15.0, 10.0, 40), rng.random(40)
        np.testing.assert_array_equal(
            kernels.frozen_state_support(
                soil_temp_c=t, saturation=sat, temp_slope=1.5,
            ),
            soil_state_kernels.frozen_state_support(
                soil_temp_c=t, saturation=sat, temp_slope=1.5,
            ),
        )

    def test_moisture_cycle_amplitude_uses_the_PARTIAL_variant(self) -> None:
        """Must be the partial variant: the amplitude feeds the index.

        The plain form is NaN for its first ``window - 1`` samples, the
        composite reads that as zero amplitude, and the index steps on the
        day the window fills. Only the spin-up differs.
        """
        rng = np.random.default_rng(7)
        sat = rng.random(60)
        np.testing.assert_array_equal(
            kernels.moisture_cycle_amplitude(sat, window=30),
            soil_state_kernels.moisture_cycle_amplitude_partial(sat, window=30),
        )
        np.testing.assert_array_equal(
            kernels.moisture_cycle_amplitude(sat, window=30)[29:],
            soil_state_kernels.moisture_cycle_amplitude(sat, window=30)[29:],
        )


@pytest.mark.unit
class TestHydrologyDelegation:
    def test_storage_capacity_and_saturation(self) -> None:
        awc = np.array([40.0, 150.0, 250.0])
        np.testing.assert_array_equal(
            kernels.storage_capacity(awc), hydro_kernels.storage_capacity(awc),
        )
        storage = np.array([10.0, 75.0, 200.0])
        capacity = hydro_kernels.storage_capacity(awc)
        np.testing.assert_array_equal(
            kernels.soil_saturation(storage, capacity),
            hydro_kernels.soil_saturation(storage, capacity),
        )

    def test_shallow_groundwater_proxy(self) -> None:
        gw = np.array([0.1, 0.5, 0.9])
        args = {
            "saturation": np.array([0.2, 0.6, 0.95]),
            "drainage_mm": np.array([0.0, 5.0, 20.0]),
            "twi": np.array([4.0, 8.0, 12.0]),
            "alpha": 0.1,
        }
        np.testing.assert_array_equal(
            kernels.shallow_groundwater_proxy(gw, **args),
            hydro_kernels.shallow_groundwater_proxy(gw, **args),
        )


@pytest.mark.unit
class TestPhaseTerrainAndTemporalDelegation:
    def test_wet_bulb_and_liquid_fraction(self) -> None:
        rng = np.random.default_rng(8)
        t, rh = rng.uniform(-10.0, 20.0, 50), rng.uniform(30.0, 100.0, 50)
        np.testing.assert_array_equal(
            kernels.wet_bulb_proxy_stull(t, rh),
            phase_kernels.wet_bulb_proxy_stull(t, rh),
        )
        tw = phase_kernels.wet_bulb_proxy_stull(t, rh)
        np.testing.assert_array_equal(
            kernels.liquid_fraction(tw, t_phase_c=1.0, slope=0.6),
            phase_kernels.liquid_fraction(tw, t_phase_c=1.0, slope=0.6),
        )

    def test_topographic_wetness_index(self) -> None:
        fa = np.array([5.0, 40.0, 300.0])
        slope = np.array([0.5, 3.0, 18.0])
        np.testing.assert_array_equal(
            kernels.topographic_wetness_index(fa, slope, 0.01),
            terrain_kernels.topographic_wetness_index(fa, slope, 0.01),
        )

    def test_rolling_operators(self) -> None:
        rng = np.random.default_rng(9)
        x = rng.random(120)
        np.testing.assert_array_equal(
            kernels.rolling_sum(x, 30), temporal_rolling.rolling_sum(x, window=30),
        )
        np.testing.assert_array_equal(
            kernels.rolling_mean(x, 7), temporal_rolling.rolling_mean(x, window=7),
        )
        np.testing.assert_array_equal(
            kernels.rolling_exceedance_count(x, 30, 0.25),
            temporal_rolling.rolling_exceedance_count(x, window=30, threshold=0.25),
        )

    def test_air_freezing_index_matches_rolling_sum_on_full_windows(self) -> None:
        """Equal to the foundation rolling sum once a full window exists.

        It deliberately diverges *before* that: rolling_sum returns NaN
        for the first ``window - 1`` samples, which on a single-winter
        record would leave the freezing index undefined exactly when the
        cold days arrive. See the kernel's docstring.
        """
        rng = np.random.default_rng(10)
        fdd = rng.random(200) * 10.0
        afi = kernels.air_freezing_index(fdd, 60)
        rolled = temporal_rolling.rolling_sum(fdd, 60)
        np.testing.assert_allclose(afi[59:], rolled[59:])

    def test_air_freezing_index_accumulates_partial_windows(self) -> None:
        rng = np.random.default_rng(13)
        fdd = rng.random(200) * 10.0
        afi = kernels.air_freezing_index(fdd, 60)
        assert np.isnan(temporal_rolling.rolling_sum(fdd, 60)[9])
        assert afi[9] == pytest.approx(fdd[:10].sum())
        assert not np.isnan(afi).any()

    def test_chronic_functional_matches_cumulative_exposure(self) -> None:
        rng = np.random.default_rng(11)
        fav = rng.random(100)
        np.testing.assert_array_equal(
            kernels.chronic_frost_heave_functional(fav, 1.5),
            temporal_rolling.rolling_cumulative_exposure(fav, exponent=1.5),
        )


@pytest.mark.unit
class TestClimatologyDelegation:
    def test_dict_and_panel_forms_match_foundation(self) -> None:
        rng = np.random.default_rng(12)
        months = np.array([(i % 12) + 1 for i in range(120)], dtype=np.int64)
        values = rng.random(120)
        assert kernels.monthly_climatology(values, months) == (
            clim_kernels.monthly_climatology_dict(values, months)
        )
        np.testing.assert_array_equal(
            kernels.empirical_percentile_rank(values),
            clim_kernels.empirical_percentile_rank_100(values),
        )
        panel = rng.random((4, 120))
        np.testing.assert_array_equal(
            kernels.monthly_climatology_panel(panel, months),
            clim_kernels.monthly_climatology_panel(panel, months),
        )
        np.testing.assert_array_equal(
            kernels.empirical_percentile_rank_panel(panel),
            clim_kernels.empirical_percentile_rank_100_panel(panel),
        )
