"""Proves the salt spray kernels delegate to foundation canonicals.

Salt Spray is a Phase-E greenfield hazard, so it consumes foundation
physics from the start. These tests pin the equivalence so a future
divergence trips a clear failure instead of silently forking the shared
physics.

The generation, transport and deposition kernels have no foundation
counterpart and are deliberately local; their physics is pinned in
``test_salt_spray_pipeline.py``.
"""

from __future__ import annotations

import numpy as np
import pytest

from hazard_platform.foundation.climatology import kernels as clim_kernels
from hazard_platform.foundation.energy_balance import kernels as eb_kernels
from hazard_platform.foundation.moisture import kernels as moisture_kernels
from hazard_platform.foundation.temporal import rolling as temporal_rolling
from hazard_platform.foundation.terrain import kernels as terrain_kernels
from hazard_platform.hazards.salt_spray import kernels


@pytest.mark.unit
class TestTerrainDelegation:
    def test_coastal_exposure(self) -> None:
        distance = np.array([0.0, 2.0, 10.0, 40.0])
        np.testing.assert_array_equal(
            kernels.coastal_exposure(distance, 0.05),
            terrain_kernels.coastal_exposure(distance, 0.05),
        )

    def test_wind_shelter(self) -> None:
        exposure = np.linspace(0.0, 1.0, 20)
        np.testing.assert_array_equal(
            kernels.wind_shelter(exposure), terrain_kernels.wind_shelter(exposure),
        )

    def test_open_water_fraction_from_nlcd(self) -> None:
        classes = np.array([11, 21, 41, 90, 95, 82])
        np.testing.assert_array_equal(
            kernels.open_water_fraction_from_nlcd(classes),
            terrain_kernels.open_water_fraction_from_nlcd(classes),
        )


@pytest.mark.unit
class TestMoistureDelegation:
    def test_wetness_indicator_and_time_of_wetness(self) -> None:
        rng = np.random.default_rng(1)
        rh = rng.uniform(20.0, 100.0, 120)
        precip = rng.gamma(0.5, 6.0, 120) * (rng.random(120) < 0.35)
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
        # The PARTIAL variant: time of wetness gates the flashover term, so
        # a NaN spin-up blanked it for the first month.
        np.testing.assert_array_equal(
            kernels.time_of_wetness(wetness, 30),
            moisture_kernels.time_of_wetness_partial(wetness, 30),
        )
        np.testing.assert_array_equal(
            kernels.time_of_wetness(wetness, 30)[29:],
            moisture_kernels.time_of_wetness(wetness, 30)[29:],
        )

    def test_surface_retention(self) -> None:
        rng = np.random.default_rng(2)
        n = 60
        args = {
            "wetness": rng.random(n),
            "rh_pct": rng.uniform(20.0, 100.0, n),
            "wind_mps": rng.uniform(0.0, 25.0, n),
            "sw_in_w_m2": rng.uniform(10.0, 400.0, n),
            "canopy_fraction": rng.random(n),
            "canopy_weight": 0.2,
        }
        np.testing.assert_array_equal(
            kernels.surface_retention(**args),
            moisture_kernels.surface_retention(**args),
        )


@pytest.mark.unit
class TestEnergyBalanceDelegation:
    def test_mean_temperature(self) -> None:
        rng = np.random.default_rng(3)
        tn = rng.uniform(-10.0, 25.0, 50)
        tx = tn + rng.uniform(2.0, 14.0, 50)
        np.testing.assert_array_equal(
            kernels.mean_temperature(tn, tx), eb_kernels.mean_temperature(tn, tx),
        )


@pytest.mark.unit
class TestTemporalAndClimatologyDelegation:
    def test_rolling_operators(self) -> None:
        rng = np.random.default_rng(4)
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
        np.testing.assert_array_equal(
            kernels.rolling_exceedance_count(x, 30, 0.5),
            temporal_rolling.rolling_exceedance_count(
                x, window=30, threshold=0.5,
            ),
        )

    def test_chronic_functional_matches_cumulative_exposure(self) -> None:
        rng = np.random.default_rng(5)
        fav = rng.random(120)
        np.testing.assert_array_equal(
            kernels.chronic_salt_functional(fav, 1.5),
            temporal_rolling.rolling_cumulative_exposure(fav, exponent=1.5),
        )

    def test_climatology_dict_and_panel_forms(self) -> None:
        rng = np.random.default_rng(6)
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
