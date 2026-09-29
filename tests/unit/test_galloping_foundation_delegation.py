"""Proves the galloping kernels delegate to foundation canonicals.

Galloping Support is a Phase-E greenfield hazard, so it consumes foundation
physics from the start. These tests pin the equivalence so a future
divergence trips a clear failure instead of silently forking the shared
physics.

The aerodynamic kernels - ice eccentricity, the Den Hartog stability
margin, the crosswind component and excitation window, the onset gate, the
amplitude and phase-contact geometry - have no foundation counterpart and
are deliberately local; their physics is pinned in
``test_galloping_pipeline.py``.
"""

from __future__ import annotations

import numpy as np
import pytest

from hazard_platform.foundation.climatology import kernels as clim_kernels
from hazard_platform.foundation.energy_balance import kernels as eb_kernels
from hazard_platform.foundation.phase import kernels as phase_kernels
from hazard_platform.foundation.temporal import rolling as temporal_rolling
from hazard_platform.foundation.terrain import kernels as terrain_kernels
from hazard_platform.hazards.galloping import kernels


@pytest.mark.unit
class TestEnergyBalanceDelegation:
    def test_mean_temperature_and_diurnal_range(self) -> None:
        rng = np.random.default_rng(1)
        tn = rng.uniform(-30.0, 10.0, 60)
        tx = tn + rng.uniform(1.0, 16.0, 60)
        np.testing.assert_array_equal(
            kernels.mean_temperature(tn, tx), eb_kernels.mean_temperature(tn, tx),
        )
        np.testing.assert_array_equal(
            kernels.diurnal_range(tn, tx), eb_kernels.diurnal_range(tn, tx),
        )


@pytest.mark.unit
class TestPhaseDelegation:
    def test_near_freezing_support(self) -> None:
        rng = np.random.default_rng(2)
        t = rng.uniform(-20.0, 10.0, 80)
        np.testing.assert_array_equal(
            kernels.near_freezing_support(t, sigma_c=2.0),
            phase_kernels.near_freezing_support(t, sigma_c=2.0),
        )


@pytest.mark.unit
class TestTerrainDelegation:
    def test_wind_shelter(self) -> None:
        exposure = np.array([-0.2, 0.0, 0.3, 0.7, 1.0, 1.4])
        np.testing.assert_array_equal(
            kernels.wind_shelter(exposure), terrain_kernels.wind_shelter(exposure),
        )


@pytest.mark.unit
class TestTemporalAndClimatologyDelegation:
    def test_rolling_operators(self) -> None:
        rng = np.random.default_rng(3)
        x = rng.random(200) * 5.0
        np.testing.assert_array_equal(
            kernels.rolling_mean(x, 7), temporal_rolling.rolling_mean(x, window=7),
        )
        np.testing.assert_array_equal(
            kernels.rolling_max(x, 30), temporal_rolling.rolling_max(x, window=30),
        )
        np.testing.assert_array_equal(
            kernels.rolling_sum(x, 30), temporal_rolling.rolling_sum(x, window=30),
        )
        np.testing.assert_array_equal(
            kernels.rolling_exceedance_count(x, 30, 2.0),
            temporal_rolling.rolling_exceedance_count(x, window=30, threshold=2.0),
        )

    def test_episode_days_delegates_to_the_partial_counter(self) -> None:
        """Must be the PARTIAL variant, not the plain one.

        The plain counter is NaN through spin-up, reads as zero episodes in
        the composite, and steps the index on the day the window fills.
        """
        rng = np.random.default_rng(12)
        onset = rng.random(120)
        np.testing.assert_array_equal(
            kernels.galloping_episode_days(onset, 30, 0.2),
            temporal_rolling.rolling_exceedance_count_partial(onset, 30, 0.2),
        )

    def test_chronic_functional_matches_cumulative_exposure(self) -> None:
        rng = np.random.default_rng(4)
        fav = rng.random(120)
        np.testing.assert_array_equal(
            kernels.chronic_galloping_functional(fav, 1.5),
            temporal_rolling.rolling_cumulative_exposure(fav, exponent=1.5),
        )

    def test_climatology_dict_and_panel_forms(self) -> None:
        rng = np.random.default_rng(5)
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
