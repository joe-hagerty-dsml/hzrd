"""Proves the wind fatigue kernels delegate to foundation canonicals.

Wind-Induced Fatigue is a Phase-E greenfield hazard, so it consumes
foundation physics from the start. These tests pin the equivalence so a
future divergence trips a clear failure instead of silently forking the
shared physics.

The aeolian kernels - shedding frequency, excitation window, turbulence
suppression, bending strain, endurance-limited damage - have no foundation
counterpart and are deliberately local; their physics is pinned in
``test_wind_fatigue_pipeline.py``.
"""

from __future__ import annotations

import numpy as np
import pytest

from hazard_platform.foundation.climatology import kernels as clim_kernels
from hazard_platform.foundation.energy_balance import kernels as eb_kernels
from hazard_platform.foundation.temporal import rolling as temporal_rolling
from hazard_platform.foundation.terrain import kernels as terrain_kernels
from hazard_platform.hazards.wind_fatigue import kernels


@pytest.mark.unit
class TestTerrainDelegation:
    def test_roughness_length(self) -> None:
        table = {11: 0.0002, 41: 1.0, 82: 0.05}
        classes = np.array([11, 41, 82, 99])
        np.testing.assert_array_equal(
            kernels.roughness_length(classes, table, 0.1),
            terrain_kernels.roughness_length(classes, table, 0.1),
        )

    def test_wind_shelter(self) -> None:
        exposure = np.linspace(0.0, 1.0, 20)
        np.testing.assert_array_equal(
            kernels.wind_shelter(exposure), terrain_kernels.wind_shelter(exposure),
        )


@pytest.mark.unit
class TestEnergyBalanceDelegation:
    def test_mean_temperature_and_diurnal_range(self) -> None:
        rng = np.random.default_rng(1)
        tn = rng.uniform(-25.0, 25.0, 60)
        tx = tn + rng.uniform(1.0, 14.0, 60)
        np.testing.assert_array_equal(
            kernels.mean_temperature(tn, tx), eb_kernels.mean_temperature(tn, tx),
        )
        np.testing.assert_array_equal(
            kernels.diurnal_range(tn, tx), eb_kernels.diurnal_range(tn, tx),
        )


@pytest.mark.unit
class TestTemporalAndClimatologyDelegation:
    def test_rolling_operators(self) -> None:
        rng = np.random.default_rng(2)
        x = rng.random(200) * 10.0
        np.testing.assert_array_equal(
            kernels.rolling_mean(x, 7), temporal_rolling.rolling_mean(x, window=7),
        )
        np.testing.assert_array_equal(
            kernels.rolling_sum(x, 30), temporal_rolling.rolling_sum(x, window=30),
        )
        np.testing.assert_array_equal(
            kernels.rolling_max(x, 30), temporal_rolling.rolling_max(x, window=30),
        )
        np.testing.assert_array_equal(
            kernels.rolling_std(x, 3), temporal_rolling.rolling_std(x, window=3),
        )
        np.testing.assert_array_equal(
            kernels.rolling_exceedance_count(x, 30, 5.0),
            temporal_rolling.rolling_exceedance_count(
                x, window=30, threshold=5.0,
            ),
        )

    def test_chronic_functional_matches_cumulative_exposure(self) -> None:
        rng = np.random.default_rng(3)
        fav = rng.random(120)
        np.testing.assert_array_equal(
            kernels.chronic_fatigue_functional(fav, 1.5),
            temporal_rolling.rolling_cumulative_exposure(fav, exponent=1.5),
        )

    def test_chronic_functional_is_not_the_miner_sum(self) -> None:
        """Two different accumulators, deliberately.

        ``chronic_fatigue_functional`` is the platform's shared
        chronic-exposure functional on the favorability signal.
        ``accumulate_damage`` is the engineering Miner sum on bending
        strain. Conflating them would put an unbounded S-N sum through a
        fractional exponent.
        """
        fav = np.full(10, 0.5)
        chronic = kernels.chronic_fatigue_functional(fav, 1.5)
        miner = np.cumsum(np.full(10, 0.5))
        assert not np.allclose(chronic, miner)

    def test_climatology_dict_and_panel_forms(self) -> None:
        rng = np.random.default_rng(4)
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
