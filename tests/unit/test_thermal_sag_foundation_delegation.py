"""Proves the thermal sag kernels delegate to foundation canonicals.

Thermal Sag is a Phase-E greenfield hazard, so it consumes foundation
physics from the start. These tests pin the equivalence so a future
divergence trips a clear failure instead of silently forking the shared
physics.

The heat-balance kernels - convection, radiation, solar gain, Joule heating
and the fixed-point temperature solve - plus the sag and clearance geometry
have no foundation counterpart and are deliberately local; their physics is
pinned in ``test_thermal_sag_pipeline.py``.
"""

from __future__ import annotations

import numpy as np
import pytest

from hazard_platform.foundation.climatology import kernels as clim_kernels
from hazard_platform.foundation.energy_balance import kernels as eb_kernels
from hazard_platform.foundation.temporal import rolling as temporal_rolling
from hazard_platform.foundation.terrain import kernels as terrain_kernels
from hazard_platform.hazards.thermal_sag import kernels


@pytest.mark.unit
class TestEnergyBalanceDelegation:
    def test_mean_temperature_and_diurnal_range(self) -> None:
        rng = np.random.default_rng(1)
        tn = rng.uniform(-20.0, 30.0, 60)
        tx = tn + rng.uniform(1.0, 16.0, 60)
        np.testing.assert_array_equal(
            kernels.mean_temperature(tn, tx), eb_kernels.mean_temperature(tn, tx),
        )
        np.testing.assert_array_equal(
            kernels.diurnal_range(tn, tx), eb_kernels.diurnal_range(tn, tx),
        )

    def test_net_radiation_proxy(self) -> None:
        rng = np.random.default_rng(2)
        n = 40
        args = {
            "albedo": np.full(n, 0.2),
            "t_mean_c": rng.uniform(0.0, 35.0, n),
            "humidity_proxy": rng.random(n),
            "absorbed_fraction": 0.7,
            "longwave_temperature_coef": 0.5,
            "longwave_humidity_coef": 0.2,
        }
        sw = rng.uniform(50.0, 1000.0, n)
        np.testing.assert_array_equal(
            kernels.net_radiation_proxy(sw, **args),
            eb_kernels.net_radiation_proxy(sw, **args),
        )


@pytest.mark.unit
class TestTerrainDelegation:
    def test_roughness_length(self) -> None:
        table = {11: 0.0002, 41: 1.0, 82: 0.05}
        classes = np.array([11, 41, 82, 99])
        np.testing.assert_array_equal(
            kernels.roughness_length(classes, table, 0.1),
            terrain_kernels.roughness_length(classes, table, 0.1),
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
            temporal_rolling.rolling_exceedance_count(
                x, window=30, threshold=2.0,
            ),
        )

    def test_sag_exceedance_days_delegates_to_the_partial_counter(self) -> None:
        """Must be the PARTIAL variant, not the plain one.

        The plain counter is NaN through spin-up, reads as zero exceedances
        in the composite, and steps the index up 0.095 on the day the
        30-day window first fills.
        """
        rng = np.random.default_rng(11)
        sag = rng.random(120) * 1.5
        np.testing.assert_array_equal(
            kernels.sag_exceedance_days(sag, 30, 0.5),
            temporal_rolling.rolling_exceedance_count_partial(sag, 30, 0.5),
        )

    def test_chronic_functional_matches_cumulative_exposure(self) -> None:
        rng = np.random.default_rng(4)
        fav = rng.random(120)
        np.testing.assert_array_equal(
            kernels.chronic_sag_functional(fav, 1.5),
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
