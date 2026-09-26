"""Proves the thermal kernels delegate to foundation canonicals.

After Phase 3d the core-derived quantities, temporal operators, and
chronic functionals in ``hazards/thermal/kernels.py`` are thin wrappers
around foundation engines. These tests pin equivalence so a future
divergence trips a clear failure.
"""

from __future__ import annotations

import numpy as np

from hazard_platform.foundation.energy_balance import kernels as eb_kernels
from hazard_platform.foundation.temporal import rolling as temporal_rolling
from hazard_platform.hazards.thermal import kernels as thermal_kernels


def test_mean_temperature_matches_foundation():
    rng = np.random.default_rng(20260512)
    tn = rng.uniform(-15.0, 20.0, size=100)
    tx = tn + rng.uniform(2.0, 12.0, size=100)
    np.testing.assert_array_equal(
        thermal_kernels.mean_temperature(tn, tx),
        eb_kernels.mean_temperature(tn, tx),
    )


def test_diurnal_range_clipped_around_foundation():
    """Thermal post-clips the foundation signed diff to ``[0, clip_max]``."""
    rng = np.random.default_rng(11)
    tn = rng.uniform(-15.0, 20.0, size=100)
    tx = tn + rng.uniform(-5.0, 50.0, size=100)  # negatives + extremes
    expected = np.clip(eb_kernels.diurnal_range(tn, tx), 0.0, 40.0)
    np.testing.assert_array_equal(
        thermal_kernels.diurnal_range(tn, tx, clip_max=40.0), expected,
    )


def test_rolling_mean_sum_match_foundation():
    rng = np.random.default_rng(2)
    x = rng.uniform(0.0, 1.0, size=120)
    np.testing.assert_array_equal(
        thermal_kernels.rolling_mean(x, window=7),
        temporal_rolling.rolling_mean(x, window=7),
    )
    np.testing.assert_array_equal(
        thermal_kernels.rolling_sum(x, window=7),
        temporal_rolling.rolling_sum(x, window=7),
    )


def test_rolling_count_true_uses_the_PARTIAL_rolling_sum():
    """Must be the partial variant: these counts feed the composite index.

    A plain trailing count is NaN through spin-up, the composite reads that
    as zero hot days, and the index steps 0.27 on the day the 30-day window
    fills. The steady state is unchanged, which the second assertion pins.
    """
    rng = np.random.default_rng(3)
    indicator = rng.random(120) > 0.5
    np.testing.assert_array_equal(
        thermal_kernels.rolling_count_true(indicator, window=7),
        temporal_rolling.rolling_sum_partial(
            indicator.astype(np.float64), window=7,
        ),
    )
    np.testing.assert_array_equal(
        thermal_kernels.rolling_count_true(indicator, window=7)[6:],
        temporal_rolling.rolling_sum(
            indicator.astype(np.float64), window=7,
        )[6:],
    )


def test_chronic_cycle_functional_uses_cumulative_exposure():
    rng = np.random.default_rng(4)
    delta_t = rng.uniform(-2.0, 25.0, size=80)  # include negatives
    kappa = 1.3
    expected = temporal_rolling.rolling_cumulative_exposure(
        np.maximum(np.nan_to_num(delta_t, nan=0.0), 0.0), exponent=kappa,
    )
    np.testing.assert_allclose(
        thermal_kernels.chronic_cycle_functional(delta_t, kappa=kappa),
        expected, rtol=0, atol=0,
    )


def test_chronic_baseline_functional_uses_cumulative_exposure():
    rng = np.random.default_rng(5)
    t_base = rng.uniform(-0.1, 1.0, size=80)
    kappa = 1.5
    expected = temporal_rolling.rolling_cumulative_exposure(
        np.maximum(np.nan_to_num(t_base, nan=0.0), 0.0), exponent=kappa,
    )
    np.testing.assert_allclose(
        thermal_kernels.chronic_baseline_functional(t_base, kappa=kappa),
        expected, rtol=0, atol=0,
    )
