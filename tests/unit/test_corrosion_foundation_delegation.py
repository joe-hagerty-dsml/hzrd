"""Proves the corrosion kernels delegate to foundation canonicals.

After Phase 3e the temporal operators, the cumulative + chronic
functionals, and the wet-dry-cycle counter in
``hazards/corrosion/kernels.py`` are thin wrappers around foundation
engines. These tests pin equivalence so a future divergence trips a
clear failure.
"""

from __future__ import annotations

import numpy as np

from hazard_platform.foundation.moisture import kernels as moisture_kernels
from hazard_platform.foundation.temporal import rolling as temporal_rolling
from hazard_platform.hazards.corrosion import kernels as corr_kernels


def test_rolling_sum_matches_foundation():
    rng = np.random.default_rng(20260512)
    x = rng.uniform(0.0, 1.0, size=120)
    np.testing.assert_array_equal(
        corr_kernels.rolling_sum(x, window=7),
        temporal_rolling.rolling_sum(x, window=7),
    )


def test_rolling_mean_matches_foundation():
    rng = np.random.default_rng(2)
    x = rng.uniform(0.0, 1.0, size=120)
    np.testing.assert_array_equal(
        corr_kernels.rolling_mean(x, window=7),
        temporal_rolling.rolling_mean(x, window=7),
    )


def test_cumulative_exposure_uses_rolling_cumulative():
    rng = np.random.default_rng(3)
    c_base = rng.uniform(0.0, 1.0, size=80)
    expected = temporal_rolling.rolling_cumulative_exposure(c_base, exponent=1.0)
    np.testing.assert_allclose(
        corr_kernels.cumulative_exposure(c_base), expected, rtol=0, atol=0,
    )


def test_chronic_corrosion_functional_uses_cumulative_exposure():
    rng = np.random.default_rng(4)
    c_base = rng.uniform(-0.1, 1.0, size=80)  # include negatives
    kappa = 1.5
    expected = temporal_rolling.rolling_cumulative_exposure(
        np.maximum(np.nan_to_num(c_base, nan=0.0), 0.0), exponent=kappa,
    )
    np.testing.assert_allclose(
        corr_kernels.chronic_corrosion_functional(c_base, kappa=kappa),
        expected, rtol=0, atol=0,
    )


def test_wet_dry_cycle_count_uses_the_PARTIAL_moisture_kernel():
    """Must be the partial variant: the count feeds the composite index.

    A plain trailing count is NaN through spin-up, the composite reads that
    as zero cycles, and the index steps on the day the window fills. The
    steady state is unchanged, which the second assertion pins.
    """
    rng = np.random.default_rng(5)
    wet = rng.random(60) > 0.6
    np.testing.assert_array_equal(
        corr_kernels.wet_dry_cycle_count(wet, window=7),
        moisture_kernels.wet_dry_cycle_count_partial(
            wet.astype(np.float64), window=7,
        ),
    )
    # Only the spin-up differs from the plain kernel.
    np.testing.assert_array_equal(
        corr_kernels.wet_dry_cycle_count(wet, window=7)[6:],
        moisture_kernels.wet_dry_cycle_count(
            wet.astype(np.float64), window=7,
        )[6:],
    )
