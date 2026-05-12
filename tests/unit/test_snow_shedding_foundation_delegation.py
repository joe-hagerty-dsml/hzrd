"""Proves that the snow_shedding kernels delegate to foundation canonicals.

After Phase 3b the temporal operators and the chronic-release functional in
``features/snow_shedding/kernels.py`` are thin wrappers around
``foundation.temporal.rolling.*``. These tests pin equivalence so a future
divergence (e.g., a subtle NaN-policy change in either implementation)
trips a clear failure.
"""

from __future__ import annotations

import numpy as np

from hazard_platform.features.snow_shedding import kernels as shed_kernels
from hazard_platform.foundation.temporal import rolling as temporal_rolling


def _arr() -> np.ndarray:
    rng = np.random.default_rng(20260511)
    return rng.uniform(0.0, 1.0, size=120)


def test_rolling_mean_matches_foundation():
    x = _arr()
    np.testing.assert_array_equal(
        shed_kernels.rolling_mean(x, window=7),
        temporal_rolling.rolling_mean(x, window=7),
    )


def test_rolling_max_matches_foundation():
    x = _arr()
    np.testing.assert_array_equal(
        shed_kernels.rolling_max(x, window=7),
        temporal_rolling.rolling_max(x, window=7),
    )


def test_rolling_sum_matches_foundation():
    x = _arr()
    np.testing.assert_array_equal(
        shed_kernels.rolling_sum(x, window=7),
        temporal_rolling.rolling_sum(x, window=7),
    )


def test_rolling_exceedance_count_matches_foundation():
    x = _arr()
    np.testing.assert_array_equal(
        shed_kernels.rolling_exceedance_count(x, window=7, threshold=0.3),
        temporal_rolling.rolling_exceedance_count(x, window=7, threshold=0.3),
    )


def test_chronic_functional_uses_rolling_cumulative_exposure():
    """``chronic_shedding_functional(x, kappa) == rolling_cumulative_exposure(max(x,0), kappa)``."""
    rng = np.random.default_rng(11)
    x = rng.uniform(-0.1, 1.0, size=80)  # include a few negatives
    kappa = 1.5
    expected = temporal_rolling.rolling_cumulative_exposure(
        np.maximum(np.nan_to_num(x, nan=0.0), 0.0), exponent=kappa,
    )
    np.testing.assert_allclose(
        shed_kernels.chronic_shedding_functional(x, kappa=kappa),
        expected, rtol=0, atol=0,
    )
