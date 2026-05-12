"""Proves that the line_slap kernels delegate to foundation canonicals.

After Phase 3c the temporal operators and the chronic dynamic-release
functional in ``features/line_slap_support/kernels.py`` are thin wrappers
around ``foundation.temporal.rolling.*``. These tests pin equivalence so a
future divergence (e.g., a subtle NaN-policy change in either
implementation) trips a clear failure.
"""

from __future__ import annotations

import numpy as np

from hazard_platform.features.line_slap_support import kernels as ls_kernels
from hazard_platform.foundation.temporal import rolling as temporal_rolling


def _arr() -> np.ndarray:
    rng = np.random.default_rng(20260512)
    return rng.uniform(0.0, 1.0, size=120)


def test_rolling_mean_matches_foundation():
    x = _arr()
    np.testing.assert_array_equal(
        ls_kernels.rolling_mean(x, window=7),
        temporal_rolling.rolling_mean(x, window=7),
    )


def test_rolling_max_matches_foundation():
    x = _arr()
    np.testing.assert_array_equal(
        ls_kernels.rolling_max(x, window=7),
        temporal_rolling.rolling_max(x, window=7),
    )


def test_rolling_sum_matches_foundation():
    x = _arr()
    np.testing.assert_array_equal(
        ls_kernels.rolling_sum(x, window=7),
        temporal_rolling.rolling_sum(x, window=7),
    )


def test_rolling_exceedance_count_matches_foundation():
    x = _arr()
    np.testing.assert_array_equal(
        ls_kernels.rolling_exceedance_count(x, window=7, threshold=0.3),
        temporal_rolling.rolling_exceedance_count(x, window=7, threshold=0.3),
    )


def test_chronic_functional_uses_rolling_cumulative_exposure():
    """``chronic_line_slap_functional(x, kappa) == rolling_cumulative_exposure(max(x,0), kappa)``."""
    rng = np.random.default_rng(13)
    x = rng.uniform(-0.1, 1.0, size=80)
    kappa = 1.5
    expected = temporal_rolling.rolling_cumulative_exposure(
        np.maximum(np.nan_to_num(x, nan=0.0), 0.0), exponent=kappa,
    )
    np.testing.assert_allclose(
        ls_kernels.chronic_line_slap_functional(x, kappa=kappa),
        expected, rtol=0, atol=0,
    )
