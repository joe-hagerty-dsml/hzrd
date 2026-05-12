"""Proves the ice kernels delegate to foundation canonicals.

After Phase 3f the Gaussian core of ``freezing_opportunity``, the temporal
operators, and the chronic functional in ``hazards/ice/kernels.py`` are
thin wrappers around foundation engines. These tests pin equivalence.
"""

from __future__ import annotations

import numpy as np

from hazard_platform.foundation.phase import kernels as phase_kernels
from hazard_platform.foundation.temporal import rolling as temporal_rolling
from hazard_platform.hazards.ice import kernels as ice_kernels


def test_freezing_opportunity_gaussian_uses_near_freezing_support():
    """Without boosts, ``freezing_opportunity`` is a shifted ``near_freezing_support``."""
    rng = np.random.default_rng(20260512)
    t_mean = rng.uniform(-15.0, 15.0, size=60)
    # All-positive T to disable both boost terms
    t_min = np.full_like(t_mean, 5.0)
    t_max = np.full_like(t_mean, 15.0)
    t0 = 1.5
    sigma = 2.5
    expected = phase_kernels.near_freezing_support(t_mean - t0, sigma_c=sigma)
    np.testing.assert_allclose(
        ice_kernels.freezing_opportunity(
            t_mean, t_min, t_max, t0=t0, sigma=sigma,
            cross_boost=0.0, straddle_boost=0.0,
        ),
        np.clip(expected, 0.0, 1.0),
        rtol=0, atol=1e-12,
    )


def test_rolling_primitives_match_foundation():
    rng = np.random.default_rng(2)
    x = rng.uniform(0.0, 1.0, size=120)
    np.testing.assert_array_equal(
        ice_kernels.rolling_sum(x, window=7),
        temporal_rolling.rolling_sum(x, window=7),
    )
    np.testing.assert_array_equal(
        ice_kernels.rolling_mean(x, window=7),
        temporal_rolling.rolling_mean(x, window=7),
    )
    np.testing.assert_array_equal(
        ice_kernels.rolling_max(x, window=7),
        temporal_rolling.rolling_max(x, window=7),
    )


def test_rolling_exceedance_count_matches_foundation():
    rng = np.random.default_rng(3)
    x = rng.uniform(0.0, 1.0, size=120)
    np.testing.assert_array_equal(
        ice_kernels.rolling_exceedance_count(x, window=7, threshold=0.3),
        temporal_rolling.rolling_exceedance_count(x, window=7, threshold=0.3),
    )


def test_chronic_icing_functional_uses_cumulative_exposure():
    rng = np.random.default_rng(4)
    i_base = rng.uniform(-0.1, 1.0, size=80)
    kappa = 1.5
    expected = temporal_rolling.rolling_cumulative_exposure(
        np.maximum(np.nan_to_num(i_base, nan=0.0), 0.0), exponent=kappa,
    )
    np.testing.assert_allclose(
        ice_kernels.chronic_icing_functional(i_base, kappa=kappa),
        expected, rtol=0, atol=0,
    )
