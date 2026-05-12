"""Proves the wet-snow kernels delegate to foundation canonicals.

After Phase 3g the two Gaussian sub-signals, the temporal operators, and
the chronic functional in ``hazards/snow/kernels.py`` are thin wrappers
around foundation engines. These tests pin equivalence.
"""

from __future__ import annotations

import numpy as np

from hazard_platform.foundation.phase import kernels as phase_kernels
from hazard_platform.foundation.temporal import rolling as temporal_rolling
from hazard_platform.hazards.snow import kernels as snow_kernels


def test_wet_snow_temp_band_uses_near_freezing_support():
    rng = np.random.default_rng(20260512)
    t_mean = rng.uniform(-10.0, 10.0, size=80)
    t_wet = 0.5
    sigma = 1.5
    expected = phase_kernels.near_freezing_support(t_mean - t_wet, sigma_c=sigma)
    np.testing.assert_allclose(
        snow_kernels.wet_snow_temp_band(t_mean, t_wet=t_wet, sigma=sigma),
        np.clip(expected, 0.0, 1.0),
        rtol=0, atol=1e-12,
    )


def test_snow_density_factor_uses_near_freezing_support():
    rng = np.random.default_rng(2)
    t_mean = rng.uniform(-10.0, 10.0, size=80)
    rh = rng.uniform(30.0, 100.0, size=80)
    t_ref = 0.0
    t_sigma = 5.0
    temp_factor = phase_kernels.near_freezing_support(
        t_mean - t_ref, sigma_c=t_sigma,
    )
    expected = np.clip(temp_factor * np.clip(rh / 100.0, 0.0, 1.0), 0.0, 1.0)
    np.testing.assert_allclose(
        snow_kernels.snow_density_factor(
            t_mean, rh, t_ref=t_ref, t_sigma=t_sigma,
        ),
        expected, rtol=0, atol=1e-12,
    )


def test_rolling_primitives_match_foundation():
    rng = np.random.default_rng(3)
    x = rng.uniform(0.0, 1.0, size=120)
    np.testing.assert_array_equal(
        snow_kernels.rolling_sum(x, window=7),
        temporal_rolling.rolling_sum(x, window=7),
    )
    np.testing.assert_array_equal(
        snow_kernels.rolling_mean(x, window=7),
        temporal_rolling.rolling_mean(x, window=7),
    )
    np.testing.assert_array_equal(
        snow_kernels.rolling_max(x, window=7),
        temporal_rolling.rolling_max(x, window=7),
    )


def test_rolling_exceedance_count_matches_foundation():
    rng = np.random.default_rng(4)
    x = rng.uniform(0.0, 1.0, size=120)
    np.testing.assert_array_equal(
        snow_kernels.rolling_exceedance_count(x, window=7, threshold=0.3),
        temporal_rolling.rolling_exceedance_count(x, window=7, threshold=0.3),
    )


def test_chronic_snow_functional_uses_cumulative_exposure():
    rng = np.random.default_rng(5)
    s_base = rng.uniform(-0.1, 1.0, size=80)
    kappa = 1.5
    expected = temporal_rolling.rolling_cumulative_exposure(
        np.maximum(np.nan_to_num(s_base, nan=0.0), 0.0), exponent=kappa,
    )
    np.testing.assert_allclose(
        snow_kernels.chronic_snow_functional(s_base, kappa=kappa),
        expected, rtol=0, atol=0,
    )
