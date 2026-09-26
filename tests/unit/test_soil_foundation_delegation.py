"""Proves the soil-saturation kernels delegate to foundation canonicals.

After Phase 3h the saturation ratio, temporal operators, cumulative
surplus, precipitation persistence, and exceedance count in
``hazards/soil/kernels.py`` are thin wrappers around foundation engines.
These tests pin equivalence.
"""

from __future__ import annotations

import numpy as np

from hazard_platform.foundation.hydrology import kernels as hydro_kernels
from hazard_platform.foundation.temporal import rolling as temporal_rolling
from hazard_platform.hazards.soil import kernels as soil_kernels


def test_saturation_ratio_matches_hydro_soil_saturation():
    rng = np.random.default_rng(20260512)
    storage = rng.uniform(0.0, 250.0, size=80)
    capacity = np.full_like(storage, 250.0)
    capacity[5] = 0.0  # exercise the div-by-zero guard
    np.testing.assert_array_equal(
        soil_kernels.saturation_ratio(storage, capacity),
        hydro_kernels.soil_saturation(storage, capacity),
    )


def test_rolling_primitives_match_foundation():
    rng = np.random.default_rng(2)
    x = rng.uniform(0.0, 1.0, size=120)
    np.testing.assert_array_equal(
        soil_kernels.rolling_mean(x, window=7),
        temporal_rolling.rolling_mean(x, window=7),
    )
    np.testing.assert_array_equal(
        soil_kernels.rolling_max(x, window=7),
        temporal_rolling.rolling_max(x, window=7),
    )


def test_rolling_std_matches_foundation_ddof0():
    rng = np.random.default_rng(3)
    x = rng.uniform(0.0, 1.0, size=120)
    np.testing.assert_allclose(
        soil_kernels.rolling_std(x, window=7),
        temporal_rolling.rolling_std(x, window=7, ddof=0),
        rtol=0, atol=0,
    )


def test_cumulative_surplus_uses_rolling_cumulative_exposure():
    rng = np.random.default_rng(4)
    theta = rng.uniform(0.0, 1.0, size=80)
    threshold = 0.65
    expected = temporal_rolling.rolling_cumulative_exposure(
        np.maximum(theta - threshold, 0.0), exponent=1.0,
    )
    np.testing.assert_allclose(
        soil_kernels.cumulative_surplus(theta, threshold),
        expected, rtol=0, atol=0,
    )


def test_precipitation_persistence_uses_the_PARTIAL_exceedance_count():
    """Must be the partial variant: the wet-day count feeds the index.

    Only the spin-up differs, which the second assertion pins.
    """
    rng = np.random.default_rng(5)
    precip = rng.uniform(0.0, 25.0, size=60)
    np.testing.assert_array_equal(
        soil_kernels.precipitation_persistence(precip, threshold_mm=1.0, window=7),
        temporal_rolling.rolling_exceedance_count_partial(
            precip, window=7, threshold=1.0,
        ),
    )
    np.testing.assert_array_equal(
        soil_kernels.precipitation_persistence(
            precip, threshold_mm=1.0, window=7,
        )[6:],
        temporal_rolling.rolling_exceedance_count(
            precip, window=7, threshold=1.0,
        )[6:],
    )


def test_rolling_exceedance_count_uses_rolling_sum_over_float_indicator():
    rng = np.random.default_rng(6)
    indicator = rng.random(60) > 0.6
    np.testing.assert_array_equal(
        soil_kernels.rolling_exceedance_count(indicator, window=7),
        temporal_rolling.rolling_sum(indicator.astype(np.float64), window=7),
    )
