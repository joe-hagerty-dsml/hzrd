"""Proves the drought kernels delegate to foundation canonicals.

The drought hazard is a foundation-consuming greenfield model: ET0, CWD,
antecedent precipitation, wetness persistence, shrink-swell
susceptibility, rolling primitives, and the chronic exposure functional
all come from foundation. These tests pin-equivalence so any future
divergence in NaN policy or window semantics surfaces with a clear
failure.
"""

from __future__ import annotations

import numpy as np

from hazard_platform.foundation.energy_balance import kernels as eb_kernels
from hazard_platform.foundation.hydrology import kernels as hydro_kernels
from hazard_platform.foundation.soil_state import kernels as soil_state_kernels
from hazard_platform.foundation.temporal import rolling as temporal_rolling
from hazard_platform.hazards.drought import kernels as drought_kernels


def test_reference_et_hargreaves_matches_foundation():
    rng = np.random.default_rng(20260512)
    t_min = rng.uniform(-5.0, 20.0, size=60)
    t_max = t_min + rng.uniform(3.0, 15.0, size=60)
    t_mean = 0.5 * (t_min + t_max)
    ra = np.full(60, 22.0)
    np.testing.assert_array_equal(
        drought_kernels.reference_et_hargreaves(t_mean, t_min, t_max, ra),
        eb_kernels.reference_et_hargreaves(
            t_mean_c=t_mean, t_min_c=t_min, t_max_c=t_max,
            extraterrestrial_radiation_mj_m2_day=ra,
        ),
    )


def test_climatic_water_deficit_matches_foundation():
    rng = np.random.default_rng(2)
    et0 = rng.uniform(0.0, 10.0, size=60)
    p_eff = rng.uniform(0.0, 15.0, size=60)
    np.testing.assert_array_equal(
        drought_kernels.climatic_water_deficit(et0, p_eff),
        hydro_kernels.climatic_water_deficit(et0, p_eff),
    )


def test_antecedent_precipitation_matches_foundation():
    rng = np.random.default_rng(3)
    precip = rng.uniform(0.0, 25.0, size=120)
    np.testing.assert_array_equal(
        drought_kernels.antecedent_precipitation(precip, window=30),
        hydro_kernels.antecedent_precipitation(precip, window=30),
    )


def test_wetness_persistence_matches_foundation():
    rng = np.random.default_rng(4)
    saturation = rng.uniform(0.0, 1.0, size=120)
    np.testing.assert_array_equal(
        drought_kernels.wetness_persistence(saturation, window=30),
        hydro_kernels.wetness_persistence(saturation, window=30),
    )


def test_soil_dryness_persistence_is_complement_of_wetness():
    """``dryness = clip(1 - wetness, 0, 1)``."""
    rng = np.random.default_rng(5)
    saturation = rng.uniform(0.0, 1.0, size=120)
    wet = hydro_kernels.wetness_persistence(saturation, window=30)
    expected = np.clip(1.0 - wet, 0.0, 1.0)
    np.testing.assert_array_equal(
        drought_kernels.soil_dryness_persistence(saturation, window=30),
        expected,
    )


def test_cumulative_cwd_matches_rolling_sum():
    rng = np.random.default_rng(6)
    cwd = rng.uniform(0.0, 8.0, size=200)
    np.testing.assert_array_equal(
        drought_kernels.cumulative_cwd(cwd, window=90),
        temporal_rolling.rolling_sum(cwd, window=90),
    )


def test_shrink_swell_susceptibility_matches_foundation():
    clay = np.linspace(0.0, 0.6, 30)
    np.testing.assert_array_equal(
        drought_kernels.shrink_swell_susceptibility(
            clay, clay_threshold=0.18, clay_scale=0.45,
        ),
        soil_state_kernels.shrink_swell_susceptibility(
            clay, clay_threshold=0.18, clay_scale=0.45,
        ),
    )


def test_chronic_drought_functional_uses_rolling_cumulative_exposure():
    rng = np.random.default_rng(7)
    intensity = rng.uniform(-0.1, 1.0, size=120)  # include negatives
    kappa = 1.5
    expected = temporal_rolling.rolling_cumulative_exposure(
        np.maximum(np.nan_to_num(intensity, nan=0.0), 0.0), exponent=kappa,
    )
    np.testing.assert_allclose(
        drought_kernels.chronic_drought_functional(intensity, kappa=kappa),
        expected, rtol=0, atol=0,
    )


def test_windowed_deficit_uses_rolling_sum_on_p_minus_pet():
    rng = np.random.default_rng(8)
    p = rng.uniform(0.0, 20.0, size=200)
    pet = rng.uniform(0.0, 12.0, size=200)
    np.testing.assert_array_equal(
        drought_kernels.windowed_deficit(p, pet, window=90),
        temporal_rolling.rolling_sum(p - pet, window=90),
    )
