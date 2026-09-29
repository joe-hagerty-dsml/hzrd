"""Tests for the peaks-over-threshold + GPD extreme-value module."""

from __future__ import annotations

import numpy as np
import pytest

from hazard_platform.sensitivity.extremes import (
    fit_gpd, peaks_over_threshold, return_level_curve, return_levels,
)


@pytest.mark.unit
def test_peaks_over_threshold_picks_top_quantile() -> None:
    series = np.arange(1, 101)  # 1..100
    exc, u = peaks_over_threshold(series, quantile=0.95)
    assert u == pytest.approx(95.05, abs=0.5)
    # Roughly the top 5% — exact count depends on quantile alignment.
    assert 4 <= len(exc) <= 6


@pytest.mark.unit
def test_fit_gpd_returns_finite_parameters_for_synthetic_data() -> None:
    rng = np.random.default_rng(0)
    # GPD-shaped tail: exponential with rate 1 above a known threshold.
    series = np.concatenate([
        rng.uniform(0, 1, size=950),
        1.0 + rng.exponential(scale=1.0, size=50),
    ])
    fit = fit_gpd(series, threshold_quantile=0.95)
    assert np.isfinite(fit.shape)
    assert fit.scale > 0
    assert fit.threshold > 0
    assert fit.rate > 0
    assert fit.n_exceedances >= 5


@pytest.mark.unit
def test_return_levels_monotonically_increase() -> None:
    rng = np.random.default_rng(2)
    series = np.concatenate([
        rng.uniform(0, 1, size=950),
        1.0 + rng.exponential(scale=1.0, size=50),
    ])
    fit = fit_gpd(series, threshold_quantile=0.95)
    df = return_levels(fit, [2, 5, 10, 25, 50, 100], obs_per_year=365)
    levels = df["return_level"].to_numpy()
    assert np.all(np.diff(levels) > 0)  # 100-yr > 50-yr > … > 2-yr


@pytest.mark.unit
def test_return_level_curve_end_to_end() -> None:
    rng = np.random.default_rng(3)
    series = rng.gamma(shape=2, scale=1.0, size=1500)
    fit, df = return_level_curve(series, threshold_quantile=0.9)
    assert fit.scale > 0
    assert {"return_period_years", "return_level"} <= set(df.columns)
    assert len(df) == 6  # default 2, 5, 10, 25, 50, 100


@pytest.mark.unit
def test_too_few_exceedances_returns_nan_levels() -> None:
    series = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    fit = fit_gpd(series, threshold_quantile=0.95)
    assert fit.n_exceedances < 5
    df = return_levels(fit, [10, 25], obs_per_year=365)
    assert df["return_level"].isna().all()
