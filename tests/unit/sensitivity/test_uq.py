"""Tests for the Monte-Carlo UQ harness."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hazard_platform.sensitivity.parameters import (
    HazardParameterManifest,
    ParameterSpec,
)
from hazard_platform.sensitivity.uq import (
    UQConfig,
    monte_carlo,
    summarize,
    variance_shares,
)


def _toy_manifest() -> HazardParameterManifest:
    return HazardParameterManifest(
        hazard_key="toy",
        output_col="H",
        parameters=(
            ParameterSpec("x", "met", baseline=10.0, low=1.0, high=20.0,
                          units="u", description="x"),
            ParameterSpec("y", "support", baseline=4.0, low=0.0, high=10.0,
                          units="u", description="y"),
        ),
    )


def _toy_runner(met: pd.DataFrame, sup: pd.DataFrame) -> pd.DataFrame:
    # H_cell = 3 * mean(x) + 1 * mean(y); aggregate later picks the mean.
    h = 3.0 * met["x"].to_numpy() + 1.0 * sup["y"].to_numpy()
    return pd.DataFrame({"H": h})


@pytest.fixture()
def inputs() -> tuple[pd.DataFrame, pd.DataFrame]:
    met = pd.DataFrame({"x": np.full(10, 10.0)})
    sup = pd.DataFrame({"y": np.full(10, 4.0)})
    return met, sup


@pytest.mark.unit
def test_monte_carlo_produces_n_samples(inputs) -> None:
    met, sup = inputs
    cfg = UQConfig(n_samples=25, sigma_frac=0.1, seed=0)
    samples = monte_carlo(_toy_manifest(), _toy_runner, met, sup, config=cfg)
    assert len(samples) == 25
    assert {"sample_id", "H", "x", "y"} <= set(samples.columns)


@pytest.mark.unit
def test_multiplicative_perturbation_preserves_baseline_mean(inputs) -> None:
    """A 0-sigma run should reproduce the baseline H exactly for every sample."""
    met, sup = inputs
    cfg = UQConfig(n_samples=8, sigma_frac=0.0, seed=1)
    samples = monte_carlo(_toy_manifest(), _toy_runner, met, sup, config=cfg)
    # Baseline H = 3*10 + 1*4 = 34
    np.testing.assert_allclose(samples["H"].to_numpy(), 34.0)


@pytest.mark.unit
def test_perturbed_H_has_real_variance(inputs) -> None:
    met, sup = inputs
    cfg = UQConfig(n_samples=80, sigma_frac=0.20, seed=2)
    samples = monte_carlo(_toy_manifest(), _toy_runner, met, sup, config=cfg)
    s = summarize(samples)
    assert s["H_std"] > 0.0
    assert s["H_p05"] < s["H_p50"] < s["H_p95"]


@pytest.mark.unit
def test_variance_shares_ranks_dominant_param_first(inputs) -> None:
    met, sup = inputs
    cfg = UQConfig(n_samples=200, sigma_frac=0.15, seed=3)
    samples = monte_carlo(_toy_manifest(), _toy_runner, met, sup, config=cfg)
    shares = variance_shares(samples, _toy_manifest())
    # For H = 3x + y with similar sigma_frac on both, x should dominate.
    assert shares.iloc[0]["parameter"] == "x"
    assert shares["share_pct"].sum() == pytest.approx(100.0)


@pytest.mark.unit
def test_summarize_returns_empty_for_empty_frame() -> None:
    assert summarize(pd.DataFrame(columns=["H"])) == {}
