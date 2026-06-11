"""Tests for the Sobol-index sensitivity analysis."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hazard_platform.sensitivity.parameters import (
    HazardParameterManifest, ParameterSpec,
)
from hazard_platform.sensitivity.sobol import SobolConfig, sobol_indices


def _additive_runner(met: pd.DataFrame, sup: pd.DataFrame) -> pd.DataFrame:
    """H = 3 * mean(x) + mean(y); the two effects are independent."""
    h = 3.0 * met["x"].to_numpy() + 1.0 * sup["y"].to_numpy()
    return pd.DataFrame({"H": h})


def _interaction_runner(met: pd.DataFrame, sup: pd.DataFrame) -> pd.DataFrame:
    """H = mean(x) * mean(y); pure interaction so S1 should be small for both."""
    h = met["x"].to_numpy() * sup["y"].to_numpy()
    return pd.DataFrame({"H": h})


def _toy_manifest() -> HazardParameterManifest:
    return HazardParameterManifest(
        hazard_key="toy",
        output_col="H",
        parameters=(
            ParameterSpec("x", "met", baseline=5.0, low=1.0, high=10.0, units="u", description=""),
            ParameterSpec("y", "support", baseline=2.0, low=1.0, high=5.0, units="u", description=""),
        ),
    )


@pytest.fixture()
def inputs() -> tuple[pd.DataFrame, pd.DataFrame]:
    met = pd.DataFrame({"x": np.full(8, 5.0)})
    sup = pd.DataFrame({"y": np.full(8, 2.0)})
    return met, sup


@pytest.mark.unit
def test_sobol_returns_two_rows_with_S1_and_ST(inputs) -> None:
    met, sup = inputs
    cfg = SobolConfig(n_base=20, seed=0)
    df = sobol_indices(_toy_manifest(), _additive_runner, met, sup, config=cfg)
    assert len(df) == 2
    assert {"parameter", "S1", "ST", "interaction"} <= set(df.columns)


@pytest.mark.unit
def test_sobol_indices_within_unit_interval(inputs) -> None:
    met, sup = inputs
    cfg = SobolConfig(n_base=20, seed=1)
    df = sobol_indices(_toy_manifest(), _additive_runner, met, sup, config=cfg)
    assert (df["S1"] >= 0).all() and (df["S1"] <= 1).all()
    assert (df["ST"] >= 0).all() and (df["ST"] <= 1).all()


@pytest.mark.unit
def test_additive_runner_has_small_interaction(inputs) -> None:
    """For a purely additive runner, ST - S1 should be near zero for both params."""
    met, sup = inputs
    cfg = SobolConfig(n_base=80, seed=2)
    df = sobol_indices(_toy_manifest(), _additive_runner, met, sup, config=cfg)
    # The Saltelli estimator is noisy at small N; allow a modest margin.
    assert df["interaction"].max() < 0.2


@pytest.mark.unit
def test_interaction_runner_has_nonzero_interaction(inputs) -> None:
    """For H = x * y, the interaction term should be detectably non-zero."""
    met, sup = inputs
    cfg = SobolConfig(n_base=120, seed=3)
    df = sobol_indices(_toy_manifest(), _interaction_runner, met, sup, config=cfg)
    assert df["interaction"].max() > 0.05
