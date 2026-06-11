"""Tests for KeyDriverAnalysis (finite-difference partial derivatives)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hazard_platform.sensitivity.drivers import (
    KeyDriverAnalysis,
    build_cross_hazard_matrix,
)
from hazard_platform.sensitivity.parameters import (
    HazardParameterManifest,
    ParameterSpec,
)


def _linear_manifest() -> HazardParameterManifest:
    """A toy hazard H = 2*x + 0.5*y where x is met and y is support."""
    return HazardParameterManifest(
        hazard_key="toy",
        output_col="H",
        parameters=(
            ParameterSpec("x", "met", baseline=10.0, low=0.0, high=20.0,
                          units="u", description="x"),
            ParameterSpec("y", "support", baseline=4.0, low=0.0, high=10.0,
                          units="u", description="y"),
        ),
    )


def _linear_runner(met: pd.DataFrame, sup: pd.DataFrame) -> pd.DataFrame:
    """H_i = 2 * met.x_i + 0.5 * support.y_i; one row per cell."""
    return pd.DataFrame({"H": 2.0 * met["x"].to_numpy() + 0.5 * sup["y"].to_numpy()})


@pytest.fixture()
def linear_inputs() -> tuple[pd.DataFrame, pd.DataFrame]:
    met = pd.DataFrame({"x": np.full(8, 10.0)})
    sup = pd.DataFrame({"y": np.full(8, 4.0)})
    return met, sup


@pytest.mark.unit
def test_central_difference_matches_analytic_for_linear(linear_inputs) -> None:
    met, sup = linear_inputs
    sens, H0 = KeyDriverAnalysis(_linear_manifest(), _linear_runner).run(met, sup)
    # H0 = 2*10 + 0.5*4 = 22
    assert H0 == pytest.approx(22.0)
    by = sens.set_index("parameter")
    # dH/dx = 2, dH/dy = 0.5 exactly for a linear runner.
    assert by.loc["x", "dH_dx"] == pytest.approx(2.0)
    assert by.loc["y", "dH_dx"] == pytest.approx(0.5)
    # Elasticities: x*dH/dx / H = 10 * 2 / 22; y * 0.5 / 22 = 2 / 22
    assert by.loc["x", "elasticity"] == pytest.approx(20.0 / 22.0)
    assert by.loc["y", "elasticity"] == pytest.approx(2.0 / 22.0)


@pytest.mark.unit
def test_share_pct_sums_to_100(linear_inputs) -> None:
    met, sup = linear_inputs
    sens, _ = KeyDriverAnalysis(_linear_manifest(), _linear_runner).run(met, sup)
    assert sens["share_pct"].sum() == pytest.approx(100.0)


@pytest.mark.unit
def test_x_ranks_above_y_by_absolute_elasticity(linear_inputs) -> None:
    met, sup = linear_inputs
    sens, _ = KeyDriverAnalysis(_linear_manifest(), _linear_runner).run(met, sup)
    # x has the larger elasticity, so it's row 0 after the sort.
    assert sens.iloc[0]["parameter"] == "x"


@pytest.mark.unit
def test_unknown_column_is_skipped_not_raised() -> None:
    bad = HazardParameterManifest(
        hazard_key="toy",
        output_col="H",
        parameters=(
            ParameterSpec("missing", "met", baseline=1.0, low=0.0, high=2.0,
                          units="u", description=""),
        ),
    )
    met = pd.DataFrame({"x": [1.0]}); sup = pd.DataFrame({"y": [1.0]})
    sens, _ = KeyDriverAnalysis(bad, _linear_runner).run(met, sup)
    assert sens.empty  # the only param was skipped, no rows produced


@pytest.mark.unit
def test_cross_hazard_matrix_long_format() -> None:
    a = pd.DataFrame([{"parameter": "x", "source": "met", "elasticity": 1.0, "share_pct": 80}])
    b = pd.DataFrame([{"parameter": "x", "source": "met", "elasticity": -.5, "share_pct": 50}])
    out = build_cross_hazard_matrix({"toy1": a, "toy2": b})
    assert {"hazard", "parameter", "elasticity", "share_pct"} <= set(out.columns)
    assert set(out["hazard"]) == {"toy1", "toy2"}
