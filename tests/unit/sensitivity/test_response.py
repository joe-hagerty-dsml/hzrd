"""Tests for response_curve / response_surface."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hazard_platform.sensitivity.parameters import ParameterSpec
from hazard_platform.sensitivity.response import (
    response_curve,
    response_surface,
)


def _runner(met: pd.DataFrame, sup: pd.DataFrame) -> pd.DataFrame:
    h = met["x"].to_numpy() ** 2 + 0.5 * sup["y"].to_numpy()
    return pd.DataFrame({"H": h})


@pytest.mark.unit
def test_response_curve_sweeps_low_to_high() -> None:
    p = ParameterSpec("x", "met", baseline=2.0, low=0.0, high=4.0, units="u", description="")
    met = pd.DataFrame({"x": [2.0]})
    sup = pd.DataFrame({"y": [1.0]})
    out = response_curve(p, _runner, "H", met, sup, n_points=5)
    assert len(out) == 5
    assert out["x"].iloc[0] == 0.0
    assert out["x"].iloc[-1] == 4.0
    # H = x^2 + 0.5 -> [0.5, 1.5, 4.5, 9.5, 16.5]
    np.testing.assert_allclose(out["H"], [0.5, 1.5, 4.5, 9.5, 16.5])


@pytest.mark.unit
def test_response_surface_returns_grid() -> None:
    p1 = ParameterSpec("x", "met", baseline=1.0, low=0.0, high=2.0, units="u", description="")
    p2 = ParameterSpec("y", "support", baseline=1.0, low=0.0, high=2.0, units="u", description="")
    met = pd.DataFrame({"x": [1.0]})
    sup = pd.DataFrame({"y": [1.0]})
    out = response_surface(p1, p2, _runner, "H", met, sup, n_grid=4)
    assert len(out) == 16
    assert set(out.columns) >= {"p1", "p2", "H", "p1_name", "p2_name"}
