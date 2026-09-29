"""Tests for the survival / failure-probability layer."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hazard_platform.cumulative import (
    SurvivalConfig, accumulate_hazard, append_survival,
    failure_probability, survival_function, time_to_threshold,
)


def _toy_gold(n_cells: int = 3, n_days: int = 30) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    dates = pd.date_range("2020-01-01", periods=n_days, freq="D")
    rows = []
    for c in range(n_cells):
        for d in dates:
            rows.append({"h3_index_res9": f"c{c}", "date": d,
                         "H": float(rng.uniform(0.0, 1.0))})
    return pd.DataFrame(rows)


@pytest.mark.unit
def test_survival_in_unit_interval() -> None:
    H = np.array([0.0, 1.0, 10.0, 100.0])
    s = survival_function(H, scale=10.0)
    assert ((s >= 0) & (s <= 1)).all()
    assert s[0] == pytest.approx(1.0)


@pytest.mark.unit
def test_survival_and_failure_sum_to_one() -> None:
    H = np.linspace(0, 50, 21)
    s = survival_function(H, scale=10.0)
    f = failure_probability(H, scale=10.0)
    np.testing.assert_allclose(s + f, 1.0, atol=1e-12)


@pytest.mark.unit
def test_survival_scale_must_be_positive() -> None:
    with pytest.raises(ValueError, match="positive"):
        survival_function(np.array([1.0]), scale=0.0)


@pytest.mark.unit
def test_append_survival_adds_columns() -> None:
    out = accumulate_hazard(_toy_gold(), hazard_col="H")
    out = append_survival(out, hazard_col="H", config=SurvivalConfig(survival_scale=10.0))
    assert "H_survival" in out.columns
    assert "H_failure_probability" in out.columns


@pytest.mark.unit
def test_time_to_threshold_finds_first_crossing() -> None:
    df = pd.DataFrame(
        {
            "h3_index_res9": ["a"] * 6,
            "date": pd.date_range("2020-01-01", periods=6, freq="D"),
            "H": [0.1, 0.1, 0.4, 0.4, 0.4, 0.4],
        }
    )
    out = accumulate_hazard(df, hazard_col="H")
    ttt = time_to_threshold(out, hazard_col="H", threshold=1.0)
    assert len(ttt) == 1
    # cumulative reaches 1.0 on day 5 (0.1+0.1+0.4+0.4 = 1.0)
    assert ttt["time_to_threshold_days"].iloc[0] == pytest.approx(3.0)


@pytest.mark.unit
def test_time_to_threshold_marks_never_reached_as_nan() -> None:
    df = pd.DataFrame(
        {
            "h3_index_res9": ["a"] * 5,
            "date": pd.date_range("2020-01-01", periods=5, freq="D"),
            "H": [0.01] * 5,
        }
    )
    out = accumulate_hazard(df, hazard_col="H")
    ttt = time_to_threshold(out, hazard_col="H", threshold=1.0)
    assert np.isnan(ttt["time_to_threshold_days"].iloc[0])
