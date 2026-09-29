"""Tests for the cumulative-hazard accumulator."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hazard_platform.cumulative import (
    CumulativeHazardConfig, accumulate_hazard,
    stamp_cumulative_columns_added,
)


def _toy_gold(n_cells: int = 3, n_days: int = 30, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2020-01-01", periods=n_days, freq="D")
    rows = []
    for c in range(n_cells):
        for d in dates:
            rows.append(
                {
                    "h3_index_res9": f"cell_{c}",
                    "date": d,
                    "H": float(rng.uniform(0.0, 1.0)),
                }
            )
    return pd.DataFrame(rows)


@pytest.mark.unit
def test_cumulative_total_is_monotonically_nondecreasing() -> None:
    out = accumulate_hazard(_toy_gold(), hazard_col="H")
    for _, g in out.groupby("h3_index_res9"):
        seq = g["H_cumulative_total"].to_numpy()
        assert np.all(np.diff(seq) >= -1e-12)


@pytest.mark.unit
def test_peak_to_date_is_monotonically_nondecreasing() -> None:
    out = accumulate_hazard(_toy_gold(), hazard_col="H")
    for _, g in out.groupby("h3_index_res9"):
        seq = g["H_peak_to_date"].dropna().to_numpy()
        assert np.all(np.diff(seq) >= -1e-12)


@pytest.mark.unit
def test_per_window_cumulative_le_total() -> None:
    out = accumulate_hazard(_toy_gold(n_days=20), hazard_col="H",
                            config=CumulativeHazardConfig(windows=(5, 10)))
    for _, g in out.groupby("h3_index_res9"):
        assert (g["H_cumulative_5d"].fillna(0)
                <= g["H_cumulative_total"] + 1e-9).all()
        assert (g["H_cumulative_10d"].fillna(0)
                <= g["H_cumulative_total"] + 1e-9).all()


@pytest.mark.unit
def test_exceedance_count_within_window() -> None:
    out = accumulate_hazard(_toy_gold(n_days=14), hazard_col="H",
                            config=CumulativeHazardConfig(windows=(7,)))
    # The exceedance count over any window can't exceed the window size.
    assert (out["H_exceedance_count_7d"].dropna() <= 7).all()
    assert (out["H_exceedance_count_7d"].dropna() >= 0).all()


@pytest.mark.unit
def test_consecutive_above_resets_on_low_day() -> None:
    df = pd.DataFrame(
        {
            "h3_index_res9": ["a"] * 6,
            "date": pd.date_range("2020-01-01", periods=6, freq="D"),
            "H": [0.9, 0.9, 0.1, 0.9, 0.9, 0.9],
        }
    )
    out = accumulate_hazard(df, hazard_col="H",
                            config=CumulativeHazardConfig(exceedance_threshold=0.5))
    expected = [1, 2, 0, 1, 2, 3]
    np.testing.assert_array_equal(
        out["H_consecutive_above"].to_numpy(), expected,
    )


@pytest.mark.unit
def test_idempotent_re_application_reproduces_columns() -> None:
    gold = _toy_gold()
    first = accumulate_hazard(gold, hazard_col="H")
    second = accumulate_hazard(first, hazard_col="H")
    assert first.shape == second.shape


@pytest.mark.unit
def test_missing_hazard_column_raises() -> None:
    with pytest.raises(KeyError, match="not in gold"):
        accumulate_hazard(_toy_gold(), hazard_col="nope")


@pytest.mark.unit
def test_stamp_lists_all_expected_columns() -> None:
    cfg = CumulativeHazardConfig(windows=(7, 30))
    cols = stamp_cumulative_columns_added(pd.DataFrame(), "H", cfg)
    assert "H_cumulative_total" in cols
    assert "H_cumulative_7d" in cols
    assert "H_cumulative_30d" in cols
    assert "H_running_mean_7d" in cols
    assert "H_exceedance_count_30d" in cols
