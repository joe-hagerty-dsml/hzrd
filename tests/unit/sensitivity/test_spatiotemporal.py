"""Tests for spatiotemporal sensitivity routines."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hazard_platform.sensitivity.spatiotemporal import (
    conditional_elasticity_by_regime,
    lag_autocorrelation,
    monthly_elasticity_matrix,
    per_cell_pearson_sensitivity,
    spatiotemporal_variance_decomposition,
)


def _toy_gold(seed: int = 0) -> pd.DataFrame:
    """3 cells × 60 days. H = 2*x + noise; spatial pattern via cell offset."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2020-01-01", periods=60, freq="D")
    rows = []
    for c, offset in enumerate([0.0, 0.3, 0.6]):
        for d in dates:
            x = rng.normal(0, 1)
            rows.append({
                "h3_index_res9": f"cell_{c}",
                "centroid_lat": 41.5 + 0.1 * c,
                "centroid_lon": -71.5,
                "date": d,
                "x": x,
                "H": 2.0 * x + offset + rng.normal(0, 0.1),
            })
    return pd.DataFrame(rows)


@pytest.mark.unit
def test_per_cell_pearson_returns_one_row_per_cell() -> None:
    gold = _toy_gold()
    out = per_cell_pearson_sensitivity(gold, driver_col="x", hazard_col="H")
    assert len(out) == 3
    # H = 2x + noise -> strong positive correlation everywhere.
    assert (out["r"] > 0.85).all()


@pytest.mark.unit
def test_monthly_elasticity_returns_rows_per_month_and_driver() -> None:
    gold = _toy_gold()
    out = monthly_elasticity_matrix(gold, drivers=["x"], hazard_col="H")
    # 60 days across Jan-Feb so we expect 2 calendar months.
    assert set(out["month"]) >= {1, 2}
    assert set(out["driver"]) == {"x"}
    # Positive linear coupling -> positive elasticities (assuming positive means).
    assert (out["r"] > 0).all()


@pytest.mark.unit
def test_conditional_elasticity_returns_quartile_buckets() -> None:
    gold = _toy_gold()
    out = conditional_elasticity_by_regime(
        gold, drivers=["x"], hazard_col="H", n_bins=4,
    )
    # Up to 4 quartile buckets for one driver.
    assert set(out["driver"]) == {"x"}
    assert len(out) <= 4
    assert (out["n"] > 0).all()


@pytest.mark.unit
def test_lag_autocorrelation_returns_array_and_e_fold() -> None:
    gold = _toy_gold()
    acf, e_fold = lag_autocorrelation(
        gold, hazard_col="H", max_lag=10,
    )
    assert acf.shape == (11,)
    # Lag-0 ACF is exactly 1 by definition.
    assert acf[0] == pytest.approx(1.0, abs=1e-9)


@pytest.mark.unit
def test_st_variance_decomp_sums_to_one_for_known_signal() -> None:
    gold = _toy_gold()
    decomp = spatiotemporal_variance_decomposition(gold, hazard_col="H")
    assert {"spatial", "temporal", "residual"} == set(decomp)
    total = sum(decomp.values())
    assert total == pytest.approx(1.0, abs=1e-6)


@pytest.mark.unit
def test_st_variance_decomp_emphasises_spatial_for_pure_spatial_signal() -> None:
    """When the signal is pure cell-offset, spatial share should dominate."""
    dates = pd.date_range("2020-01-01", periods=30, freq="D")
    rows = []
    for c, offset in enumerate([1.0, 2.0, 3.0, 4.0]):
        for d in dates:
            rows.append({"h3_index_res9": f"c{c}", "date": d, "H": offset})
    decomp = spatiotemporal_variance_decomposition(
        pd.DataFrame(rows), hazard_col="H",
    )
    assert decomp["spatial"] > 0.95
