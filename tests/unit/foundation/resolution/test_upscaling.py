"""Tests for hex -> polygon upscaling."""

from __future__ import annotations

import pandas as pd
import pytest

from hazard_platform.foundation.resolution.upscaling import aggregate_to_polygon


def _hexes() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "h3_index_res9": [f"h{i}" for i in range(5)],
            "polygon_id": ["A", "A", "A", "B", "B"],
            "value": [1.0, 2.0, 3.0, 10.0, 20.0],
            "area_weight": [0.25, 0.25, 0.5, 0.5, 0.5],
            "cls": [1, 1, 2, 7, 7],
        }
    )


@pytest.mark.unit
def test_mean_aggregation() -> None:
    out = aggregate_to_polygon(_hexes(), variable="value", agg_method="mean").set_index(
        "polygon_id"
    )
    assert out.loc["A", "value"] == pytest.approx(2.0)
    assert out.loc["B", "value"] == pytest.approx(15.0)
    assert out.loc["A", "source_count"] == 3


@pytest.mark.unit
def test_sum_aggregation() -> None:
    out = aggregate_to_polygon(_hexes(), variable="value", agg_method="sum").set_index(
        "polygon_id"
    )
    assert out.loc["A", "value"] == pytest.approx(6.0)
    assert out.loc["B", "value"] == pytest.approx(30.0)


@pytest.mark.unit
def test_area_weighted_mean_uses_weights() -> None:
    out = aggregate_to_polygon(
        _hexes(), variable="value", agg_method="area_weighted_mean"
    ).set_index("polygon_id")
    # A: (0.25*1 + 0.25*2 + 0.5*3) / 1.0 = 2.25
    assert out.loc["A", "value"] == pytest.approx(2.25)


@pytest.mark.unit
def test_modal_aggregation() -> None:
    out = aggregate_to_polygon(_hexes(), variable="cls", agg_method="modal").set_index(
        "polygon_id"
    )
    assert out.loc["A", "cls"] == 1
    assert out.loc["B", "cls"] == 7


@pytest.mark.unit
def test_unknown_method_raises() -> None:
    with pytest.raises(ValueError, match="agg_method must be one of"):
        aggregate_to_polygon(_hexes(), variable="value", agg_method="median")


@pytest.mark.unit
def test_empty_returns_empty() -> None:
    empty = pd.DataFrame(columns=["polygon_id", "value"])
    out = aggregate_to_polygon(empty, variable="value", agg_method="mean")
    assert out.empty
