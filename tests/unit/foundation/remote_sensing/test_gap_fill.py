"""Tests for temporal + spatial gap filling."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hazard_platform.foundation.remote_sensing.gap_fill import (
    fill_spatial_gaps,
    fill_temporal_gaps,
)


def _temporal_obs() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "h3_index_res9": ["a"] * 5,
            "variable": ["ndvi"] * 5,
            "date": pd.date_range("2025-06-01", periods=5, freq="D"),
            "observation_value": [0.4, np.nan, np.nan, 0.7, 0.8],
        }
    )


@pytest.mark.unit
def test_temporal_linear_fills_interior_gap_and_flags() -> None:
    out = fill_temporal_gaps(_temporal_obs(), method="linear").sort_values("date")
    assert out["observation_value"].notna().all()
    # The two interior gaps were filled and flagged.
    assert out["interpolation_flag"].sum() == 2
    # Linear fill between 0.4 and 0.7 -> 0.5, 0.6.
    np.testing.assert_allclose(out["observation_value"].to_numpy()[1:3], [0.5, 0.6], atol=1e-9)


@pytest.mark.unit
def test_temporal_does_not_flag_observed_rows() -> None:
    out = fill_temporal_gaps(_temporal_obs(), method="linear")
    observed = out[out["observation_value"].isin([0.4, 0.7, 0.8])]
    assert (observed["interpolation_flag"] == 0).all()


@pytest.mark.unit
def test_spatial_idw_fills_missing_cell_from_neighbors() -> None:
    df = pd.DataFrame(
        {
            "h3_index_res9": ["a", "b", "c"],
            "variable": ["ndvi"] * 3,
            "date": [pd.Timestamp("2025-06-01")] * 3,
            "centroid_lat": [41.50, 41.51, 41.52],
            "centroid_lon": [-71.50, -71.50, -71.50],
            "observation_value": [0.4, np.nan, 0.8],
        }
    )
    out = fill_spatial_gaps(df, k=2).set_index("h3_index_res9")
    filled = out.loc["b", "observation_value"]
    assert 0.4 <= filled <= 0.8  # IDW of the two neighbours
    assert out.loc["b", "interpolation_flag"] == 1
    assert out.loc["a", "interpolation_flag"] == 0


@pytest.mark.unit
def test_unknown_methods_raise() -> None:
    with pytest.raises(ValueError, match="method must be one of"):
        fill_temporal_gaps(_temporal_obs(), method="spline")
    with pytest.raises(ValueError, match="inverse_distance"):
        fill_spatial_gaps(_temporal_obs().assign(centroid_lat=41.5, centroid_lon=-71.5),
                          method="kriging")
