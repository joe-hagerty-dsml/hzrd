"""Tests for source -> hex downscaling."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hazard_platform.foundation.resolution.downscaling import downscale_to_hex


def _source() -> pd.DataFrame:
    # A 3x3 coarse grid with a temperature field linear in latitude.
    rows = []
    for r in range(3):
        for c in range(3):
            lat = 41.5 + 0.1 * r
            rows.append(
                {
                    "grid_cell_id": f"g_{r}_{c}",
                    "centroid_lat": lat,
                    "centroid_lon": -71.5 + 0.1 * c,
                    "temperature_c": 10.0 + (lat - 41.5) * 100.0,
                    "elevation_m": 50.0,
                }
            )
    return pd.DataFrame(rows)


def _hexes() -> pd.DataFrame:
    # Hex centroids inside the source footprint.
    pts = [(41.55, -71.45), (41.62, -71.42), (41.58, -71.38)]
    return pd.DataFrame(
        {
            "h3_index_res9": [f"h{i}" for i in range(len(pts))],
            "centroid_lat": [p[0] for p in pts],
            "centroid_lon": [p[1] for p in pts],
            "elevation_m": [150.0, 250.0, 60.0],
        }
    )


@pytest.mark.unit
def test_nearest_assigns_source_cell_value() -> None:
    out = downscale_to_hex(
        _source(), source_resolution_m=4000.0, target_hex_df=_hexes(),
        variable="temperature_c", method="nearest",
    )
    # nearest -> value equals the matched source value exactly.
    np.testing.assert_array_equal(
        out["temperature_c"].to_numpy(), out["source_value"].to_numpy()
    )
    assert "source_grid_cell_id" in out.columns


@pytest.mark.unit
def test_bilinear_is_between_source_extremes() -> None:
    src = _source()
    out = downscale_to_hex(
        src, source_resolution_m=4000.0, target_hex_df=_hexes(),
        variable="temperature_c", method="bilinear",
    )
    lo, hi = src["temperature_c"].min(), src["temperature_c"].max()
    assert (out["temperature_c"] >= lo - 1e-9).all()
    assert (out["temperature_c"] <= hi + 1e-9).all()


@pytest.mark.unit
def test_bilinear_tracks_latitudinal_gradient() -> None:
    # Hex at higher latitude should get a higher interpolated temperature.
    src = _source()
    hexes = pd.DataFrame(
        {
            "h3_index_res9": ["low", "high"],
            "centroid_lat": [41.52, 41.68],
            "centroid_lon": [-71.45, -71.45],
        }
    )
    out = downscale_to_hex(
        src, source_resolution_m=4000.0, target_hex_df=hexes,
        variable="temperature_c", method="bilinear",
    ).set_index("h3_index_res9")
    assert out.loc["high", "temperature_c"] > out.loc["low", "temperature_c"]


@pytest.mark.unit
def test_lapse_rate_cools_with_elevation() -> None:
    src = _source()
    hexes = _hexes()
    base = downscale_to_hex(
        src, source_resolution_m=4000.0, target_hex_df=hexes,
        variable="temperature_c", method="bilinear",
    )
    lapsed = downscale_to_hex(
        src, source_resolution_m=4000.0, target_hex_df=hexes,
        variable="temperature_c", method="lapse_rate",
    )
    # Source elevation is 50 m; hexes 0 and 1 are higher -> lapse cools them.
    assert lapsed["temperature_c"].iloc[0] < base["temperature_c"].iloc[0]
    assert lapsed["temperature_c"].iloc[1] < base["temperature_c"].iloc[1]


@pytest.mark.unit
def test_lapse_rate_requires_elevation() -> None:
    src = _source().drop(columns=["elevation_m"])
    with pytest.raises(ValueError, match="elevation_m"):
        downscale_to_hex(
            src, source_resolution_m=4000.0, target_hex_df=_hexes(),
            variable="temperature_c", method="lapse_rate",
        )


@pytest.mark.unit
def test_unknown_method_raises() -> None:
    with pytest.raises(ValueError, match="method must be one of"):
        downscale_to_hex(
            _source(), source_resolution_m=4000.0, target_hex_df=_hexes(),
            variable="temperature_c", method="cubic",
        )


@pytest.mark.unit
def test_empty_target_returns_empty() -> None:
    empty = pd.DataFrame(columns=["h3_index_res9", "centroid_lat", "centroid_lon"])
    out = downscale_to_hex(
        _source(), source_resolution_m=4000.0, target_hex_df=empty,
        variable="temperature_c", method="nearest",
    )
    assert out.empty
