"""Tests for ResolutionFrameworkPipeline (Phase 5c)."""

from __future__ import annotations

import h3
import numpy as np
import pandas as pd
import pytest

from hazard_platform.foundation.resolution import ResolutionFrameworkPipeline

_ENVELOPE_COLS = ("grid_cell_id", "hex_id", "centroid_lat", "centroid_lon", "date",
                  "run_id", "model_version", "config_version", "processing_timestamp")


def _grid() -> pd.DataFrame:
    rows = []
    for r in range(3):
        for c in range(3):
            lat = 41.5 + 0.08 * r
            rows.append(
                {
                    "grid_cell_id": f"g_{r}_{c}",
                    "centroid_lat": lat,
                    "centroid_lon": -71.5 + 0.08 * c,
                    "temperature_c": 10.0 + (lat - 41.5) * 100.0,
                    "elevation_m": 50.0,
                }
            )
    return pd.DataFrame(rows)


def _hexes(center_lat=41.58, center_lon=-71.42, k=2) -> pd.DataFrame:
    center = h3.latlng_to_cell(center_lat, center_lon, 9)
    cells = list(h3.grid_disk(center, k))
    lats, lons = zip(*[h3.cell_to_latlng(c) for c in cells])
    return pd.DataFrame(
        {"h3_index_res9": cells, "centroid_lat": lats, "centroid_lon": lons}
    )


@pytest.mark.unit
def test_registry_table_always_emitted_with_envelope() -> None:
    out = ResolutionFrameworkPipeline().run(_grid())
    reg = out["resolution_registry"]
    assert len(reg) >= 6
    assert (reg["source_name"] == "gridmet").any()
    for col in _ENVELOPE_COLS:
        assert col in reg.columns


@pytest.mark.unit
def test_crosswalk_table_weights_normalized() -> None:
    out = ResolutionFrameworkPipeline().run(_grid(), hex_df=_hexes())
    xwalk = out["grid_hex_resolution_crosswalk"]
    assert len(xwalk) == len(_hexes())
    sums = xwalk.groupby("source_grid_cell_id")["area_weight"].sum()
    np.testing.assert_allclose(sums.to_numpy(), 1.0, atol=1e-9)


@pytest.mark.unit
def test_quality_tables_empty_without_inputs() -> None:
    out = ResolutionFrameworkPipeline().run(_grid(), hex_df=_hexes())
    assert out["resolution_downscaling_quality_summary"].empty
    assert out["resolution_aggregation_quality_summary"].empty


@pytest.mark.unit
def test_downscaling_quality_summary_populated() -> None:
    grid, hexes = _grid(), _hexes()
    out = ResolutionFrameworkPipeline().run(
        grid,
        hex_df=hexes,
        source_met_df=grid,
        downscale_vars=[("temperature_c", "nearest"), ("temperature_c", "bilinear")],
    )
    q = out["resolution_downscaling_quality_summary"]
    assert len(q) == 2
    nearest = q[q["downscale_method"] == "nearest"].iloc[0]
    # nearest equals source value -> zero rmse and bias.
    assert nearest["rmse"] == pytest.approx(0.0)
    assert nearest["bias"] == pytest.approx(0.0)


@pytest.mark.unit
def test_aggregation_quality_summary_populated() -> None:
    grid, hexes = _grid(), _hexes()
    agg_in = hexes.copy()
    rng = np.random.default_rng(1)
    agg_in["polygon_id"] = rng.integers(0, 2, size=len(hexes))
    agg_in["temperature_c"] = 10.0 + rng.normal(0, 1, size=len(hexes))
    out = ResolutionFrameworkPipeline().run(
        grid,
        hex_df=hexes,
        aggregation_inputs=agg_in,
        aggregate_vars=[("temperature_c", "mean")],
    )
    q = out["resolution_aggregation_quality_summary"]
    assert len(q) == 1
    assert q.iloc[0]["source_count"] == len(hexes)
    assert q.iloc[0]["max_residual"] >= 0.0


@pytest.mark.unit
def test_run_id_constant_across_tables() -> None:
    pipe = ResolutionFrameworkPipeline()
    out = pipe.run(_grid(), hex_df=_hexes())
    run_ids = {df["run_id"].iloc[0] for df in out.values() if len(df)}
    assert run_ids == {pipe.run_id}
