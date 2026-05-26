"""Tests for RemoteSensingFrameworkPipeline (Phase 5d)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hazard_platform.foundation.remote_sensing import (
    RemoteSensingFrameworkPipeline,
    ingest_observation_frame,
)

_ENVELOPE_COLS = ("grid_cell_id", "hex_id", "centroid_lat", "centroid_lon", "date",
                  "run_id", "model_version", "config_version", "processing_timestamp")


def _grid() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "h3_index_res9": [f"c{i}" for i in range(4)],
            "grid_cell_id": [f"g{i}" for i in range(4)],
            "centroid_lat": [41.50, 41.51, 41.52, 41.53],
            "centroid_lon": [-71.50, -71.49, -71.48, -71.47],
        }
    )


def _observations(grid: pd.DataFrame, n_days: int = 8) -> pd.DataFrame:
    rng = np.random.default_rng(3)
    dates = pd.date_range("2025-06-01", periods=n_days, freq="D")
    frames = []
    for sensor, product in [("MODIS", "MOD13Q1"), ("Sentinel-2", "S2_L2A")]:
        recs = []
        for _, cell in grid.iterrows():
            for d in dates:
                recs.append(
                    {
                        "h3_index_res9": cell["h3_index_res9"],
                        "centroid_lat": cell["centroid_lat"],
                        "centroid_lon": cell["centroid_lon"],
                        "date": d.date(),
                        "variable": "ndvi",
                        "observation_value": float(0.6 + rng.normal(0, 0.05)),
                        "retrieval_quality": "good",
                        "cloud_flag": int(rng.random() < 0.3),
                    }
                )
        frames.append(
            ingest_observation_frame(
                pd.DataFrame(recs), source_sensor=sensor, source_product=product
            )
        )
    return pd.concat(frames, ignore_index=True)


@pytest.mark.unit
def test_registry_emitted_without_observations() -> None:
    out = RemoteSensingFrameworkPipeline().run(_grid())
    reg = out["remote_sensing_source_registry"]
    assert len(reg) >= 6
    for col in _ENVELOPE_COLS:
        assert col in reg.columns
    # The other three tables are present but empty.
    assert out["remote_sensing_observation_summary"].empty
    assert out["remote_sensing_quality_summary"].empty
    assert out["remote_sensing_fusion_log"].empty


@pytest.mark.unit
def test_all_tables_populated_with_observations() -> None:
    grid = _grid()
    out = RemoteSensingFrameworkPipeline().run(
        grid, observations=_observations(grid), composite_window="8d",
    )
    assert not out["remote_sensing_observation_summary"].empty
    assert not out["remote_sensing_quality_summary"].empty
    assert not out["remote_sensing_fusion_log"].empty


@pytest.mark.unit
def test_quality_summary_fractions_sum_to_one() -> None:
    grid = _grid()
    out = RemoteSensingFrameworkPipeline().run(grid, observations=_observations(grid))
    q = out["remote_sensing_quality_summary"]
    total = q["pass_fraction"] + q["missing_fraction"]
    np.testing.assert_allclose(total.to_numpy(), 1.0, atol=1e-9)


@pytest.mark.unit
def test_fusion_log_has_both_sensors() -> None:
    grid = _grid()
    out = RemoteSensingFrameworkPipeline().run(
        grid, observations=_observations(grid), composite_window="8d",
    )
    log = out["remote_sensing_fusion_log"]
    assert (log["variable"] == "ndvi").any()
    row = log[log["variable"] == "ndvi"].iloc[0]
    assert "MODIS" in row["source_sensors"]
    assert "Sentinel-2" in row["source_sensors"]


@pytest.mark.unit
def test_gap_fill_reduces_missing_in_observation_summary() -> None:
    grid = _grid()
    obs = _observations(grid)
    out = RemoteSensingFrameworkPipeline().run(
        grid, observations=obs, composite_window=None, gap_fill_spatial=True,
    )
    summary = out["remote_sensing_observation_summary"]
    # Some rows should be interpolation-filled (cloud gaps recovered).
    assert summary["interpolation_flag"].sum() >= 1


@pytest.mark.unit
def test_run_id_constant_across_tables() -> None:
    grid = _grid()
    pipe = RemoteSensingFrameworkPipeline()
    out = pipe.run(grid, observations=_observations(grid))
    run_ids = {df["run_id"].iloc[0] for df in out.values() if len(df)}
    assert run_ids == {pipe.run_id}
