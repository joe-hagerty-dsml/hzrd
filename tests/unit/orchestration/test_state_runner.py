"""End-to-end test for the state runner with the gridMET reader stubbed."""

from __future__ import annotations

import datetime as _dt
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


def _stub_met_frame(grid: pd.DataFrame, n_days: int = 5) -> pd.DataFrame:
    """Build a met frame whose grid_cell_id matches the hex grid's gridMET ids."""
    rng = np.random.default_rng(0)
    cells = grid["grid_cell_id"].unique()
    dates = pd.date_range("2020-12-15", periods=n_days, freq="D")
    rows = []
    for cell_id in cells:
        sub = grid[grid["grid_cell_id"] == cell_id].iloc[0]
        for d in dates:
            rows.append(
                {
                    "grid_cell_id": cell_id,
                    "centroid_lat": sub["centroid_lat"],
                    "centroid_lon": sub["centroid_lon"],
                    "date": d.date(),
                    "temperature_min_c": rng.normal(-2, 3),
                    "temperature_max_c": rng.normal(5, 3),
                    "temperature_mean_c": rng.normal(1.5, 3),
                    "precipitation_mm": max(0.0, rng.normal(3, 4)),
                    "relative_humidity_mean_pct": rng.uniform(70, 95),
                    "relative_humidity_min_pct": rng.uniform(40, 80),
                    "relative_humidity_max_pct": rng.uniform(85, 100),
                    "wind_speed_mps": max(0.5, rng.normal(6, 2)),
                    "wind_direction_deg": rng.uniform(0, 360),
                    "gust_speed_mps": max(1.0, rng.normal(8, 3)),
                    "radiation_wm2": max(20.0, rng.normal(120, 40)),
                    "vpd_kpa": max(0.0, rng.normal(0.5, 0.3)),
                }
            )
    return pd.DataFrame(rows)


@pytest.mark.unit
def test_runner_end_to_end_with_stubbed_gridmet(tmp_path: Path, monkeypatch) -> None:
    """Patch GridMETReader to return synth met, then run all hazards."""
    from hazard_platform.orchestration.state_bbox import bbox_for_state
    from hazard_platform.orchestration.state_runner import run_one_state
    from hazard_platform.sources.cache import SourceCache

    captured: dict = {}

    class _StubReader:
        def __init__(self, cache=None): pass
        def read(self, request):
            captured["request"] = request
            # We don't yet know the grid; the runner will build it first.
            # Return a met frame whose grid_cell_ids span typical RI gridMET cells.
            return _stub_met_frame(captured["grid"], n_days=5)

    # We need to intercept the grid right after it's built so the stub can
    # produce matching grid_cell_ids. Wrap `_build_canonical_grid` to capture.
    import hazard_platform.orchestration.state_runner as runner

    original_build = runner._build_canonical_grid

    def _capture_build(domain, h3_resolution):
        grid = original_build(domain, h3_resolution).head(20)  # tiny
        captured["grid"] = grid
        return grid

    monkeypatch.setattr(runner, "_build_canonical_grid", _capture_build)
    monkeypatch.setattr(runner, "GridMETReader", _StubReader)

    # Stub the transmission fetch too. Without this the runner reaches out to
    # HIFLD over the network, which makes the unit suite non-hermetic and, with
    # no cache and no connectivity, stalls for the full fetch timeout before
    # falling back. The synthetic line runs roughly north-south through the
    # middle of Rhode Island, so the overlay has something real to match and
    # the measured bearing is nowhere near the 90 degree default it replaces.
    def _stub_transmission(_bbox, **_kwargs):
        return {
            "type": "FeatureCollection",
            "features": [{
                "type": "Feature",
                "properties": {
                    "ID": "TEST-1", "TYPE": "AC; OVERHEAD",
                    "STATUS": "IN SERVICE", "OWNER": "TEST",
                    "VOLTAGE": 115.0, "VOLT_CLASS": "100-161",
                },
                "geometry": {
                    "type": "LineString",
                    "coordinates": [[-71.45, 41.40], [-71.45, 41.90]],
                },
            }],
        }

    monkeypatch.setattr(runner, "_tx_fetch", _stub_transmission)

    cache = SourceCache(root=tmp_path / "cache")
    out = tmp_path / "out"

    run_one_state(
        bbox_for_state("RI"),
        start=_dt.date(2020, 12, 15),
        end=_dt.date(2020, 12, 19),
        h3_resolution=9,  # res-9 keeps the test fast
        cache=cache,
        output_dir=out,
        max_cells=None,
        render_viz=False,
    )

    # 13 hazard parquets land under out/RI/<hazard>.parquet
    written = sorted(p.name for p in (out / "RI").glob("*.parquet"))
    assert written == [
        "corrosion.parquet", "drought.parquet", "flood.parquet",
        "frost_heave.parquet", "galloping.parquet", "ice.parquet",
        "salt_spray.parquet", "snow.parquet", "soil.parquet",
        "thermal.parquet", "thermal_sag.parquet", "wet_dry.parquet",
        "wind.parquet", "wind_fatigue.parquet",
    ]
    # Each parquet has a real number of rows + the canonical envelope.
    wind = pd.read_parquet(out / "RI" / "wind.parquet")
    assert len(wind) > 0
    assert "hazard_index" in wind.columns
    assert "h3_index_res9" in wind.columns
    assert "date" in wind.columns
