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

    # Stub the 3DEP terrain read for the same reason: left live, this test
    # pulls hundreds of megabytes of tiled raster on every run. The stub
    # returns the full parameter set rather than just elevation and slope,
    # because the overlay under test is what distributes those columns onto the
    # shared support frame - including the two that replace outright
    # inventions, aspect (a random field) and routed flow accumulation (a
    # function of elevation and slope).
    def _stub_dem_terrain(min_lon, min_lat, max_lon, max_lat, *, resolution, **_kw):
        import h3

        cells = sorted(
            h3.geo_to_cells(
                {
                    "type": "Polygon",
                    "coordinates": [[
                        [min_lon, min_lat], [max_lon, min_lat],
                        [max_lon, max_lat], [min_lon, max_lat], [min_lon, min_lat],
                    ]],
                },
                resolution,
            ),
        )
        n = len(cells)
        idx = np.arange(n, dtype=float)
        return pd.DataFrame({
            "h3_index": cells,
            "elevation_m": 10.0 + 0.5 * idx % 90.0,
            "elevation_min_m": 5.0,
            "elevation_max_m": 95.0,
            "elevation_range_m": 12.0,
            "elevation_std_m": 3.0,
            "slope_deg": 1.0 + (idx % 7),
            "slope_std_deg": 1.5,
            "slope_max_deg": 12.0 + (idx % 11),
            "slope_frac_gt_5": 0.1,
            "slope_frac_gt_10": 0.03,
            "slope_frac_gt_20": 0.0,
            # Measured aspect, swept across the full circle so a consumer that
            # mishandles its circularity has somewhere to go wrong.
            "aspect_deg": (idx * 37.0) % 360.0,
            "aspect_consistency": 0.6,
            "aspect_defined_frac": 0.98,
            "northness": 0.01,
            "eastness": -0.01,
            "profile_curvature": 1e-4,
            "plan_curvature": -1e-4,
            "total_curvature": 0.0,
            "tri_m": 0.4,
            "vrm": 1e-4,
            "roughness_m": 0.2,
            "tpi_30m": 0.05,
            "heat_load_index": 0.76,
            "land_pixels": 1000.0,
            "water_pixels": 0.0,
            "pixel_size_m": 10.0,
            "flow_accumulation": 50.0 + 500.0 * (idx % 13),
            "flow_accumulation_max": 2000.0,
            "twi": 9.0 + (idx % 5),
            "spi": 1.0,
            "hand_m": 0.2 + (idx % 17),
            "sky_view_factor": 0.98,
            "shelter_sx_deg": 1.2,
            "tpi_150m": 0.3,
            "tpi_500m": -0.5,
            "tpi_2000m": 1.0,
            "flow_pixels": 100.0,
            "flow_pixel_size_m": 30.0,
        })

    monkeypatch.setattr(runner, "_dem_cell_terrain", _stub_dem_terrain)

    # And the SSURGO lookup, for the third time in this test - every real-data
    # source added has silently made it non-hermetic until stubbed. The synthetic
    # soil is deliberately group D with low clay: that is the combination the
    # clay-derived proxy gets wrong, so the overlay is doing visible work.
    def _stub_soils(cells, **_kwargs):
        return pd.DataFrame({
            "h3_index": list(cells["h3_index"]),
            "mukey": "999999",
            "hydgrp": "D",
            "drainagecl": "Poorly drained",
            "clay_pct": 4.0,
            "silt_pct": 30.0,
            "sand_pct": 66.0,
            "awc_mm": 300.0,
            "hsg_runoff_index": 1.0,
            "has_soil_data": True,
        })

    monkeypatch.setattr(runner, "_sda_cell_soils", _stub_soils)

    # And the NLCD fetch - the fourth real-data source, and the fourth time
    # this test would otherwise start pulling rasters over the network. The
    # synthetic cover is half evergreen forest and half dense urban, which are
    # the two extremes of roughness (z0 1.1 m against 1.2 m) and of canopy
    # (90 % against 2 %), so the overlay has something visible to change.
    def _stub_nlcd(min_lon, min_lat, max_lon, max_lat, *, layer, **_kwargs):
        from hazard_platform.sources import landcover as nlcd_mod
        from hazard_platform.sources.raster import RasterWindow

        rows = cols = 60
        palette = [255, 255, 255] + [0] * (256 * 3 - 3)
        for idx, cls in enumerate(nlcd_mod.PALETTE_CLASS_ORDER, start=1):
            rgb = nlcd_mod.NLCD_LEGEND_RGB[cls]
            if rgb is not None:
                palette[3 * idx: 3 * idx + 3] = list(rgb)
        if layer == nlcd_mod.LANDCOVER_LAYER:
            values = np.full((rows, cols), 0, dtype=np.uint8)
            values[:, : cols // 2] = nlcd_mod.PALETTE_CLASS_ORDER.index(42) + 1
            values[:, cols // 2:] = nlcd_mod.PALETTE_CLASS_ORDER.index(24) + 1
        elif layer == nlcd_mod.CANOPY_LAYER:
            values = np.full((rows, cols), 85, dtype=np.uint8)
            values[:, cols // 2:] = 4
        else:
            values = np.full((rows, cols), 2, dtype=np.uint8)
            values[:, cols // 2:] = 92
        return RasterWindow(values, min_lon, min_lat, max_lon, max_lat), palette

    monkeypatch.setattr(runner, "_nlcd_fetch", _stub_nlcd)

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


@pytest.mark.unit
def test_decorate_and_write_streams_and_releases(tmp_path: Path) -> None:
    """Each gold must land on disk and be dropped from the caller's dict.

    The regression guard for a state-year OOM: the previous path computed all
    sixteen golds, decorated them into a SECOND dict, then wrote. At 3.28 M
    rows per hazard that reached 25 GB RSS with 1 GB of system memory left, and
    it had written nothing when it died, because writing came last.
    """
    import pandas as pd

    from hazard_platform.orchestration.state_runner import _decorate_and_write

    golds = {
        "wind": pd.DataFrame({
            "h3_index_res9": ["a", "b"], "date": ["2024-01-01", "2024-01-02"],
            "hazard_index": [0.2, 0.4],
        }),
        "ice": pd.DataFrame({
            "h3_index_res9": ["a", "b"], "date": ["2024-01-01", "2024-01-02"],
            "ice_hazard_index": [0.1, 0.3],
        }),
    }
    written = _decorate_and_write(golds, tmp_path, add_cumulative=False)

    assert sorted(written) == ["ice", "wind"]
    assert (tmp_path / "wind.parquet").exists()
    assert (tmp_path / "ice.parquet").exists()
    # Released: the caller's dict is empty, so nothing is held after writing.
    assert not golds


@pytest.mark.unit
def test_decorate_and_write_keeps_what_a_later_step_needs(tmp_path: Path) -> None:
    """``keep`` is how rendering still gets every frame."""
    import pandas as pd

    from hazard_platform.orchestration.state_runner import _decorate_and_write

    golds = {
        "wind": pd.DataFrame({"h3_index_res9": ["a"], "hazard_index": [0.2]}),
        "ice": pd.DataFrame({"h3_index_res9": ["a"], "ice_hazard_index": [0.1]}),
    }
    _decorate_and_write(
        golds, tmp_path, add_cumulative=False, keep=("wind",),
    )
    assert list(golds) == ["wind"]
    assert (tmp_path / "ice.parquet").exists()


@pytest.mark.unit
def test_a_write_failure_still_leaves_the_earlier_hazards_on_disk(
    tmp_path: Path, monkeypatch,
) -> None:
    """Incremental output is the point: one bad hazard must not cost the run."""
    import pandas as pd

    from hazard_platform.orchestration.state_runner import _decorate_and_write

    good = pd.DataFrame({"h3_index_res9": ["a"], "hazard_index": [0.2]})

    class _Exploding(pd.DataFrame):
        @property
        def _constructor(self):
            return _Exploding

        def to_parquet(self, *a, **k):
            raise OSError("disk full")

    golds = {"wind": good, "ice": _Exploding({"h3_index_res9": ["a"]})}
    with pytest.raises(OSError, match="disk full"):
        _decorate_and_write(golds, tmp_path, add_cumulative=False)
    assert (tmp_path / "wind.parquet").exists()


@pytest.mark.unit
def test_iter_hazards_retains_only_the_parent_golds(monkeypatch) -> None:
    """The property that makes a state-year fit: retention is O(1), not O(16).

    Checked by reading the generator's own ``parents`` dict between yields,
    rather than by measuring memory, which would be flaky. Holding all sixteen
    golds peaked at 25 GB RSS on Rhode Island at res 8 over 365 days; keeping
    only wind and ice is what bounds it.
    """
    import pandas as pd

    from hazard_platform.orchestration import state_runner as sr

    calls: list[str] = []

    def _stub(name: str):
        def _run(_met, _sup, parents):
            calls.append(name)
            # Each dependent must find its parents already present.
            if name in ("salt_spray", "wind_fatigue", "thermal_sag"):
                assert "wind" in parents, f"{name} ran before wind"
            if name == "galloping":
                assert {"wind", "ice"} <= set(parents), "galloping ran too early"
            return pd.DataFrame({"h3_index_res9": ["a"], f"{name}_col": [1.0]})
        return _run

    names = [n for n, _ in sr._HAZARD_SEQUENCE]
    monkeypatch.setattr(
        sr, "_HAZARD_SEQUENCE", tuple((n, _stub(n)) for n in names),
    )

    gen = sr._iter_hazards(pd.DataFrame(), {})
    retained: list[int] = []
    for _name, gold in gen:
        held = gen.gi_frame.f_locals["parents"]
        retained.append(len(held))
        assert set(held) <= set(sr.PARENT_GOLDS), (
            f"retaining a non-parent gold: {sorted(set(held) - set(sr.PARENT_GOLDS))}"
        )
        del gold

    assert calls == names, "hazards did not run in the declared order"
    assert max(retained) <= len(sr.PARENT_GOLDS), retained


@pytest.mark.unit
def test_run_hazards_dict_form_still_returns_every_gold() -> None:
    """The dict wrapper must stay equivalent, since callers and tests use it."""
    import pandas as pd

    from hazard_platform.orchestration import state_runner as sr

    names = [n for n, _ in sr._HAZARD_SEQUENCE]
    seq = tuple(
        (n, (lambda nm: lambda _m, _s, _p: pd.DataFrame({nm: [1.0]}))(n))
        for n in names
    )
    original = sr._HAZARD_SEQUENCE
    sr._HAZARD_SEQUENCE = seq
    try:
        got = sr._run_hazards(pd.DataFrame(), {})
    finally:
        sr._HAZARD_SEQUENCE = original
    assert sorted(got) == sorted(names)



@pytest.mark.unit
class TestTheDepositionTiers:
    """Corrosion's ISO 9223 chemistry comes from the best source reachable.

    The tiers are not interchangeable and the difference is not cosmetic:
    TDep supplies the TOTAL deposition ISO 9223 specifies, NTN supplies only
    the wet arm, and a run that silently fell back would report categories
    that are a floor while looking identical to one that did not. So the tier
    actually used is returned, not just logged.
    """

    LATS = np.array([41.8, 42.0])
    LONS = np.array([-71.4, -72.0])

    @staticmethod
    def _grid(value: float):
        from hazard_platform.sources.nadp import DepositionGrid

        return DepositionGrid(
            values=np.full((800, 1200), value), ion="x", year=2019,
            origin_x=-2364000.0, origin_y=3174000.0, pixel_size_m=4000.0,
        )

    def test_tdep_total_is_preferred(self, monkeypatch, tmp_path) -> None:
        from hazard_platform.orchestration import state_runner

        monkeypatch.setattr(
            state_runner._tdep, "fetch_tdep_grid",
            lambda *a, **k: self._grid(1.0),
        )
        chloride, sulfur, source = state_runner._sample_deposition(
            self.LATS, self.LONS, tmp_path,
        )
        assert source == "NADP TDep total"
        # 1 kg/ha/yr of chloride is 100/365.25 mg/m2/day.
        assert chloride[0] == pytest.approx(100.0 / 365.25)
        # ...and 1 kg-S/ha/yr is that times 64.06/32.06 as SO2.
        assert sulfur[0] == pytest.approx(100.0 / 365.25 * 64.06 / 32.06)

    def test_the_sulfur_stoichiometry_differs_from_the_ntn_path(self) -> None:

        """TDep's total is elemental S; NTN measures the sulfate ion.

        Using NTN's factor on ``s_tw`` would understate sulfur threefold, and
        both are plausible-looking numbers in the same units.
        """
        from hazard_platform.sources import nadp, tdep

        assert tdep.SULFUR_TO_SO2 == pytest.approx(1.998, abs=1e-3)
        assert nadp.SULFATE_TO_SO2 == pytest.approx(0.667, abs=1e-3)
        assert tdep.SULFUR_TO_SO2 / nadp.SULFATE_TO_SO2 == pytest.approx(
            3.0, abs=0.01,
        )

    def test_an_unreachable_tdep_falls_back_to_ntn_wet(
        self, monkeypatch, tmp_path,
    ) -> None:
        from hazard_platform.orchestration import state_runner

        def boom(*args, **kwargs):
            raise OSError("gaftp is down")

        monkeypatch.setattr(state_runner._tdep, "fetch_tdep_grid", boom)
        monkeypatch.setattr(
            state_runner._nadp, "fetch_deposition_grid",
            lambda *a, **k: self._grid(1.0),
        )
        chloride, sulfur, source = state_runner._sample_deposition(
            self.LATS, self.LONS, tmp_path,
        )
        assert source == "NADP NTN wet"
        assert chloride[0] == pytest.approx(100.0 / 365.25)
        assert sulfur[0] == pytest.approx(100.0 / 365.25 * (32.06 / 96.06)
                                          * (64.06 / 32.06))

    def test_both_unreachable_reports_constant_and_returns_nothing(
        self, monkeypatch, tmp_path,
    ) -> None:
        from hazard_platform.orchestration import state_runner

        def boom(*args, **kwargs):
            raise OSError("offline")

        monkeypatch.setattr(state_runner._tdep, "fetch_tdep_grid", boom)
        monkeypatch.setattr(state_runner._nadp, "fetch_deposition_grid", boom)
        chloride, sulfur, source = state_runner._sample_deposition(
            self.LATS, self.LONS, tmp_path,
        )
        assert (chloride, sulfur, source) == (None, None, "constant")

    def test_a_failed_tier_never_raises(self, monkeypatch, tmp_path) -> None:
        from hazard_platform.orchestration import state_runner

        """Deposition is an enrichment, not a dependency; losing it must not
        take a whole state run down."""
        def boom(*args, **kwargs):
            raise RuntimeError("TDep did not return a zip")

        monkeypatch.setattr(state_runner._tdep, "fetch_tdep_grid", boom)
        monkeypatch.setattr(state_runner._nadp, "fetch_deposition_grid", boom)
        state_runner._sample_deposition(self.LATS, self.LONS, tmp_path)
