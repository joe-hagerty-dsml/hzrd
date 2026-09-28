"""Tests for the SSURGO soils source and the per-cell soil layer.

All offline: SDA is exercised through its file caches and through a stubbed
query function.

The layer replaces mock soils in ``orchestration.state_runner``. The headline
measurement, on 841 Rhode Island land cells: the clay-derived hydrologic soil
group the platform used agrees with real SSURGO **21 %** of the time, and
because these soils are sandy the proxy calls almost everything group A -
free-draining - while 262 of those cells are really group D, the most
runoff-prone class. HSG accounts for depth to restrictive layer and depth to
water table, so sandy soil over a shallow water table is D with no clay in it.
"""

from __future__ import annotations

import json

import pandas as pd
import pytest

from hazard_platform.sources import soils


def _cells(n: int = 3) -> pd.DataFrame:
    return pd.DataFrame({
        "h3_index": [f"882a0658{i:02d}fffff" for i in range(n)],
        "centroid_lat": [41.5 + 0.01 * i for i in range(n)],
        "centroid_lon": [-71.5 + 0.01 * i for i in range(n)],
    })


@pytest.mark.unit
class TestHsgScale:
    def test_the_scale_is_ordered_by_infiltration(self) -> None:
        idx = soils.HSG_RUNOFF_INDEX
        assert idx["A"] < idx["B"] < idx["C"] < idx["D"]

    def test_dual_classes_take_the_wetter_reading(self) -> None:
        """A/D, B/D and C/D are "first letter when drained, D when not".

        Treating A/D as A would call a soil free-draining precisely when it is
        undrained and generating runoff, so the wet reading is the safe one.
        """
        for dual in ("A/D", "B/D", "C/D"):
            assert soils.HSG_RUNOFF_INDEX[dual] == soils.HSG_RUNOFF_INDEX["D"]


@pytest.mark.unit
class TestPropertySql:
    def test_the_depth_band_is_applied_to_every_horizon_property(self) -> None:
        sql = soils._property_sql(["1", "2"], 100)
        assert sql.count("ch.hzdept_r<100") == 4  # clay, silt, sand, awc

    def test_horizon_properties_are_thickness_weighted(self) -> None:
        """A 5 cm clay lens must not outvote a 95 cm sand body."""
        sql = soils._property_sql(["1"], 100)
        assert "ch.claytotal_r*(ch.hzdepb_r-ch.hzdept_r)" in sql
        assert "NULLIF(SUM(ch.hzdepb_r-ch.hzdept_r),0)" in sql

    def test_awc_is_summed_and_scaled_not_averaged(self) -> None:
        """AWC is a per-centimetre fraction, so it integrates over depth.

        Averaging it would give a dimensionless fraction where the consumers
        want millimetres of storage.
        """
        sql = soils._property_sql(["1"], 100)
        assert "SUM(ch.awc_r*(ch.hzdepb_r-ch.hzdept_r))*10" in sql

    def test_the_dominant_component_supplies_the_class_fields(self) -> None:
        sql = soils._property_sql(["1"], 100)
        assert "ORDER BY c.comppct_r DESC" in sql
        assert "majcompflag='Yes'" in sql


@pytest.mark.unit
class TestBatching:
    def test_points_are_split_into_batches(self) -> None:
        batches = soils._point_batches(_cells(7), 3)
        assert [len(b) for b in batches] == [3, 3, 1]

    def test_batch_ids_are_GLOBAL_so_results_map_back_correctly(self) -> None:
        """The id in the SQL indexes the whole cell list, not the chunk.

        Per-chunk ids would silently attach the second batch's soils to the
        first batch's cells - a wrong answer with no error.
        """
        batches = soils._point_batches(_cells(5), 2)
        assert [i for b in batches for i, _lon, _lat in b] == [0, 1, 2, 3, 4]


@pytest.mark.unit
class TestCellSoils:
    def test_water_map_units_are_flagged_not_silently_zeroed(self, monkeypatch) -> None:
        """"Water" is a real SSURGO map unit with a mukey and no horizons.

        Every property comes back null, which is correct - there is no soil - so
        the flag exists to stop a consumer reading a null clay fraction as zero
        clay. On Rhode Island land cells this is about 16 %.
        """
        cells = _cells(2)

        def _fake(sql, **_kw):
            if "CROSS APPLY" in sql:
                return [["0", "295280"], ["1", "286211"]]
            return [
                ["295280", None, None, None, None, None, None],
                ["286211", "B", "Well drained", "4.19", "67.23", "28.58", "272.8"],
            ]

        monkeypatch.setattr(soils, "sda_query", _fake)
        got = soils.cell_soils(cells)
        assert list(got["has_soil_data"]) == [False, True]
        assert pd.isna(got.loc[0, "clay_pct"])
        assert got.loc[1, "clay_pct"] == pytest.approx(4.19)

    def test_the_runoff_index_is_derived_from_the_real_class(self, monkeypatch) -> None:
        cells = _cells(1)

        def _fake(sql, **_kw):
            if "CROSS APPLY" in sql:
                return [["0", "1"]]
            return [["1", "C/D", "Poorly drained", "4.0", "30.0", "66.0", "300.0"]]

        monkeypatch.setattr(soils, "sda_query", _fake)
        got = soils.cell_soils(cells)
        assert got.loc[0, "hsg_runoff_index"] == pytest.approx(1.0)

    def test_an_unmapped_area_returns_empty_rather_than_guessing(
        self, monkeypatch,
    ) -> None:
        """Open ocean beyond the survey boundary has no map unit at all."""
        monkeypatch.setattr(soils, "sda_query", lambda *a, **k: [])
        assert soils.cell_soils(_cells(2)).empty

    def test_caches_are_used_without_touching_the_network(self, tmp_path) -> None:
        mukeys = tmp_path / "mukeys.json"
        props = tmp_path / "props.json"
        mukeys.write_text(json.dumps([
            {"h3_index": "882a065800fffff", "mukey": "1"},
        ]))
        props.write_text(json.dumps([{
            "mukey": "1", "hydgrp": "B", "drainagecl": "Well drained",
            "clay_pct": 5.0, "silt_pct": 30.0, "sand_pct": 65.0, "awc_mm": 200.0,
        }]))
        got = soils.cell_soils(
            _cells(1), mukey_cache=mukeys, property_cache=props,
            url="https://invalid.invalid/never-called",
        )
        assert len(got) == 1
        assert got.loc[0, "hydgrp"] == "B"
        assert bool(got.loc[0, "has_soil_data"])


@pytest.mark.unit
class TestStateRunnerWiring:
    def test_measured_soils_replace_the_mock_and_carry_the_real_class(self) -> None:
        from hazard_platform.orchestration import state_runner as sr

        sup = pd.DataFrame({
            "h3_index_res9": ["a", "b"],
            "clay_pct": [20.0, 20.0],
            "silt_pct": [40.0, 40.0],
            "sand_pct": [40.0, 40.0],
        })
        measured = pd.DataFrame({
            "h3_index": ["a"],
            "clay_pct": [4.0], "silt_pct": [30.0], "sand_pct": [66.0],
            "hydgrp": ["D"], "drainagecl": ["Poorly drained"],
            "awc_mm": [300.0], "hsg_runoff_index": [1.0],
            "has_soil_data": [True],
        })
        out = sr._apply_soil_attributes(sup, measured)
        assert out.loc[0, "clay_pct"] == pytest.approx(4.0)
        assert out.loc[1, "clay_pct"] == pytest.approx(20.0), "mock must survive"
        assert out.loc[0, "ssurgo_hydgrp"] == "D"
        assert pd.isna(out.loc[1, "ssurgo_hydgrp"])

    def test_cells_without_horizon_data_keep_the_mock(self) -> None:
        from hazard_platform.orchestration import state_runner as sr

        sup = pd.DataFrame({
            "h3_index_res9": ["a"], "clay_pct": [20.0],
            "silt_pct": [40.0], "sand_pct": [40.0],
        })
        water = pd.DataFrame({
            "h3_index": ["a"], "clay_pct": [None], "silt_pct": [None],
            "sand_pct": [None], "hydgrp": [None], "drainagecl": [None],
            "awc_mm": [None], "hsg_runoff_index": [None],
            "has_soil_data": [False],
        })
        out = sr._apply_soil_attributes(sup, water)
        assert out.loc[0, "clay_pct"] == pytest.approx(20.0)

    def test_an_empty_layer_is_a_no_op(self) -> None:
        from hazard_platform.orchestration import state_runner as sr

        sup = pd.DataFrame({"h3_index_res9": ["a"], "clay_pct": [20.0]})
        assert sr._apply_soil_attributes(sup, pd.DataFrame()).equals(sup)

    def test_flood_uses_the_REAL_hsg_not_the_clay_proxy(self) -> None:
        """The load-bearing assertion of this whole change.

        Low clay over a shallow water table is hydrologic group D - the most
        runoff-prone class - and the clay proxy calls it A, free-draining. That
        disagreement is the common case here: on 841 Rhode Island land cells the
        proxy was right 21 % of the time, and 262 cells it called A are really D.

        Without this test, reverting flood to the proxy passes everything.
        """
        import numpy as np

        from hazard_platform.config.models import (
            BoundingBox,
            CoastMockConfig,
            DomainConfig,
            LandcoverMockConfig,
            MarineMockConfig,
            MockConfig,
            SoilsMockConfig,
            TerrainMockConfig,
        )
        from hazard_platform.orchestration import state_runner as sr

        domain = DomainConfig(
            name="ri", state_fips="44",
            bounding_box=BoundingBox(
                min_lon=-71.9, max_lon=-71.1, min_lat=41.1, max_lat=42.0,
            ),
            mock=MockConfig(
                seed=42,
                terrain=TerrainMockConfig(
                    elevation_range_m=(0, 250), mean_elevation_m=60,
                ),
                soils=SoilsMockConfig(
                    dominant_textures=["loam"], drainage_classes=["well_drained"],
                ),
                landcover=LandcoverMockConfig(nlcd_classes=[11, 21, 41]),
                coast=CoastMockConfig(max_distance_km=60),
                marine=MarineMockConfig(
                    wave_height_range_m=(0, 3), surge_height_range_m=(0, 2),
                ),
            ),
        )
        grid = pd.DataFrame({
            "h3_index_res9": ["892a100d003ffff", "892a100d007ffff"],
            "grid_cell_id": ["g1", "g2"],
            "h3_res7": ["892a100ffff"] * 2,
            "h3_res8": ["892a100d0ffff"] * 2,
            "centroid_lat": [41.7, 41.75],
            "centroid_lon": [-71.4, -71.3],
        })
        measured = pd.DataFrame({
            "h3_index": ["892a100d003ffff"],
            # 4 % clay: the proxy's thresholds put this in group A.
            "clay_pct": [4.0], "silt_pct": [30.0], "sand_pct": [66.0],
            "hydgrp": ["D"], "drainagecl": ["Poorly drained"],
            "awc_mm": [300.0], "hsg_runoff_index": [1.0],
            "has_soil_data": [True],
        })
        frames = sr._mock_support_frames(domain, grid, measured_soils=measured)
        flood = frames["flood"].set_index("h3_index_res9")
        assert flood.loc["892a100d003ffff", "hsg"] == "D", (
            "flood fell back to the clay proxy and called a group D soil "
            "free-draining"
        )
        assert flood.loc["892a100d003ffff", "awc_mm"] == pytest.approx(300.0)
        # The unmeasured cell still gets the proxy, which must remain a string
        # class rather than a NaN.
        assert flood.loc["892a100d007ffff", "hsg"] in set("ABCD")
        assert np.isfinite(flood.loc["892a100d007ffff", "awc_mm"])

