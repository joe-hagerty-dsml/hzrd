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


def _ri_domain():
    """A minimal Rhode Island domain config for the support-frame builders."""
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

    return DomainConfig(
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


def _two_cell_grid() -> pd.DataFrame:
    """Two res-9 cells, the first of which the tests treat as measured."""
    return pd.DataFrame({
        "h3_index_res9": ["892a100d003ffff", "892a100d007ffff"],
        "grid_cell_id": ["g1", "g2"],
        "h3_res7": ["892a100ffff"] * 2,
        "h3_res8": ["892a100d0ffff"] * 2,
        "centroid_lat": [41.7, 41.75],
        "centroid_lon": [-71.4, -71.3],
    })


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



@pytest.mark.unit
class TestCachesAreIncremental:
    """The cache key is a filename; its CONTENTS depend on what was requested.

    Keying by state alone was a silent defect of exactly the kind the gridMET
    reader had: a 60-cell demo run wrote a 60-entry file, and the next
    62,845-cell state run read it back and reported soil for 60 cells - which
    looks indistinguishable from "that is all the soil there is".
    """

    def test_a_subset_cache_does_not_satisfy_a_larger_request(
        self, tmp_path, monkeypatch,
    ) -> None:
        cache = tmp_path / "mukeys.json"
        cells = _cells(3)
        first = str(cells["h3_index"].iloc[0])
        cache.write_text(json.dumps([{"h3_index": first, "mukey": "111"}]))

        asked: list[str] = []

        def _fake(sql, **_kw):
            asked.append(sql)
            # ids are positional within the batch that was actually sent
            return [["0", "222"], ["1", "333"]]

        monkeypatch.setattr(soils, "sda_query", _fake)
        got = soils.fetch_cell_mukeys(cells, cache_path=cache)
        assert len(asked) == 1, "the two uncached cells must be fetched"
        assert set(got["h3_index"]) == set(cells["h3_index"].astype(str))
        assert dict(zip(got["h3_index"], got["mukey"], strict=True))[first] == "111"

    def test_cached_cells_are_not_refetched(self, tmp_path, monkeypatch) -> None:
        cache = tmp_path / "mukeys.json"
        cells = _cells(2)
        cache.write_text(json.dumps([
            {"h3_index": str(h), "mukey": "9"} for h in cells["h3_index"]
        ]))

        def _boom(*_a, **_k):
            raise AssertionError("network touched for fully-cached cells")

        monkeypatch.setattr(soils, "sda_query", _boom)
        got = soils.fetch_cell_mukeys(cells, cache_path=cache)
        assert len(got) == 2

    def test_an_unmapped_cell_is_remembered_so_it_is_not_requeried(
        self, tmp_path, monkeypatch,
    ) -> None:
        """Open water has no map unit. Without recording the negative, every
        run would re-query every water cell forever."""
        cache = tmp_path / "mukeys.json"
        cells = _cells(2)
        calls: list[int] = []

        def _fake(sql, **_kw):
            calls.append(1)
            return [["0", "555"]]          # only the first cell is mapped

        monkeypatch.setattr(soils, "sda_query", _fake)
        first = soils.fetch_cell_mukeys(cells, cache_path=cache)
        assert len(first) == 1
        stored = json.loads(cache.read_text())
        assert len(stored) == 2, "both cells recorded, one with a null mukey"
        assert sum(1 for r in stored if r["mukey"] is None) == 1

        soils.fetch_cell_mukeys(cells, cache_path=cache)
        assert len(calls) == 1, "the unmapped cell must not be re-queried"

    def test_the_result_is_restricted_to_the_cells_asked_for(
        self, tmp_path, monkeypatch,
    ) -> None:
        """A cache holding other runs' cells must not leak them into this one."""
        cache = tmp_path / "mukeys.json"
        cells = _cells(4)
        records = [{"h3_index": str(h), "mukey": "7"} for h in cells["h3_index"]]
        records.append({"h3_index": "8f1f0000000000f", "mukey": "99"})
        cache.write_text(json.dumps(records))
        monkeypatch.setattr(soils, "sda_query", lambda *a, **k: [])
        got = soils.fetch_cell_mukeys(cells, cache_path=cache)
        assert set(got["h3_index"]) == set(cells["h3_index"].astype(str))
        assert "99" not in set(got["mukey"])

    def test_the_property_cache_is_per_mukey(self, tmp_path, monkeypatch) -> None:
        cache = tmp_path / "props.json"
        cache.write_text(json.dumps([{
            "mukey": "1", "hydgrp": "B", "drainagecl": "Well drained",
            "clay_pct": 5.0, "silt_pct": 30.0, "sand_pct": 65.0, "awc_mm": 200.0,
        }]))
        asked: list[str] = []

        def _fake(sql, **_kw):
            asked.append(sql)
            return [["2", "D", "Poorly drained", "4.0", "30.0", "66.0", "300.0"]]

        monkeypatch.setattr(soils, "sda_query", _fake)
        got = soils.fetch_mukey_properties(["1", "2"], cache_path=cache)
        assert len(asked) == 1
        assert "'1'" not in asked[0], "the cached map unit must not be re-queried"
        assert set(got["mukey"]) == {"1", "2"}
        # and the merged store now holds both, so a later run needs no network
        assert {r["mukey"] for r in json.loads(cache.read_text())} == {"1", "2"}


@pytest.mark.unit
class TestDualHydrologicGroups:
    """A dual group is D undrained, and the letter has to say so.

    flood's ``hsg_to_base`` holds only A/B/C/D. An unnormalised ``"A/D"``
    matches no key and takes ``base_default`` 0.30 instead of D's 0.55, so the
    most runoff-prone soils read as average ones - and a dict miss looks exactly
    like a deliberate default, which is what kept it quiet.
    """

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [("A/D", "D"), ("B/D", "D"), ("C/D", "D"), ("A", "A"), ("D", "D"),
         ("  b  ", "B"), ("", None), (None, None)],
    )
    def test_the_design_class_is_the_undrained_one(self, raw, expected) -> None:
        assert soils.design_hydgrp(raw) == expected

    def test_a_nan_group_is_not_stringified(self) -> None:
        """float('nan') must not become the string 'NAN'."""
        assert soils.design_hydgrp(float("nan")) is None

    def test_the_design_class_agrees_with_the_runoff_index(self) -> None:
        """Both encodings must make the same call about duals, or a consumer
        that reads one will disagree with a consumer that reads the other."""
        for raw, index in soils.HSG_RUNOFF_INDEX.items():
            design = soils.design_hydgrp(raw)
            assert soils.HSG_RUNOFF_INDEX[design] == index, raw

    def test_cell_soils_exposes_both_the_raw_and_design_class(
        self, monkeypatch,
    ) -> None:
        def _fake(sql, **_kw):
            if "CROSS APPLY" in sql:
                return [["0", "1"]]
            return [["1", "A/D", "Poorly drained", "4.0", "30.0", "66.0", "300.0"]]

        monkeypatch.setattr(soils, "sda_query", _fake)
        got = soils.cell_soils(_cells(1))
        assert got.loc[0, "hydgrp"] == "A/D", "the survey's own answer survives"
        assert got.loc[0, "hydgrp_design"] == "D"

    def test_the_design_class_reaches_floods_runoff_table(self, monkeypatch) -> None:
        """The consequence, end to end: a dual-group cell must land on D's
        base coefficient rather than the default."""
        from hazard_platform.hazards.flood.config import RunoffConfig
        from hazard_platform.orchestration import state_runner as sr

        cfg = RunoffConfig()
        assert "A/D" not in cfg.hsg_to_base, "the premise of this test"

        sup = pd.DataFrame({
            "h3_index_res9": ["a"],
            "clay_pct": [4.0], "silt_pct": [30.0], "sand_pct": [66.0],
        })
        measured = pd.DataFrame([{
            "h3_index": "a", "mukey": "1", "hydgrp": "A/D",
            "hydgrp_design": "D", "drainagecl": "Poorly drained",
            "clay_pct": 4.0, "silt_pct": 30.0, "sand_pct": 66.0,
            "awc_mm": 300.0, "hsg_runoff_index": 1.0, "has_soil_data": True,
        }])
        out = sr._apply_soil_attributes(sup, measured)
        assert out.loc[0, "ssurgo_hydgrp_design"] == "D"
        assert cfg.hsg_to_base[out.loc[0, "ssurgo_hydgrp_design"]] == pytest.approx(
            0.55,
        )

    def test_flood_takes_the_DESIGN_class_for_a_dual_group(self) -> None:
        """The assertion the design-class change actually rests on.

        Without it, reverting state_runner to the raw ``ssurgo_hydgrp`` passes
        every other test: the cell still gets a value, it is just the string
        "A/D", which misses ``hsg_to_base`` and silently takes the 0.30 default
        in place of D's 0.55.
        """
        from hazard_platform.hazards.flood.config import RunoffConfig
        from hazard_platform.orchestration import state_runner as sr

        measured = pd.DataFrame({
            "h3_index": ["892a100d003ffff"],
            "clay_pct": [4.0], "silt_pct": [30.0], "sand_pct": [66.0],
            "hydgrp": ["A/D"], "hydgrp_design": ["D"],
            "drainagecl": ["Poorly drained"],
            "awc_mm": [300.0], "hsg_runoff_index": [1.0],
            "has_soil_data": [True],
        })
        frames = sr._mock_support_frames(
            _ri_domain(), _two_cell_grid(), measured_soils=measured,
        )
        hsg = frames["flood"].set_index("h3_index_res9").loc[
            "892a100d003ffff", "hsg"
        ]
        assert hsg == "D", f"flood received {hsg!r}, which misses hsg_to_base"
        assert hsg in RunoffConfig().hsg_to_base
