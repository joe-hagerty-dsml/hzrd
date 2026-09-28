"""Tests for the real-transmission-line source and the conductor H3 layer.

Every test is offline: the network fetch is exercised through its file cache,
and the geometry maths is checked against hand-built lines whose answers are
known analytically.

The layer exists to replace ``line_bearing_deg = 90.0``, a constant that three
hazards resolve wind against. Measured on Rhode Island's 176 HIFLD segments,
only about 20 % of conductor-carrying cells actually run within 15 degrees of
east-west, and the constant sent two hazards wrong in OPPOSITE directions:
galloping onset went to identically zero under a westerly wind (a parallel
wind has no crosswind component, so the hazard cannot fire), while thermal sag
was overstated by ~0.44 m of sag (a parallel wind gets only the 0.35
parallel-wind cooling floor, so the conductor runs hotter).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import h3
import pytest

from hazard_platform.sources import transmission as tx


@pytest.mark.unit
class TestSegmentGeometry:
    def test_bearing_of_the_cardinal_axes(self) -> None:
        assert tx.segment_bearing(0.0, 41.5, 0.0, 41.6) == pytest.approx(0.0)
        assert tx.segment_bearing(0.0, 41.5, 0.1, 41.5) == pytest.approx(90.0)

    def test_bearing_is_an_AXIS_not_a_direction(self) -> None:
        """A line drawn either way round is the same line.

        This is the property that makes the averaging in
        :func:`axial_mean_deg` correct, so pin it directly.
        """
        forward = tx.segment_bearing(-71.4, 41.7, -71.3, 41.8)
        reverse = tx.segment_bearing(-71.3, 41.8, -71.4, 41.7)
        assert forward == pytest.approx(reverse)
        assert 0.0 <= forward < 180.0

    def test_length_is_symmetric_and_scales(self) -> None:
        a = tx.segment_km(-71.4, 41.7, -71.3, 41.7)
        b = tx.segment_km(-71.3, 41.7, -71.4, 41.7)
        assert a == pytest.approx(b)
        # One degree of longitude at 41.7 N is ~83 km.
        assert tx.segment_km(-71.0, 41.7, -70.0, 41.7) == pytest.approx(83.0, abs=1.0)


@pytest.mark.unit
class TestAxialMean:
    def test_mean_of_ten_and_one_seventy_is_near_north(self) -> None:
        """The whole reason for doubling the angle.

        Two lines at 10 and 170 degrees are nearly parallel, both running
        roughly north-south. A naive arithmetic mean gives 90 - exactly
        perpendicular to both, and the worst possible answer.
        """
        s = math.sin(math.radians(20.0)) + math.sin(math.radians(340.0))
        c = math.cos(math.radians(20.0)) + math.cos(math.radians(340.0))
        got = tx.axial_mean_deg(s, c)
        assert got == pytest.approx(0.0, abs=1e-9) or got == pytest.approx(180.0, abs=1e-9)
        naive = (10.0 + 170.0) / 2.0
        assert abs(naive - 90.0) < 1e-9  # the answer we are avoiding

    def test_mean_of_identical_axes_is_that_axis(self) -> None:
        d = math.radians(2 * 35.0)
        assert tx.axial_mean_deg(3 * math.sin(d), 3 * math.cos(d)) == pytest.approx(35.0)


def _line(coords: list[tuple[float, float]], **props) -> dict:
    base = {"ID": "X1", "TYPE": "AC; OVERHEAD", "VOLTAGE": 115.0,
            "VOLT_CLASS": "100-161", "OWNER": "TEST", "STATUS": "IN SERVICE"}
    base.update(props)
    return {"properties": base,
            "geometry": {"type": "LineString", "coordinates": [list(c) for c in coords]}}


@pytest.mark.unit
class TestConductorCells:
    def test_conductor_length_is_conserved(self) -> None:
        """The per-cell lengths must sum back to the input length.

        Apportioning by walking a segment is only trustworthy if nothing is
        double-counted or dropped; on the real Rhode Island extract this holds
        to 617.5 km at resolutions 8, 9 and 10 alike.
        """
        line = _line([(-71.5, 41.6), (-71.3, 41.8)])
        expected = tx.segment_km(-71.5, 41.6, -71.3, 41.8)
        for res in (8, 9, 10):
            df = tx.conductor_cells([line], resolution=res)
            assert df["conductor_km"].sum() == pytest.approx(expected, rel=1e-9)

    def test_the_walk_skips_no_cell_along_a_line(self) -> None:
        """Consecutive cells along the route must be H3 neighbours.

        A coarse walk step would hop over a cell, leaving a conductor cell
        unscored - invisible in any aggregate, and exactly the sort of gap
        this layer exists to remove.
        """
        df = tx.conductor_cells(
            [_line([(-71.55, 41.55), (-71.25, 41.85)])], resolution=9,
        )
        cells = set(df["h3_index"])
        # Every cell must touch at least one other cell in the set.
        for cell in cells:
            ring = set(h3.grid_disk(cell, 1)) - {cell}
            assert ring & cells, f"{cell} is isolated; the walk skipped a cell"

    def test_a_north_south_line_reports_a_north_south_axis(self) -> None:
        df = tx.conductor_cells([_line([(-71.4, 41.6), (-71.4, 41.8)])], resolution=9)
        for b in df["line_bearing_deg"]:
            assert min(b, 180.0 - b) < 1.0

    def test_an_east_west_line_reports_ninety(self) -> None:
        df = tx.conductor_cells([_line([(-71.5, 41.7), (-71.3, 41.7)])], resolution=9)
        assert df["line_bearing_deg"].sub(90.0).abs().max() < 1.0

    def test_spread_separates_a_single_line_from_a_crossing(self) -> None:
        """``bearing_spread_deg`` tells a through-route from a junction.

        A single bearing is meaningless where two circuits cross, and a
        consumer resolving wind onto "the" conductor axis needs to know that.
        """
        single = tx.conductor_cells(
            [_line([(-71.4, 41.70), (-71.3, 41.70)])], resolution=8,
        )
        assert single["bearing_spread_deg"].max() < 5.0
        crossing = tx.conductor_cells(
            [_line([(-71.40, 41.70), (-71.30, 41.70)], ID="A"),
             _line([(-71.35, 41.65), (-71.35, 41.75)], ID="B")],
            resolution=8,
        )
        assert crossing["bearing_spread_deg"].max() > 20.0

    def test_underground_is_flagged_separately(self) -> None:
        """Buried conductor is not exposed to wind, ice or sag at all."""
        df = tx.conductor_cells(
            [_line([(-71.4, 41.7), (-71.35, 41.7)], TYPE="AC; UNDERGROUND")],
            resolution=9,
        )
        assert df["has_underground"].all()
        assert not df["has_overhead"].any()

    def test_voltage_and_circuit_count_aggregate(self) -> None:
        df = tx.conductor_cells(
            [_line([(-71.40, 41.70), (-71.30, 41.70)], ID="A", VOLTAGE=115.0),
             _line([(-71.40, 41.7005), (-71.30, 41.7005)], ID="B", VOLTAGE=345.0)],
            resolution=8,
        )
        assert df["max_voltage_kv"].max() == pytest.approx(345.0)
        assert df["n_circuits"].max() == 2

    def test_empty_input_returns_an_empty_frame(self) -> None:
        assert tx.conductor_cells([], resolution=9).empty

    def test_a_degenerate_zero_length_segment_is_ignored(self) -> None:
        assert tx.conductor_cells(
            [_line([(-71.4, 41.7), (-71.4, 41.7)])], resolution=9,
        ).empty

    @pytest.mark.parametrize("res", [-1, 16])
    def test_resolution_is_validated(self, res) -> None:
        with pytest.raises(ValueError, match="resolution"):
            tx.conductor_cells([], resolution=res)

    def test_walk_step_is_validated(self) -> None:
        with pytest.raises(ValueError, match="walk_step_m"):
            tx.conductor_cells([], resolution=9, walk_step_m=0.0)


@pytest.mark.unit
class TestFetchAndCache:
    def test_the_cache_is_read_without_touching_the_network(self, tmp_path) -> None:
        cache = tmp_path / "lines.geojson"
        payload = {"type": "FeatureCollection", "features": []}
        cache.write_text(json.dumps(payload))
        got = tx.fetch_transmission_lines(
            tx.BBox(-72.0, 41.0, -71.0, 42.0), cache_path=cache,
            url="https://invalid.invalid/never-called",
        )
        assert got == payload

    def test_truncation_is_raised_not_ignored(self) -> None:
        """A silently short result set would read as "fewer lines exist"."""
        with pytest.raises(RuntimeError, match="truncated"):
            tx.assert_complete({"exceededTransferLimit": True, "features": []})
        with pytest.raises(RuntimeError, match="truncated"):
            tx.assert_complete({"properties": {"exceededTransferLimit": True}})
        tx.assert_complete({"features": []})  # no flag: fine

    def test_bbox_formats_as_arcgis_expects(self) -> None:
        assert tx.BBox(-71.9, 41.1, -71.1, 42.0).as_query() == "-71.9,41.1,-71.1,42.0"


@pytest.mark.unit
class TestAgainstTheRealRhodeIslandExtract:
    """Guards on the cached HIFLD extract, if it has been fetched."""

    CACHE = Path("examples/demo_outputs/cache/hifld_transmission_ri.geojson")

    @pytest.fixture
    def features(self):
        if not self.CACHE.exists():
            pytest.skip("HIFLD extract not cached; run examples/fetch_transmission.py")
        return json.loads(self.CACHE.read_text())["features"]

    def test_the_extract_carries_the_attributes_we_depend_on(self, features) -> None:
        assert features, "empty extract"
        props = features[0]["properties"]
        for field in ("VOLTAGE", "VOLT_CLASS", "OWNER", "TYPE", "STATUS"):
            assert field in props

    def test_real_bearings_are_not_concentrated_at_ninety(self, features) -> None:
        """The finding that motivates the whole module.

        If a future extract ever WERE mostly east-west, the constant would be
        defensible and this test should be revisited rather than deleted.
        """
        df = tx.conductor_cells(features, resolution=9)
        near_ninety = df["line_bearing_deg"].sub(90.0).abs().le(15.0).mean()
        assert near_ninety < 0.5, (
            f"{near_ninety:.0%} of conductor cells run within 15 deg of "
            f"east-west; the hard-coded 90 would be nearly harmless"
        )


@pytest.mark.unit
class TestStateRunnerWiring:
    """The overlay that replaces the constant bearing in production."""

    @staticmethod
    def _conductor_frame():
        import pandas as pd
        return pd.DataFrame({
            "h3_index": ["8a2a1072b59ffff", "8a2a1072b5bffff"],
            "line_bearing_deg": [12.0, 143.0],
            "conductor_km": [0.8, 0.3],
            "bearing_spread_deg": [1.0, 2.0],
        })

    def test_measured_bearings_replace_the_default(self) -> None:
        import pandas as pd

        from hazard_platform.orchestration import state_runner as sr
        frame = pd.DataFrame({
            "h3_index_res9": ["8a2a1072b59ffff", "8a2a1072b5bffff"],
            "line_bearing_deg": [90.0, 90.0],
        })
        out = sr._apply_conductor_attributes(
            {"galloping": frame}, self._conductor_frame(),
        )["galloping"]
        assert out["line_bearing_deg"].tolist() == [12.0, 143.0]
        assert out["conductor_km"].tolist() == [0.8, 0.3]

    def test_a_cell_with_no_conductor_keeps_the_configured_default(self) -> None:
        """Cells are flagged, never dropped.

        Dropping them would change which cells appear in the gold tables, and
        HIFLD covers TRANSMISSION only - the distribution network that
        blankets the rest of the state is not in it, so "no conductor" here is
        a statement about transmission, not about wires.
        """
        import pandas as pd

        from hazard_platform.orchestration import state_runner as sr
        frame = pd.DataFrame({
            "h3_index_res9": ["8a2a1072b59ffff", "8a2a1072999ffff"],
            "line_bearing_deg": [90.0, 90.0],
        })
        out = sr._apply_conductor_attributes(
            {"galloping": frame}, self._conductor_frame(),
        )["galloping"]
        assert out["line_bearing_deg"].tolist() == [12.0, 90.0]
        assert out["conductor_km"].tolist() == [0.8, 0.0]

    def test_frames_without_a_bearing_column_are_untouched(self) -> None:
        import pandas as pd

        from hazard_platform.orchestration import state_runner as sr
        plain = pd.DataFrame({"h3_index_res9": ["8a2a1072b59ffff"]})
        out = sr._apply_conductor_attributes(
            {"plain": plain}, self._conductor_frame(),
        )["plain"]
        assert list(out.columns) == ["h3_index_res9"]

    def test_an_empty_conductor_layer_is_a_no_op(self) -> None:
        import pandas as pd

        from hazard_platform.orchestration import state_runner as sr
        frame = pd.DataFrame({
            "h3_index_res9": ["8a2a1072b59ffff"], "line_bearing_deg": [90.0],
        })
        out = sr._apply_conductor_attributes({"galloping": frame}, pd.DataFrame())
        assert out["galloping"]["line_bearing_deg"].tolist() == [90.0]

    def test_a_fetch_failure_degrades_instead_of_killing_the_run(
        self, monkeypatch, tmp_path,
    ) -> None:
        """A state run must still produce hazards with no cache and no network."""
        from hazard_platform.orchestration import state_runner as sr
        from hazard_platform.orchestration.state_bbox import StateBBox
        from hazard_platform.sources.cache import SourceCache

        def boom(*_a, **_k):
            raise OSError("network down")

        monkeypatch.setattr(sr, "_tx_fetch", boom)
        state = StateBBox(
            code="ZZ", name="Nowhere", fips="99", min_lon=-71.9,
            min_lat=41.1, max_lon=-71.1, max_lat=42.0, area_km2=1.0,
        )
        got = sr._conductor_layer(state, 9, SourceCache(tmp_path))
        assert got.empty

