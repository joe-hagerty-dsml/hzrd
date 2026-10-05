"""Tests for drawing surveyed hydrography as toggleable traces.

Why traces and not mapbox ``layers``: plotly can draw GeoJSON as a layout
``layers`` entry, which fills polygons properly but is **not toggleable from
the legend** - layers are layout and the legend only toggles traces. Being able
to switch each theme on and off is the requirement, so each theme is one
``Scattermapbox`` trace with polygon rings drawn as closed lines.
"""

from __future__ import annotations

import re

import pytest

pytest.importorskip("plotly")

from hazard_platform.viz import hydrography_layers as HL


def _collection(geometries: list[dict], name: str | None = "Example Brook") -> dict:
    return {
        "type": "FeatureCollection",
        "features": [
            {"geometry": g, "properties": {"GNIS_Name": name}}
            for g in geometries
        ],
    }


LINE = {"type": "LineString", "coordinates": [[-71.5, 41.6], [-71.4, 41.7]]}
POLY = {
    "type": "Polygon",
    "coordinates": [[[-71.5, 41.6], [-71.4, 41.6], [-71.4, 41.7], [-71.5, 41.6]]],
}
MULTI = {"type": "MultiPolygon", "coordinates": [POLY["coordinates"]]}


@pytest.mark.unit
class TestGeometryFlattening:
    def test_separate_features_are_broken_not_joined(self) -> None:
        """Without a None break between features, every lake in the state
        would be connected to the next one by a spurious line."""
        traces = HL.hydrography_feature_traces(
            {"lakes": _collection([POLY, POLY])},
        )
        assert len(traces) == 1
        assert None in list(traces[0].lon)

    def test_each_polygon_ring_is_closed(self) -> None:
        traces = HL.hydrography_feature_traces({"lakes": _collection([POLY])})
        lons = [v for v in traces[0].lon if v is not None]
        assert lons[0] == lons[-1], "the ring does not close"

    def test_a_multipolygon_draws_every_part(self) -> None:
        single = HL.hydrography_feature_traces({"lakes": _collection([POLY])})
        multi = HL.hydrography_feature_traces({"lakes": _collection([MULTI])})
        assert len(list(multi[0].lon)) == len(list(single[0].lon))

    def test_lines_and_polygons_both_work(self) -> None:
        traces = HL.hydrography_feature_traces({
            "rivers": _collection([LINE]),
            "lakes": _collection([POLY]),
        })
        assert len(traces) == 2

    def test_an_unknown_geometry_type_is_skipped_not_crashed(self) -> None:
        traces = HL.hydrography_feature_traces({
            "lakes": _collection([{"type": "Point", "coordinates": [-71.5, 41.6]}]),
        })
        assert traces == []

    def test_a_feature_with_no_geometry_is_skipped(self) -> None:
        collection = {
            "type": "FeatureCollection",
            "features": [{"geometry": None, "properties": {}}],
        }
        assert HL.hydrography_feature_traces({"lakes": collection}) == []


@pytest.mark.unit
class TestTogglingAndDensity:
    def test_every_theme_is_its_own_trace(self) -> None:
        """One click has to hide every river, which needs one trace per theme
        rather than one per feature."""
        traces = HL.hydrography_feature_traces({
            "ocean": _collection([POLY]),
            "lakes": _collection([POLY]),
            "rivers": _collection([LINE]),
            "nhd_wetlands": _collection([POLY]),
        })
        assert len(traces) == 4
        assert len({t.name for t in traces}) == 4

    def test_the_dense_themes_start_hidden(self) -> None:
        """Rivers and the NWI wetlands are 110 000 vertices together and would
        bury the hazard underneath, so the reader turns them on."""
        traces = HL.hydrography_feature_traces({
            "ocean": _collection([POLY]),
            "rivers": _collection([LINE]),
            "nwi_wetlands": _collection([POLY]),
        })
        # Match on a PREFIX: the labels themselves contain " (", so splitting
        # on it truncates "Ocean / sea / bay (NHD)" to "Ocean / sea / bay".
        def visibility(prefix: str) -> object:
            return next(t for t in traces if t.name.startswith(prefix)).visible

        assert visibility("Ocean") is True
        assert visibility("Rivers") == "legendonly"
        assert visibility("Wetlands — NWI") == "legendonly"

    def test_the_feature_count_is_in_the_legend(self) -> None:
        traces = HL.hydrography_feature_traces(
            {"lakes": _collection([POLY] * 7)},
        )
        assert "(7)" in traces[0].name

    def test_the_surveyed_traces_share_one_legend_group(self) -> None:
        """Separate from the derived cell classes, so toggling the surveyed
        water does not also toggle the model's own channels."""
        traces = HL.hydrography_feature_traces({"lakes": _collection([POLY])})
        assert traces[0].legendgroup == "surveyed"

    def test_drawing_order_puts_the_big_polygons_first(self) -> None:
        """Ocean goes down before the thin river lines, which are drawn on
        top - the reverse hides the rivers under the bay."""
        keys = [layer.key for layer in HL.HYDRO_LAYER_STYLE]
        assert keys.index("ocean") < keys.index("rivers")


@pytest.mark.unit
class TestNamesAndAbsence:
    def test_an_nhd_name_is_found(self) -> None:
        traces = HL.hydrography_feature_traces(
            {"lakes": _collection([POLY], name="Alexander Lake")},
        )
        assert traces  # the name only feeds the log, so just assert it drew

    def test_an_nwi_table_prefixed_name_is_found(self) -> None:
        """NWI's properties come through as ``Wetlands.WETLAND_TYPE``; reading
        the unprefixed key is what returned zero features from the service in
        the first place."""
        collection = {
            "type": "FeatureCollection",
            "features": [{
                "geometry": POLY,
                "properties": {"Wetlands.WETLAND_TYPE": "Freshwater Emergent"},
            }],
        }
        assert HL._feature_name(
            collection["features"][0]["properties"],
        ) == "Freshwater Emergent"

    def test_a_blank_name_is_not_reported_as_a_name(self) -> None:
        assert HL._feature_name({"GNIS_Name": "   "}) == ""
        assert HL._feature_name({}) == ""

    def test_a_missing_theme_is_skipped_not_drawn_empty(self) -> None:
        """"No lakes here" and "the lake service was down" are different, and
        an empty legend entry conflates them."""
        traces = HL.hydrography_feature_traces({"lakes": _collection([POLY])})
        assert not any(t.name.startswith("Rivers") for t in traces)

    def test_an_empty_collection_draws_nothing(self) -> None:
        assert HL.hydrography_feature_traces(
            {"lakes": {"type": "FeatureCollection", "features": []}},
        ) == []

    def test_every_style_entry_says_what_it_means_for_flooding(self) -> None:
        for layer in HL.HYDRO_LAYER_STYLE:
            assert len(layer.note) > 20, layer.key
            assert layer.color.startswith("#"), layer.key


@pytest.mark.unit
class TestAddingToAFigure:
    def test_traces_are_appended_to_an_existing_map(self) -> None:
        import plotly.graph_objects as go

        figure = go.Figure()
        figure.add_trace(go.Scattermapbox(lon=[-71.5], lat=[41.6]))
        HL.add_hydrography_traces(figure, {"lakes": _collection([POLY])})
        assert len(figure.data) == 2

    def test_the_result_needs_no_tiles(self) -> None:
        import plotly.graph_objects as go

        from hazard_platform.viz import offline as O

        figure = go.Figure()
        HL.add_hydrography_traces(figure, {"lakes": _collection([POLY])})
        figure.update_layout(mapbox={"style": O.OFFLINE_BASEMAP})
        O.assert_self_contained(
            figure.to_html(full_html=True, include_plotlyjs=False),
        )


@pytest.mark.unit
class TestDrapingOntoThe3DSurface:
    """``hydrography_3d_traces`` samples the figure's OWN mesh, so a river sits
    on the valley floor the surface draws rather than on a flat plane."""

    @staticmethod
    def _mesh(descending: bool = False):
        import numpy as np

        lon = np.linspace(-71.5, -71.4, 11)
        lat = np.linspace(41.6, 41.7, 9)
        if descending:
            lat = lat[::-1]
        mesh_lon, mesh_lat = np.meshgrid(lon, lat)
        # A ramp in latitude only: elevation == (lat - 41.6) * 10000, so the
        # expected height at any vertex is computable by hand.
        elevation = (mesh_lat - 41.6) * 10_000.0
        return mesh_lon, mesh_lat, elevation

    def _traces(self, collections, descending=False, **kwargs):
        mesh_lon, mesh_lat, elevation = self._mesh(descending)
        return HL.hydrography_3d_traces(
            collections, mesh_lon=mesh_lon, mesh_lat=mesh_lat,
            elevation=elevation, z_exaggeration=1.0, **kwargs,
        )

    def test_a_vertex_takes_the_elevation_beneath_it(self) -> None:
        traces = self._traces({"lakes": _collection([LINE])}, lift_m=0.0)
        zs = [v for v in traces[0].z if v == v]
        # LINE runs from lat 41.6 (0 m) to 41.7 (1000 m) and closes back.
        assert min(zs) == pytest.approx(0.0, abs=1.0)
        assert max(zs) == pytest.approx(1000.0, abs=1.0)

    def test_a_descending_latitude_mesh_gives_the_same_heights(self) -> None:
        """The surface may be built either way round; sampling it with a
        descending axis silently returns garbage rather than failing."""
        up = self._traces({"lakes": _collection([LINE])}, lift_m=0.0)
        down = self._traces(
            {"lakes": _collection([LINE])}, descending=True, lift_m=0.0,
        )
        assert list(up[0].z) == pytest.approx(
            list(down[0].z), abs=1e-6, nan_ok=True,
        )

    def test_the_lift_clears_the_surface(self) -> None:
        """A line drawn exactly on a surface vanishes into it at grazing
        camera angles."""
        flat = self._traces({"lakes": _collection([LINE])}, lift_m=0.0)
        lifted = self._traces({"lakes": _collection([LINE])}, lift_m=60.0)
        assert next(iter(lifted[0].z)) == pytest.approx(
            next(iter(flat[0].z)) + 60.0,
        )

    def test_the_exaggeration_matches_the_surface(self) -> None:
        """The surface is plotted at z*exaggeration, so a line at true
        elevation would sink through it everywhere above sea level."""
        mesh_lon, mesh_lat, elevation = self._mesh()
        plain, exaggerated = (
            HL.hydrography_3d_traces(
                {"lakes": _collection([LINE])}, mesh_lon=mesh_lon,
                mesh_lat=mesh_lat, elevation=elevation,
                z_exaggeration=z, lift_m=0.0,
            )[0]
            for z in (1.0, 30.0)
        )
        assert max(v for v in exaggerated.z if v == v) == pytest.approx(
            30.0 * max(v for v in plain.z if v == v),
        )

    def test_feature_breaks_survive_as_nan(self) -> None:
        """A None break is what stops one lake joining the next; Scatter3d
        needs it as NaN in all three axes or the gap closes up in z."""
        traces = self._traces({"lakes": _collection([POLY, POLY])})
        zs = list(traces[0].z)
        assert any(v != v for v in zs), "no NaN break in z"
        gaps = [i for i, v in enumerate(traces[0].x) if v is None or v != v]
        assert all(zs[i] != zs[i] for i in gaps), "a break is not NaN in z"

    def test_an_absent_theme_draws_nothing(self) -> None:
        assert self._traces({"lakes": {"type": "FeatureCollection",
                                       "features": []}}) == []

    def test_the_dense_themes_start_hidden(self) -> None:
        """110 000 vertices of NWI wetland on load would bury the hazard."""
        traces = self._traces({
            "lakes": _collection([POLY]),
            "nwi_wetlands": _collection([POLY]),
            "rivers": _collection([LINE]),
        })
        # Split on the trailing " (N)" count only. Splitting on " (" - which
        # I have now done wrongly seven times - eats the " (NHD)" that is part
        # of the label itself.
        visible = {
            re.sub(r" \(\d+\)$", "", t.name): t.visible for t in traces
        }
        assert visible == {
            "Lakes & reservoirs (NHD)": True,
            "Wetlands — NWI 25+ acres": "legendonly",
            "Rivers & streams (NHD)": "legendonly",
        }

    def test_they_are_3d_traces_not_map_traces(self) -> None:
        traces = self._traces({"lakes": _collection([POLY])})
        assert type(traces[0]).__name__ == "Scatter3d"


@pytest.mark.unit
class TestOutOfDomainVerticesAreDropped:
    """``fill_value=None`` reads like nearest-edge and is actually unbounded
    linear extrapolation. On the real RI render it put NWI wetland vertices at
    +70,809 m and ocean vertices at -5,373 m on a surface spanning 0-234 m;
    plotly then auto-ranged the scene to the outlier and the terrain collapsed
    to a flat sheet."""

    @staticmethod
    def _mesh():
        import numpy as np

        # A steep ramp, so extrapolating any distance is visibly wrong.
        lon = np.linspace(-71.5, -71.4, 11)
        lat = np.linspace(41.6, 41.7, 9)
        mesh_lon, mesh_lat = np.meshgrid(lon, lat)
        return mesh_lon, mesh_lat, (mesh_lat - 41.6) * 10_000.0

    def _traces(self, collections):
        mesh_lon, mesh_lat, elevation = self._mesh()
        return HL.hydrography_3d_traces(
            collections, mesh_lon=mesh_lon, mesh_lat=mesh_lat,
            elevation=elevation, z_exaggeration=1.0, lift_m=0.0,
        )

    def test_a_vertex_past_the_edge_is_not_extrapolated(self) -> None:
        far = {
            "type": "FeatureCollection",
            "features": [{
                "geometry": {
                    "type": "LineString",
                    # Starts inside, runs 5 degrees north of the mesh.
                    "coordinates": [[-71.45, 41.65], [-71.45, 46.7]],
                },
                "properties": {"GNIS_Name": "Long Brook"},
            }],
        }
        zs = list(self._traces({"lakes": far})[0].z)
        inside = [v for v in zs if v == v]
        # The ramp tops out at 1000 m; linear extrapolation would reach
        # 5 degrees x 10000 = 50 km.
        assert max(inside) <= 1000.0 + 1e-6, f"extrapolated to {max(inside)}"
        assert any(v != v for v in zs), "the out-of-domain vertex was kept"

    def test_the_z_range_stays_within_the_surface(self) -> None:
        """The property that actually matters: no draped vertex may exceed the
        surface it is draped on."""
        import numpy as np

        _, _, elevation = self._mesh()
        wide = {
            "type": "FeatureCollection",
            "features": [{
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[
                        [-75.0, 38.0], [-68.0, 38.0],
                        [-68.0, 45.0], [-71.45, 41.65], [-75.0, 38.0],
                    ]],
                },
                "properties": {"GNIS_Name": "Wide Bay"},
            }],
        }
        zs = np.array([v for v in self._traces({"ocean": wide})[0].z
                       if v == v])
        assert zs.min() >= np.nanmin(elevation) - 1e-6
        assert zs.max() <= np.nanmax(elevation) + 1e-6

    def test_a_theme_entirely_outside_draws_nothing(self) -> None:
        """An empty trace in the legend sends the reader hunting for it."""
        elsewhere = {
            "type": "FeatureCollection",
            "features": [{
                "geometry": {
                    "type": "LineString",
                    "coordinates": [[-120.0, 36.0], [-119.0, 37.0]],
                },
                "properties": {"GNIS_Name": "California Creek"},
            }],
        }
        assert self._traces({"rivers": elsewhere}) == []
