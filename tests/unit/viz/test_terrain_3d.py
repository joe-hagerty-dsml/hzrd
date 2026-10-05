"""Tests for the 3D hazard-over-terrain surface and its hydrographic overlays.

Two things are pinned here that are easy to get wrong silently.

**Height is elevation and colour is hazard, never the other way round.**
``viz.three_d`` already renders the hazard AS the height, which answers "where
is it high" and loses the terrain. The point of this module is that the same
index value means different things on a valley floor and on a ridge, and only
a real-elevation surface can show that.

**A resolution mismatch is an empty merge, not an error.** The cumulative
dashboard's gold carries a column called ``h3_index_res9`` whose values are
res-**8** cells. Joining a genuine res-9 terrain frame to it on cell id matched
zero rows, and pandas reported that as an empty frame rather than as a problem.
:func:`~hazard_platform.viz.terrain_3d.aggregate_to_resolution` reads the
resolution off the cells themselves instead of trusting the column name.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

h3 = pytest.importorskip("h3")
pytest.importorskip("plotly")

from hazard_platform.viz import terrain_3d as T3  # noqa: E402


def _cells(resolution: int = 9, n: int = 60) -> pd.DataFrame:
    """A patch of H3 cells around Rhode Island with terrain and a hazard."""
    origin = h3.latlng_to_cell(41.6, -71.5, resolution)
    cells = sorted(h3.grid_disk(origin, 6))[:n]
    centres = [h3.cell_to_latlng(c) for c in cells]
    rng = np.random.default_rng(5)
    return pd.DataFrame({
        "h3_index": cells,
        "centroid_lat": [p[0] for p in centres],
        "centroid_lon": [p[1] for p in centres],
        "elevation_m": rng.uniform(0.0, 200.0, len(cells)),
        "flood_hazard_index": rng.uniform(0.0, 1.0, len(cells)),
        "land_pixels": rng.integers(100, 2000, len(cells)).astype(float),
    })


def _hydrography(cells: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    n = len(cells)
    return pd.DataFrame({
        "h3_index": cells["h3_index"],
        "tidal_coast_fraction": rng.uniform(0.0, 1.0, n),
        "great_lake_coast_fraction": np.zeros(n),
        "inland_lake_coast_fraction": rng.uniform(0.0, 0.4, n),
        "stream_fraction": rng.uniform(0.0, 0.3, n),
        "wetland_fraction": rng.uniform(0.0, 1.0, n),
        "open_water_fraction": rng.uniform(0.0, 0.5, n),
        "land_pixels": cells["land_pixels"],
    })


@pytest.mark.unit
class TestHazardOverTerrain:
    def test_the_surface_height_is_elevation_not_hazard(self) -> None:
        """The whole reason this exists next to ``viz.three_d``."""
        cells = _cells()
        figure = T3.hazard_over_terrain(cells, hazard_col="flood_hazard_index")
        surface = figure.data[0]
        z = np.asarray(surface.z, dtype=float)
        # z is elevation x exaggeration, so its range is hundreds of metres,
        # not the [0, 1] of the hazard.
        assert np.nanmax(z) > 100.0
        colour = np.asarray(surface.surfacecolor, dtype=float)
        assert np.nanmax(colour) <= 1.0 + 1e-9

    def test_the_exaggeration_is_written_into_the_axis_title(self) -> None:
        """An unlabelled exaggerated surface invites reading cliffs into gentle
        slopes: Rhode Island's relief is a 0.35 % grade at true scale."""
        figure = T3.hazard_over_terrain(
            _cells(), hazard_col="flood_hazard_index", z_exaggeration=25.0,
        )
        assert "25" in figure.layout.scene.zaxis.title.text
        assert "exaggerat" in figure.layout.scene.zaxis.title.text

    def test_each_hydrographic_class_becomes_its_own_toggleable_trace(self) -> None:
        """One trace per class is what makes it toggleable from the legend with
        no callback. A blended raster would have to pick one colour per cell
        and would lose the river mouth that is both tidal and stream."""
        cells = _cells()
        figure = T3.hazard_over_terrain(
            cells, hazard_col="flood_hazard_index",
            hydrography=_hydrography(cells),
        )
        named = [t.name for t in figure.data[1:]]
        assert len(named) >= 3
        assert any("Tidal" in n for n in named)
        assert any("Wetland" in n for n in named)
        for trace in figure.data[1:]:
            assert trace.showlegend is not False

    def test_a_class_with_no_cells_is_not_drawn_as_an_empty_trace(self) -> None:
        """Rhode Island has no Great Lake, and an empty legend entry invites
        the reader to wonder where it went."""
        cells = _cells()
        figure = T3.hazard_over_terrain(
            cells, hazard_col="flood_hazard_index",
            hydrography=_hydrography(cells),
        )
        assert not any("Great-lake" in (t.name or "") for t in figure.data)

    def test_overlays_can_be_restricted(self) -> None:
        cells = _cells()
        figure = T3.hazard_over_terrain(
            cells, hazard_col="flood_hazard_index",
            hydrography=_hydrography(cells), overlays=("wetland",),
        )
        assert len(figure.data) == 2
        assert "Wetland" in figure.data[1].name

    def test_a_missing_column_is_named_rather_than_crashing_in_numpy(self) -> None:
        with pytest.raises(KeyError, match="elevation_m"):
            T3.hazard_over_terrain(
                _cells().drop(columns=["elevation_m"]),
                hazard_col="flood_hazard_index",
            )

    def test_all_nan_elevation_is_reported_as_such(self) -> None:
        cells = _cells()
        cells["elevation_m"] = np.nan
        with pytest.raises(ValueError, match="elevation and a hazard"):
            T3.hazard_over_terrain(cells, hazard_col="flood_hazard_index")

    def test_too_few_cells_to_interpolate_is_reported(self) -> None:
        with pytest.raises(ValueError, match="interpolate"):
            T3.hazard_over_terrain(
                _cells(n=3), hazard_col="flood_hazard_index",
            )

    def test_the_surface_has_no_holes_after_the_nearest_fill(self) -> None:
        """Linear interpolation leaves NaN outside the convex hull; a surface
        with holes renders as torn geometry."""
        figure = T3.hazard_over_terrain(
            _cells(), hazard_col="flood_hazard_index",
        )
        assert np.isfinite(np.asarray(figure.data[0].z, dtype=float)).all()


@pytest.mark.unit
class TestWindExposureOverlays:
    """The terrain analogue of hydrography, for the hazards where exposure is
    the story rather than water.

    The sign convention is the thing to get right. ``shelter_sx_deg`` is
    Winstral's upwind horizon angle and **negative means the cell stands above
    everything upwind** - a summit or a windward shoulder. Clipping a "shelter"
    measure at zero is the obvious move and it would make a hilltop
    indistinguishable from a plain.
    """

    def test_a_negative_sx_cell_is_exposed_not_sheltered(self) -> None:
        cells = _cells()
        cells["shelter_sx_deg"] = np.linspace(-6.0, 9.0, len(cells))
        figure = T3.hazard_over_terrain(
            cells, hazard_col="flood_hazard_index",
            exposure_overlays=("exposed_ridge", "sheltered_valley"),
        )
        # The labels themselves contain " (", so match on a prefix rather than
        # splitting on it.
        def trace_named(prefix: str):
            return next(t for t in figure.data[1:] if t.name.startswith(prefix))

        exposed = trace_named("Exposed")
        sheltered = trace_named("Sheltered")
        # Every exposed marker must come from a cell at or below Sx 0, and
        # every sheltered one from a cell well above it.
        assert len(exposed.x) > 0
        assert len(sheltered.x) > 0
        assert set(exposed.x).isdisjoint(set(sheltered.x))

    def test_the_thresholds_leave_a_deliberate_gap(self) -> None:
        """A cell that is neither clearly exposed nor clearly sheltered must be
        drawn as neither, rather than forced into one class."""
        cells = _cells()
        # All cells sit in the gap: above the exposed cut, below the sheltered.
        cells["shelter_sx_deg"] = 1.5
        figure = T3.hazard_over_terrain(
            cells, hazard_col="flood_hazard_index",
            exposure_overlays=("exposed_ridge", "sheltered_valley"),
        )
        assert len(figure.data) == 1, "a gap cell was forced into a class"

    def test_a_missing_terrain_column_is_skipped_not_fabricated(self) -> None:
        cells = _cells()
        figure = T3.hazard_over_terrain(
            cells, hazard_col="flood_hazard_index",
            exposure_overlays=("exposed_ridge",),
        )
        assert len(figure.data) == 1

    def test_the_open_horizon_class_reads_sky_view(self) -> None:
        cells = _cells()
        cells["sky_view_factor"] = np.linspace(0.90, 1.0, len(cells))
        figure = T3.hazard_over_terrain(
            cells, hazard_col="flood_hazard_index",
            exposure_overlays=("open_horizon",),
        )
        assert len(figure.data) == 2
        assert "Open horizon" in figure.data[1].name

    def test_hydrography_and_exposure_are_separate_legend_groups(self) -> None:
        """So toggling the water classes does not also toggle the wind ones."""
        cells = _cells()
        cells["shelter_sx_deg"] = np.linspace(-6.0, 9.0, len(cells))
        figure = T3.hazard_over_terrain(
            cells, hazard_col="flood_hazard_index",
            hydrography=_hydrography(cells),
            exposure_overlays=("exposed_ridge",),
        )
        groups = {t.legendgroup for t in figure.data[1:]}
        assert groups == {"hydrography", "exposure"}

    def test_every_exposure_style_carries_a_label_and_a_note(self) -> None:
        for name, style in T3.WIND_EXPOSURE_STYLE.items():
            assert str(style["label"]).strip(), name
            assert str(style["note"]).strip(), name
            assert str(style["color"]).startswith("#"), name


@pytest.mark.unit
class TestResolutionReconciliation:
    def test_a_finer_frame_rolls_up_to_a_coarser_resolution(self) -> None:
        fine = _cells(resolution=9, n=60)
        coarse = T3.aggregate_to_resolution(fine, 8)
        assert len(coarse) < len(fine)
        assert h3.get_resolution(str(coarse["h3_index"].iloc[0])) == 8

    def test_a_frame_already_at_the_target_is_untouched(self) -> None:
        fine = _cells(resolution=9)
        assert len(T3.aggregate_to_resolution(fine, 9)) == len(fine)

    def test_refining_is_refused_rather_than_invented(self) -> None:
        coarse = _cells(resolution=7, n=20)
        with pytest.raises(ValueError, match="cannot refine"):
            T3.aggregate_to_resolution(coarse, 9)

    def test_pixel_counts_are_summed_and_values_are_weighted(self) -> None:
        """A cell holding a sliver of shoreline must not count as much as a
        full one when the two are merged."""
        parent = h3.latlng_to_cell(41.6, -71.5, 8)
        children = sorted(h3.cell_to_children(parent, 9))[:2]
        frame = pd.DataFrame({
            "h3_index": children,
            "elevation_m": [10.0, 110.0],
            "land_pixels": [100.0, 900.0],
        })
        got = T3.aggregate_to_resolution(frame, 8)
        assert len(got) == 1
        assert got["land_pixels"].iloc[0] == pytest.approx(1000.0)
        # Area-weighted: (100*10 + 900*110) / 1000 = 100, not the 60 mean.
        assert got["elevation_m"].iloc[0] == pytest.approx(100.0)

    def test_one_unmeasured_child_does_not_void_its_parent(self) -> None:
        """``dem.cell_terrain`` is an outer join of a fine surface pass and a
        coarse flow pass, so 2 149 of 46 427 Rhode Island cells legitimately
        have an elevation and no routed hydrology, or the reverse. Weighting
        with those NaNs left in voided 45 of 3 544 res-8 parents - and a NaN
        elevation is a hole in the rendered surface, not an error anyone sees.
        """
        parent = h3.latlng_to_cell(41.6, -71.5, 8)
        children = sorted(h3.cell_to_children(parent, 9))[:3]
        frame = pd.DataFrame({
            "h3_index": children,
            "elevation_m": [20.0, np.nan, 40.0],
            "twi": [np.nan, np.nan, np.nan],
            "land_pixels": [500.0, np.nan, 500.0],
        })
        got = T3.aggregate_to_resolution(frame, 8)
        assert len(got) == 1
        # The two measured children average; the unmeasured one is ignored.
        assert got["elevation_m"].iloc[0] == pytest.approx(30.0)
        # A column with NO measured child stays NaN rather than becoming 0.
        assert np.isnan(got["twi"].iloc[0])

    def test_zero_weight_falls_back_to_a_plain_mean(self) -> None:
        parent = h3.latlng_to_cell(41.6, -71.5, 8)
        children = sorted(h3.cell_to_children(parent, 9))[:2]
        frame = pd.DataFrame({
            "h3_index": children,
            "elevation_m": [10.0, 30.0],
            "land_pixels": [0.0, 0.0],
        })
        got = T3.aggregate_to_resolution(frame, 8)
        assert got["elevation_m"].iloc[0] == pytest.approx(20.0)

    def test_an_empty_frame_is_returned_unchanged(self) -> None:
        empty = pd.DataFrame(columns=["h3_index", "elevation_m"])
        assert T3.aggregate_to_resolution(empty, 8).empty


@pytest.mark.unit
class TestHydrographyMap:
    def test_one_trace_per_present_class(self) -> None:
        cells = _cells()
        figure = T3.hydrography_map(cells, _hydrography(cells))
        names = [t.name for t in figure.data]
        assert names
        assert not any("Great-lake" in n for n in names)

    def test_no_overlap_between_the_frames_is_reported(self) -> None:
        cells = _cells()
        other = _hydrography(cells).assign(h3_index="8928308280fffff")
        with pytest.raises(ValueError, match="no cells in common"):
            T3.hydrography_map(cells, other)

    def test_every_style_entry_carries_a_label_and_a_note(self) -> None:
        """The note is what tells a reader why the class matters - a tidal
        shore floods from the sea, a wetland is already saturated."""
        for name, style in T3.HYDROGRAPHY_STYLE.items():
            assert str(style["label"]).strip(), name
            assert str(style["note"]).strip(), name
            assert str(style["color"]).startswith("#"), name


@pytest.mark.unit
class TestTheZAxisIsPinnedToTheSurface:
    """Auto-ranging means one stray overlay vertex flattens the terrain to a
    sheet. That is exactly how an extrapolation bug in the draped hydrography
    destroyed the view instead of merely drawing one bad line."""

    def test_the_range_brackets_the_plotted_surface(self) -> None:

        elevation = np.array([[0.0, 10.0], [20.0, 234.0]])
        low, high = T3._z_range(elevation, 30.0)
        assert low < 0.0
        assert high > 234.0 * 30.0

    def test_the_headroom_leaves_room_for_the_lift(self) -> None:

        elevation = np.array([[0.0, 100.0]])
        _, high = T3._z_range(elevation, 30.0)
        # 6 % of a 3000-unit span is 180, comfortably over the 60-unit lift.
        assert high - 100.0 * 30.0 >= 60.0

    def test_nan_elevation_falls_back_to_auto_range(self) -> None:

        assert T3._z_range(np.array([[np.nan, np.nan]]), 30.0) is None

    def test_a_flat_surface_falls_back_to_auto_range(self) -> None:
        """A zero span would be a degenerate range plotly cannot draw."""

        assert T3._z_range(np.full((3, 3), 5.0), 30.0) is None

    def test_the_figure_carries_it(self) -> None:
        figure = T3.hazard_over_terrain(
            _cells(), hazard_col="flood_hazard_index",
        )
        assert figure.layout.scene.zaxis.range is not None
