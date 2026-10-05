"""Tests for the hydrographic terrain classifier.

The central finding pinned here: **the DEM alone cannot see an inland lake.**
3DEP renders a lake as flat *land* at its water-surface elevation - Scituate
Reservoir is a plateau at 86 m, not a hole - so an elevation-derived water mask
finds only the sea. Run on Rhode Island from the DEM alone this module found 59
water bodies and called every one of them tidal; with NLCD open water supplied
it finds 37 tidal bodies and **292 inland lakes**, the largest being 12.77 km2
at 87.09 m, which is Scituate Reservoir (14.5 km2, ~86 m).

The sea/lake discriminator itself is the 3DEP quirk from
``sources.elevation``: open sea comes back as exactly 0.0 while a lake sits at
its own positive surface.
"""

from __future__ import annotations

import numpy as np
import pytest

from hazard_platform.sources import hydrography as H
from hazard_platform.sources.raster import RasterWindow

#: A box whose pixels are ~167 x 249 m at this latitude, so a 200 x 200 patch
#: is comfortably over the great-lake threshold and a 20 x 20 one is not.
BOX = (-71.9, 41.1, -71.1, 42.0)


def _domain() -> tuple[RasterWindow, np.ndarray]:
    """Sea at exactly 0 m, a large lake at 174 m, a small pond at 60 m."""
    elevation = np.full((400, 400), 50.0)
    elevation[:, 330:] = 0.0
    elevation[50:250, 50:250] = 174.0
    elevation[300:320, 60:80] = 60.0
    land = np.ones(elevation.shape, dtype=bool)
    land[:, 330:] = False
    land[50:250, 50:250] = False
    land[300:320, 60:80] = False
    return RasterWindow(elevation, *BOX), land


@pytest.mark.unit
class TestWaterBodyClassification:
    def test_sea_lake_and_pond_are_separated(self) -> None:
        window, land = _domain()
        bodies = H.water_bodies(window, land=land)
        kinds = sorted(bodies.kind_of.values())
        assert kinds == ["great_lake", "inland_lake", "tidal"]

    def test_the_sea_is_identified_by_its_zero_surface(self) -> None:
        """Not by connectivity to the raster edge: that rule would call a river
        leaving an inland domain an ocean."""
        window, land = _domain()
        bodies = H.water_bodies(window, land=land)
        tidal = [i for i, k in bodies.kind_of.items() if k == "tidal"]
        assert len(tidal) == 1
        assert bodies.surface_m[tidal[0]] == pytest.approx(0.0)

    def test_a_lake_at_elevation_is_not_tidal_however_large(self) -> None:
        window, land = _domain()
        bodies = H.water_bodies(window, land=land)
        for body, kind in bodies.kind_of.items():
            if kind != "tidal":
                assert bodies.surface_m[body] > H.TIDAL_ELEVATION_M

    def test_area_separates_a_great_lake_from_a_pond(self) -> None:
        window, land = _domain()
        bodies = H.water_bodies(window, land=land)
        great = [i for i, k in bodies.kind_of.items() if k == "great_lake"]
        small = [i for i, k in bodies.kind_of.items() if k == "inland_lake"]
        assert bodies.areas_km2[great[0]] >= H.GREAT_LAKE_MIN_KM2
        assert bodies.areas_km2[small[0]] < H.GREAT_LAKE_MIN_KM2

    def test_a_single_stray_pixel_is_dropped_not_made_a_lake(self) -> None:
        window, land = _domain()
        # Inside the LAND region: columns 330+ are already sea, so a pixel
        # there would just join the sea component and the test would pass
        # without testing anything.
        land[380, 10] = False
        bodies = H.water_bodies(window, land=land)
        assert bodies.dropped >= 1
        assert bodies.labels[380, 10] == 0

    def test_the_surface_is_the_median_not_the_mean(self) -> None:
        """A body with a few interpolated margin pixels must still read at its
        own level rather than being dragged toward the shore."""
        elevation = np.full((120, 120), 40.0)
        elevation[20:100, 20:100] = 90.0
        elevation[20, 20:100] = 300.0   # one contaminated margin row
        land = np.ones(elevation.shape, dtype=bool)
        land[20:100, 20:100] = False
        bodies = H.water_bodies(
            RasterWindow(elevation, *BOX), land=land,
        )
        body = next(iter(bodies.surface_m))
        assert bodies.surface_m[body] == pytest.approx(90.0)

    def test_an_all_land_window_returns_nothing_rather_than_failing(self) -> None:
        bodies = H.water_bodies(
            RasterWindow(np.full((30, 30), 100.0), *BOX),
            land=np.ones((30, 30), dtype=bool),
        )
        assert bodies.kind_of == {}
        assert not bodies.mask_of("tidal").any()


@pytest.mark.unit
class TestTheDemCannotSeeALake:
    """The measured reason NLCD is required, not merely preferred."""

    def test_a_lake_surface_reads_as_land_to_the_elevation_mask(self) -> None:
        from hazard_platform.sources.elevation import land_mask

        elevation = np.full((400, 400), 40.0)
        elevation[180:220, 180:220] = 86.0  # a reservoir, as 3DEP renders it
        window = RasterWindow(elevation, *BOX)
        assert land_mask(window).all(), "the elevation mask saw water"

    def test_the_lake_appears_only_when_land_cover_supplies_it(self) -> None:
        # 400 x 400 over this box gives ~167 x 249 m pixels, so a 40 x 40
        # patch is 17 km2 and lands below the great-lake threshold. At 80 x 80
        # the pixels are 833 x 1244 m and the same patch is 1659 km2, which
        # would be classified a great lake and test the wrong branch.
        elevation = np.full((400, 400), 40.0)
        elevation[180:220, 180:220] = 86.0
        window = RasterWindow(elevation, *BOX)
        land = np.ones(elevation.shape, dtype=bool)

        without = H.water_bodies(window, land=land)
        assert without.kind_of == {}

        open_water = np.zeros(elevation.shape, dtype=bool)
        open_water[180:220, 180:220] = True
        with_nlcd = H.water_bodies(window, land=land, water=open_water)
        assert list(with_nlcd.kind_of.values()) == ["inland_lake"]
        assert with_nlcd.surface_m[1] == pytest.approx(86.0)


@pytest.mark.unit
class TestShorelines:
    def test_each_water_kind_gets_its_own_shoreline(self) -> None:
        window, land = _domain()
        bodies = H.water_bodies(window, land=land)
        shores = H.shoreline_masks(bodies, land)
        for kind in ("tidal", "great_lake", "inland_lake"):
            assert shores[kind].any(), kind
            assert not (shores[kind] & ~land).any(), f"{kind} shore is on water"

    def test_the_classes_are_deliberately_not_exclusive(self) -> None:
        """A river mouth is legitimately both tidal shore and stream, and
        forcing one label would discard what makes it interesting."""
        # The pond has to sit within one dilation radius of the sea or the two
        # shorelines simply do not meet and the test proves nothing. At
        # dilation 40 the tidal shore reaches column 110 and a pond at columns
        # 100-120 reaches column 160, so they overlap.
        elevation = np.full((200, 200), 30.0)
        elevation[:, 150:] = 0.0              # the sea
        elevation[95:105, 100:120] = 20.0     # a pond near the shore
        land = np.ones(elevation.shape, dtype=bool)
        land[:, 150:] = False
        land[95:105, 100:120] = False
        bodies = H.water_bodies(RasterWindow(elevation, *BOX), land=land)
        shores = H.shoreline_masks(bodies, land, dilation_px=40)
        overlap = shores["tidal"] & shores["inland_lake"]
        assert overlap.any(), "no cell is near both, so the test proves nothing"


@pytest.mark.unit
class TestStreams:
    def test_a_valley_axis_carries_a_channel_and_the_ridges_do_not(self) -> None:
        jj, ii = np.meshgrid(np.arange(80), np.arange(80))
        x = (jj - 40) * 60.0
        y = (40 - ii) * 60.0
        elevation = 0.02 * y + 0.08 * np.abs(x) + 100.0
        window = RasterWindow(elevation, *BOX)
        land = np.ones(elevation.shape, dtype=bool)
        streams = H.stream_mask(
            window, land=land, drainage_threshold_cells=200.0,
        )
        assert streams[60:75, 40].any(), "the valley axis carries no channel"
        assert not streams[40, 5], "a ridge pixel was called a channel"

    def test_a_higher_threshold_gives_a_sparser_network(self) -> None:
        jj, ii = np.meshgrid(np.arange(80), np.arange(80))
        elevation = 0.02 * (40 - ii) * 60.0 + 0.08 * np.abs((jj - 40) * 60.0)
        window = RasterWindow(elevation, *BOX)
        land = np.ones(elevation.shape, dtype=bool)
        dense = H.stream_mask(window, land=land, drainage_threshold_cells=50.0)
        sparse = H.stream_mask(window, land=land, drainage_threshold_cells=800.0)
        assert dense.sum() > sparse.sum()


@pytest.mark.unit
class TestCellHydrography:
    def test_every_class_fraction_is_a_share_of_the_cell(self) -> None:
        window, _ = _domain()
        nlcd = np.full(window.shape, 41, dtype=np.int16)
        nlcd[:, 330:] = H.NLCD_OPEN_WATER
        nlcd[50:250, 50:250] = H.NLCD_OPEN_WATER
        nlcd[260:290, 300:330] = 90       # woody wetland
        frame = H.cell_hydrography(window, resolution=8, nlcd_classes=nlcd)
        assert not frame.empty
        for column in (
            "tidal_coast_fraction", "inland_lake_coast_fraction",
            "stream_fraction", "wetland_fraction", "open_water_fraction",
        ):
            assert frame[column].between(0.0, 1.0).all(), column

    def test_the_single_label_is_a_summary_of_the_fractions(self) -> None:
        """It exists for a legend that needs one label, and the docstring says
        to use the fractions for anything quantitative."""
        window, _ = _domain()
        nlcd = np.full(window.shape, 41, dtype=np.int16)
        nlcd[:, 330:] = H.NLCD_OPEN_WATER
        frame = H.cell_hydrography(window, resolution=8, nlcd_classes=nlcd)
        assert set(frame["hydrography_class"]) <= {
            "tidal_coast", "great_lake_coast", "inland_lake_coast",
            "stream", "wetland", "upland",
        }
        tidal = frame[frame["hydrography_class"] == "tidal_coast"]
        if not tidal.empty:
            assert (tidal["tidal_coast_fraction"] > 0).all()

    def test_a_mismatched_land_cover_raster_is_rejected(self) -> None:
        window, _ = _domain()
        with pytest.raises(ValueError, match="does not match"):
            H.cell_hydrography(
                window, resolution=8,
                nlcd_classes=np.zeros((10, 10), dtype=np.int16),
            )

    def test_missing_land_cover_warns_about_the_invisible_lakes(self, caplog) -> None:
        window, _ = _domain()
        with caplog.at_level("WARNING"):
            H.cell_hydrography(window, resolution=8)
        assert any("inland lakes" in r.message for r in caplog.records)

    def test_an_out_of_range_resolution_is_rejected(self) -> None:
        window, _ = _domain()
        with pytest.raises(ValueError, match="resolution"):
            H.cell_hydrography(window, resolution=99)
