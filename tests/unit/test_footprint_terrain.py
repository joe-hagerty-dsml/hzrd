"""Tests for the measured-terrain overlay on a validation footprint.

The swept terrain these replace was not a neutral placeholder. Measured
against the 95-county validation footprint the swept ``slope_deg`` had a
Spearman of -0.296 against the real thing - it ranked counties backwards -
and the ``distance_to_coast_km`` formula put a California county 7.3 km
from the Pacific at 2,080 km inland. So the properties worth pinning here
are about not silently inventing geography, rather than about precision.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples"))

import footprint_terrain as FT


@pytest.fixture
def centroids() -> pd.DataFrame:
    """Three counties with deliberately different geography."""
    return pd.DataFrame({
        "fips": ["06041", "08013", "44005"],
        "lat": [38.0, 40.1, 41.5],
        "lon": [-122.7, -105.4, -71.3],
    })


def _support(lat: list[float], lon: list[float]) -> pd.DataFrame:
    return pd.DataFrame({
        "h3_index_res9": [f"cell_{i}" for i in range(len(lat))],
        "centroid_lat": lat,
        "centroid_lon": lon,
        "slope_deg": np.linspace(0.5, 4.5, len(lat)),
        "z0_m": 0.5,
        "distance_to_coast_km": 50.0,
        "marine_exposure": 0.6,
    })


@pytest.mark.unit
class TestTheOverlayContract:
    """What it must and must not do to a support frame."""

    def test_it_needs_the_centroid_columns(self) -> None:
        """Rather than silently returning the frame unmeasured."""
        with pytest.raises(ValueError, match="needs"):
            FT.overlay(pd.DataFrame({"h3_index_res9": ["a"]}))

    def test_it_adds_columns_rather_than_only_replacing_them(
        self, centroids,
    ) -> None:
        """The failure mode that kept both new gates inert.

        ``real_support.overlay`` touches a column only if the frame
        already defines it, which is right for a dashboard. But
        ``_wind_support`` never declared ``tpi_500m`` or a coast bearing,
        so no overlay could ever have populated them - the wind hazard's
        position and direction gates had no way to receive an input.
        """
        support = _support([38.0, 40.1, 41.5], [-122.7, -105.4, -71.3])
        assert "nearest_coast_bearing_deg" not in support.columns
        out = FT.overlay(support, centroids)
        if FT._coastline() is not None:
            assert "nearest_coast_bearing_deg" in out.columns

    def test_z0_is_measured_not_derived_from_dem_roughness(
        self, monkeypatch, centroids,
    ) -> None:
        """This test used to assert z0 was left ALONE, and that was the gap.

        While z0 was uniform the roughness correction was a global
        rescale, which no rank-based metric can see - so the fix it
        received was unmeasurable. It now comes from NLCD land cover.

        What it must still NOT come from is the DEM's ``roughness_m``,
        which is surface relief in metres; aerodynamic roughness length is
        different physics that happens to share a word, and the two differ
        by orders of magnitude.
        """
        support = _support([38.0, 40.1, 41.5], [-122.7, -105.4, -71.3])
        monkeypatch.setattr(
            FT, "landcover_z0",
            lambda lat, lon, **kw: np.array([0.1, 1.1, 0.8]),
        )
        monkeypatch.setattr(
            FT, "_county_terrain",
            lambda: pd.DataFrame({
                "fips": ["06041", "08013", "44005"],
                "slope_deg": [16.6, 5.8, 2.2],
                "roughness_m": [40.0, 55.0, 3.0],
            }),
        )
        out = FT.overlay(support, centroids)
        np.testing.assert_allclose(
            out["z0_m"].to_numpy(), [0.1, 1.1, 0.8],
        )
        assert not np.allclose(
            out["z0_m"].to_numpy(), out["roughness_m"].to_numpy(),
        ), "z0 must not be the DEM relief"

    def test_z0_varying_is_the_point(self, monkeypatch, centroids) -> None:
        """A uniform z0 makes the roughness factor a global rescale.

        The measured span across the footprint is 0.001 m (open water) to
        1.1 m (evergreen forest), which carries the roughness correction
        from about 1.13 down to 0.70 - a real reordering rather than a
        constant multiplier.
        """
        from hazard_platform.hazards.wind import kernels as K

        f_r = K.roughness_factor(np.array([0.001, 1.1]))
        assert f_r[0] > 1.0 > f_r[1]
        assert f_r[0] / f_r[1] > 1.5

    def test_it_preserves_row_count_and_order(self, centroids) -> None:
        support = _support([38.0, 40.1, 41.5], [-122.7, -105.4, -71.3])
        out = FT.overlay(support, centroids)
        assert len(out) == len(support)
        assert list(out["h3_index_res9"]) == list(support["h3_index_res9"])


@pytest.mark.unit
class TestTheCoastGeometry:
    """Per-cell, ocean-only, and NaN when unavailable rather than 0."""

    def test_unavailable_coastline_yields_NaN_not_zero(
        self, monkeypatch,
    ) -> None:
        """A zero distance would put every cell on the shoreline.

        NaN lets the caller distinguish "far from the sea" from "not
        measured", which is the distinction the wind hazard's warning
        depends on.
        """
        monkeypatch.setattr(FT, "_coastline", lambda: None)
        frame = FT.coast_geometry(np.array([41.5]), np.array([-71.3]))
        assert frame["distance_to_coast_km"].isna().all()
        assert frame["nearest_coast_bearing_deg"].isna().all()

    def test_an_unavailable_coastline_leaves_the_frame_swept(
        self, monkeypatch, centroids,
    ) -> None:
        """Offline is a normal state, not an error."""
        monkeypatch.setattr(FT, "_coastline", lambda: None)
        support = _support([41.5], [-71.3])
        out = FT.overlay(support, centroids)
        assert out["distance_to_coast_km"].iloc[0] == pytest.approx(50.0)
        assert out["marine_exposure"].iloc[0] == pytest.approx(0.6)

    @pytest.mark.skipif(
        FT._coastline() is None, reason="coastline archive not cached",
    )
    def test_an_inland_cell_gets_no_marine_exposure(self) -> None:
        """The defect this replaces gave Colorado a coastal wind bonus.

        The swept formula is fitted to Rhode Island's longitude, so it
        reported a small distance everywhere and handed ALL 95 footprint
        counties a marine exposure above 0.01 where only 16 have any.
        """
        support = _support([40.1], [-105.4])     # Boulder County, Colorado
        out = FT.overlay(support, None)
        assert out["distance_to_coast_km"].iloc[0] > 800.0
        assert out["marine_exposure"].iloc[0] == pytest.approx(0.0, abs=1e-9)

    @pytest.mark.skipif(
        FT._coastline() is None, reason="coastline archive not cached",
    )
    def test_the_bearing_points_at_the_right_ocean(self) -> None:
        """A constant bearing would gate every cell against one direction.

        Marin County sits east of the Pacific, so the coast is to its
        WEST; a Georgia coastal county's ocean is to the south-east. If
        these came out equal the geometry would be fabricated.
        """
        out = FT.overlay(_support([38.0, 31.9], [-122.7, -81.4]), None)
        marin, georgia = out["nearest_coast_bearing_deg"]
        assert 225.0 < marin < 345.0, "the Pacific is west of Marin"
        assert 45.0 < georgia < 180.0, "the Atlantic is east of Georgia"

    @pytest.mark.skipif(
        FT._coastline() is None, reason="coastline archive not cached",
    )
    def test_marine_exposure_stays_consistent_with_the_distance(self) -> None:
        """An internally contradictory frame is worse than a swept one.

        The wind pipeline PREFERS a ``coastal_exposure``/``marine_exposure``
        column over deriving one from the distance, so a measured distance
        sitting beside a swept exposure would be silently ignored.
        """
        out = FT.overlay(_support([41.5, 40.1], [-71.3, -105.4]), None)
        expected = np.exp(-0.1 * out["distance_to_coast_km"].to_numpy())
        np.testing.assert_allclose(
            out["marine_exposure"].to_numpy(), expected, rtol=1e-12,
        )


@pytest.mark.unit
class TestTheCountyJoin:
    """Nearest-centroid, because the grid is cells not counties."""

    def test_it_picks_the_nearest_centroid(self, centroids) -> None:
        got = FT.nearest_county(
            np.array([38.05, 40.2, 41.45]),
            np.array([-122.6, -105.3, -71.35]),
            centroids,
        )
        assert list(got) == ["06041", "08013", "44005"]

    def test_longitude_is_scaled_by_latitude(self, centroids) -> None:
        """A degree of longitude is not a degree of distance.

        Without the cosine term a high-latitude cell would be matched to a
        county that is further away in kilometres but closer in degrees.
        """
        tight = pd.DataFrame({
            "fips": ["near", "far"],
            "lat": [60.0, 60.5],
            "lon": [-100.0, -100.0],
        })
        # 0.4 deg north vs 1.0 deg east: at 60 N the eastward offset is
        # about 0.5 deg of true distance, so "far" (0.1 deg north) wins.
        got = FT.nearest_county(
            np.array([60.4]), np.array([-99.0]), tight,
        )
        assert got[0] == "far"

    def test_a_county_outside_the_artefact_keeps_its_swept_slope(
        self, monkeypatch, centroids,
    ) -> None:
        """A partial artefact must degrade, not punch holes.

        ``slope_deg`` is already declared by the caller, so an unmeasured
        county keeps the sweep. ``tpi_500m`` is not declared, so it
        arrives as NaN - which sends the wind hazard down its
        warn-and-assume-a-crest path rather than asserting a flat ridge.
        """
        monkeypatch.setattr(
            FT, "_county_terrain",
            lambda: pd.DataFrame({
                "fips": ["06041"], "slope_deg": [16.6], "tpi_500m": [0.14],
            }),
        )
        support = _support([38.0, 40.1], [-122.7, -105.4])
        out = FT.overlay(support, centroids)
        assert out["slope_deg"].iloc[0] == pytest.approx(16.6)
        assert out["slope_deg"].iloc[1] == pytest.approx(
            support["slope_deg"].iloc[1],
        ), "the unmeasured county keeps its swept slope"
        assert np.isnan(out["tpi_500m"].iloc[1])

    def test_no_centroids_means_coast_only(self, monkeypatch) -> None:
        """So a dashboard with no county table still gets real geometry."""
        monkeypatch.setattr(FT, "county_centroids", lambda: None)
        support = _support([41.5], [-71.3])
        out = FT.overlay(support, None)
        assert out["slope_deg"].iloc[0] == pytest.approx(
            support["slope_deg"].iloc[0],
        )


@pytest.mark.unit
class TestTheLandCoverRoughness:
    """z0 is the input that makes the roughness correction visible.

    While it was uniform across the footprint, correcting that factor was
    a global rescale, and no rank-based metric can see a monotone rescale.
    """

    def test_a_failed_fetch_leaves_z0_swept_and_says_so(
        self, monkeypatch, caplog,
    ) -> None:
        """NaN, not a guess. A cold cache with no network is normal."""
        monkeypatch.setattr(FT, "_z0_cache", lambda: {})
        monkeypatch.setattr(
            FT, "landcover_z0",
            lambda lat, lon, **kw: np.full(len(np.asarray(lat)), np.nan),
        )
        support = _support([41.5], [-71.3])
        out = FT.overlay(support, None)
        assert out["z0_m"].iloc[0] == pytest.approx(0.5)

    def test_it_maps_through_the_platform_table(self, monkeypatch) -> None:
        """One definition of z0, not two that can drift.

        ``state_runner.NLCD_Z0_M`` is the platform's table and
        ``real_support`` already uses it; a local copy here would be a
        second definition, which both that module and
        ``sources.landcover`` warn about in their own comments.
        """
        from hazard_platform.orchestration import state_runner as sr

        captured: dict[str, object] = {}

        def fake_fetch(*args, **kwargs):
            captured["called"] = True
            return object(), None

        monkeypatch.setattr(FT, "_z0_cache", lambda: {})
        monkeypatch.setattr(FT, "_z0_cache_write", lambda cache: None)
        from hazard_platform.sources import landcover as LC

        monkeypatch.setattr(LC, "fetch_nlcd_raster", fake_fetch)
        monkeypatch.setattr(
            LC, "decode_landcover", lambda w, p: np.full((8, 8), 42),
        )
        got = FT.landcover_z0(np.array([38.0]), np.array([-122.7]))
        assert captured.get("called") is True
        assert got[0] == pytest.approx(sr.NLCD_Z0_M[42])

    def test_a_modal_tie_breaks_toward_the_lower_class(
        self, monkeypatch,
    ) -> None:
        """So the answer does not depend on array order.

        Matches ``landcover.cell_landcover``, which documents the same
        rule; disagreeing would give two different modal classes for the
        same pixels depending on which function asked.
        """
        from hazard_platform.orchestration import state_runner as sr
        from hazard_platform.sources import landcover as LC

        monkeypatch.setattr(FT, "_z0_cache", lambda: {})
        monkeypatch.setattr(FT, "_z0_cache_write", lambda cache: None)
        monkeypatch.setattr(
            LC, "fetch_nlcd_raster", lambda *a, **k: (object(), None),
        )
        tied = np.array([[41, 41, 82, 82]])
        monkeypatch.setattr(LC, "decode_landcover", lambda w, p: tied)
        got = FT.landcover_z0(np.array([38.0]), np.array([-122.7]))
        assert got[0] == pytest.approx(sr.NLCD_Z0_M[41])

    def test_an_unknown_class_does_not_invent_a_roughness(
        self, monkeypatch,
    ) -> None:
        """A class absent from the table means unmeasured, not 0.3.

        ``state_runner`` fills a missing class with 0.3 for its own run;
        doing that here would hide a palette change behind a plausible
        suburban roughness.
        """
        from hazard_platform.sources import landcover as LC

        monkeypatch.setattr(FT, "_z0_cache", lambda: {})
        monkeypatch.setattr(FT, "_z0_cache_write", lambda cache: None)
        monkeypatch.setattr(
            LC, "fetch_nlcd_raster", lambda *a, **k: (object(), None),
        )
        monkeypatch.setattr(
            LC, "decode_landcover", lambda w, p: np.full((4, 4), 999),
        )
        got = FT.landcover_z0(np.array([38.0]), np.array([-122.7]))
        assert np.isnan(got[0])

    def test_the_cache_is_used_before_the_network(self, monkeypatch) -> None:
        """95 small WMS requests cold, none warm."""
        from hazard_platform.sources import landcover as LC

        def explode(*args, **kwargs):
            raise AssertionError("fetched despite a warm cache")

        monkeypatch.setattr(LC, "fetch_nlcd_raster", explode)
        key = f"{38.0000:.4f},{-122.7000:.4f},{FT.Z0_BOX_DEG:g}"
        monkeypatch.setattr(FT, "_z0_cache", lambda: {key: 0.77})
        got = FT.landcover_z0(np.array([38.0]), np.array([-122.7]))
        assert got[0] == pytest.approx(0.77)

    def test_points_are_bucketed_so_pixels_stay_fine(
        self, monkeypatch,
    ) -> None:
        """One raster for a continent-wide footprint is too coarse.

        The WMS image cap means a single raster over California to
        Massachusetts comes back at roughly 80 km pixels, at which point a
        sampling window is ONE pixel and the modal class is whatever that
        pixel happens to be. Measured, six such points returned the right
        z0 anyway - which was luck, not correctness. Bucketing keeps the
        pixel size pinned however far apart the cells are.
        """
        from hazard_platform.sources import landcover as LC

        boxes: list[tuple[float, float, float, float]] = []

        def record(west, south, east, north, **kwargs):
            boxes.append((west, south, east, north))
            return object(), None

        monkeypatch.setattr(FT, "_z0_cache", lambda: {})
        monkeypatch.setattr(FT, "_z0_cache_write", lambda cache: None)
        monkeypatch.setattr(LC, "fetch_nlcd_raster", record)
        monkeypatch.setattr(
            LC, "decode_landcover", lambda w, p: np.full((64, 64), 42),
        )
        # California and Massachusetts: must not share one raster.
        FT.landcover_z0(np.array([38.0, 42.3]), np.array([-122.7, -71.1]))
        assert len(boxes) == 2, f"expected one fetch per bucket, got {boxes}"
        for west, south, east, north in boxes:
            assert east - west < FT.Z0_BUCKET_DEG + FT.Z0_BOX_DEG + 1e-9
            assert north - south < FT.Z0_BUCKET_DEG + FT.Z0_BOX_DEG + 1e-9

    def test_cells_in_one_county_share_a_single_fetch(
        self, monkeypatch,
    ) -> None:
        """The harness pattern: ~12 gridMET cells inside a 0.1 degree box.

        Per-point fetching meant roughly 1,140 WMS requests for a
        95-county footprint over boxes that overlap almost completely.
        """
        from hazard_platform.sources import landcover as LC

        calls = {"n": 0}

        def count(*args, **kwargs):
            calls["n"] += 1
            return object(), None

        monkeypatch.setattr(FT, "_z0_cache", lambda: {})
        monkeypatch.setattr(FT, "_z0_cache_write", lambda cache: None)
        monkeypatch.setattr(LC, "fetch_nlcd_raster", count)
        monkeypatch.setattr(
            LC, "decode_landcover", lambda w, p: np.full((256, 256), 42),
        )
        lat = 38.00 + np.arange(4) * 0.04
        lon = -122.70 + np.arange(3) * 0.04
        grid_lat, grid_lon = np.meshgrid(lat, lon)
        FT.landcover_z0(grid_lat.ravel(), grid_lon.ravel())
        assert calls["n"] == 1, f"{calls['n']} fetches for one county"

    def test_too_coarse_a_raster_refuses_rather_than_guessing(
        self, monkeypatch, caplog,
    ) -> None:
        """A single-pixel mode is not a mode.

        If the image cap still bites after bucketing, the honest answer is
        to leave z0 swept and say why, not to return the one pixel that
        happened to land there.
        """
        from hazard_platform.sources import landcover as LC

        monkeypatch.setattr(FT, "_z0_cache", lambda: {})
        monkeypatch.setattr(FT, "_z0_cache_write", lambda cache: None)
        monkeypatch.setattr(LC, "MAX_IMAGE_PX", 16)
        monkeypatch.setattr(
            LC, "fetch_nlcd_raster",
            lambda *a, **k: pytest.fail("fetched despite a coarse raster"),
        )
        with caplog.at_level("WARNING"):
            got = FT.landcover_z0(
                np.array([38.0, 38.9]), np.array([-122.7, -122.1]),
            )
        assert np.isnan(got).all()
        assert any("too few pixels" in r.getMessage() for r in caplog.records)
