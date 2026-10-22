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

    def test_it_does_not_touch_z0(self, centroids) -> None:
        """z0 needs land cover, which this module does not read.

        Leaving it swept is the honest outcome; quietly deriving it from
        DEM ``roughness_m`` would conflate surface relief in metres with
        aerodynamic roughness length, which are different physics that
        happen to share a word.
        """
        support = _support([38.0, 40.1, 41.5], [-122.7, -105.4, -71.3])
        out = FT.overlay(support, centroids)
        pd.testing.assert_series_equal(out["z0_m"], support["z0_m"])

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
