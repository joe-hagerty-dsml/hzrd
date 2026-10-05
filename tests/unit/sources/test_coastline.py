"""Tests for the measured coastline-distance reader.

The dangerous failure here is not a crash, it is a plausible number. Sea-salt
aerosol comes from the ocean, and the Great Lakes are fresh water: if the
coastline layer ever starts carrying lake shorelines, every cell in the upper
Midwest silently acquires a marine chloride source and the deposition field
still looks like a deposition field. So :func:`assert_ocean_only` is tested in
both directions - it must pass on an ocean-only layer and it must raise on a
layer containing a lake shoreline.

The guard's first implementation asked whether the centre of each Lake was
"far enough" from the nearest coast, and that design is wrong on the real
data: mid-Lake-Michigan genuinely is ~947 km from the Chesapeake, so any
threshold permissive enough to accept a true ocean distance also accepts a
lake shoreline directly beneath the probe. The containment test below replaced
it, and the distance-threshold version is pinned as a thing NOT to go back to.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from shapely import STRtree
from shapely.geometry import LineString

from hazard_platform.sources import coastline


def _coastline_from_lonlat(points: list[tuple[float, float]]) -> coastline.Coastline:
    """A Coastline built from one lon/lat polyline, projected like the real one."""
    lons = np.array([p[0] for p in points], dtype=np.float64)
    lats = np.array([p[1] for p in points], dtype=np.float64)
    xs, ys = coastline._to_work_crs(lats, lons)
    line = LineString(list(zip(xs, ys, strict=True)))
    return coastline.Coastline(geometries=[line], tree=STRtree([line]))


@pytest.mark.unit
class TestOceanOnlyGuard:
    def test_an_ocean_only_layer_passes(self) -> None:
        # A segment off the New England coast, nowhere near a Lake.
        ocean = _coastline_from_lonlat([(-71.4, 41.3), (-70.0, 41.6)])
        coastline.assert_ocean_only(ocean)

    def test_a_lake_michigan_shoreline_is_refused(self) -> None:
        # A segment straight through the Lake Michigan probe box.
        lake = _coastline_from_lonlat([(-87.6, 42.5), (-86.5, 43.5)])
        with pytest.raises(RuntimeError, match="Lake Michigan"):
            coastline.assert_ocean_only(lake)

    def test_a_lake_erie_shoreline_is_refused(self) -> None:
        lake = _coastline_from_lonlat([(-82.0, 41.5), (-81.0, 42.0)])
        with pytest.raises(RuntimeError, match="Lake Erie"):
            coastline.assert_ocean_only(lake)

    def test_the_guard_does_not_rely_on_a_distance_threshold(self) -> None:
        """A true ocean distance can exceed 900 km, so distance cannot decide.

        This is the regression: mid-Lake-Michigan is ~947 km from the nearest
        real ocean coast. A guard that refused anything under 1000 km would
        reject the genuine, correct, ocean-only layer.
        """
        far_ocean = _coastline_from_lonlat([(-76.0, 37.0), (-75.0, 38.0)])
        lat = np.array([43.0])
        lon = np.array([-87.0])
        km = float(far_ocean.distance_km(lat, lon)[0])
        assert km > 900.0, km
        # ... and the containment guard still passes on it.
        coastline.assert_ocean_only(far_ocean)


@pytest.mark.unit
class TestDistance:
    def test_distance_is_to_the_nearest_segment_not_the_nearest_vertex(self) -> None:
        """A cell beside a long straight coast must not be sent to an endpoint.

        Vertex distance overestimates badly here: the midpoint of a 2-degree
        coastal segment is far from either end but close to the line.
        """
        line = _coastline_from_lonlat([(-72.0, 41.0), (-70.0, 41.0)])
        # Directly inland of the segment's midpoint, ~0.1 deg north.
        km = float(line.distance_km(np.array([41.1]), np.array([-71.0]))[0])
        assert km < 20.0, f"segment distance should be ~11 km, got {km}"

    def test_distance_grows_monotonically_inland(self) -> None:
        line = _coastline_from_lonlat([(-72.0, 41.0), (-70.0, 41.0)])
        lats = np.array([41.1, 41.5, 42.0, 43.0])
        km = line.distance_km(lats, np.full(lats.shape, -71.0))
        assert np.all(np.diff(km) > 0), km

    def test_distance_is_zero_on_the_coast_itself(self) -> None:
        line = _coastline_from_lonlat([(-72.0, 41.0), (-70.0, 41.0)])
        km = float(line.distance_km(np.array([41.0]), np.array([-71.0]))[0])
        assert km < 1.0, km


@pytest.mark.unit
class TestBearing:
    def test_bearing_points_toward_the_coast(self) -> None:
        """A cell north of an east-west coast must report roughly south."""
        line = _coastline_from_lonlat([(-72.0, 41.0), (-70.0, 41.0)])
        bearing = float(line.bearing_deg(np.array([41.5]), np.array([-71.0]))[0])
        assert 135.0 < bearing < 225.0, bearing

    def test_bearing_is_in_compass_range(self) -> None:
        line = _coastline_from_lonlat([(-72.0, 41.0), (-70.0, 41.0)])
        lats = np.array([41.2, 41.5, 42.0])
        bearing = line.bearing_deg(lats, np.array([-71.5, -71.0, -70.5]))
        assert np.all((bearing >= 0.0) & (bearing < 360.0)), bearing


@pytest.mark.unit
class TestRealLayer:
    """The real Natural Earth layer, when it has been cached."""

    CACHE = Path("examples/demo_outputs/cache/sources")

    def _load(self) -> coastline.Coastline:
        if not (self.CACHE / "ne_10m_coastline.zip").exists():
            pytest.skip("Natural Earth coastline not cached")
        return coastline.fetch_coastline(cache_dir=self.CACHE)

    def test_the_real_layer_is_ocean_only(self) -> None:
        coastline.assert_ocean_only(self._load())

    def test_known_coastal_and_interior_distances(self) -> None:
        """Geography that cannot be coincidence.

        Newport sits on the water; Denver is over a thousand kilometres from
        any ocean. A wrong CRS or a dropped projection step would not preserve
        that ordering.
        """
        coast = self._load()
        lats = np.array([41.490, 42.360, 39.740, 41.257])
        lons = np.array([-71.313, -71.058, -104.990, -95.996])
        km = coast.distance_km(lats, lons)
        newport, boston, denver, omaha = km
        assert newport < 5.0, newport
        assert boston < 5.0, boston
        assert denver > 1000.0, denver
        assert omaha > 1000.0, omaha
