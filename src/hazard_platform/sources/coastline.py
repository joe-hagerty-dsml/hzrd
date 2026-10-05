"""Measured distance to the ocean coastline, from Natural Earth.

``distance_to_coast_km`` and ``coast_bearing_deg`` are the primary spatial
drivers of the salt-spray model and of corrosion's marine term, and until this
reader existed both were swept synthetically - which made salt spray
impossible to validate against an observed deposition field at all.

Two decisions in here are load-bearing:

**The layer is ocean-only.** Natural Earth's ``coastline`` layer excludes the
Great Lakes, which live in a separate ``lakes`` layer. That matters because
the Lakes are fresh water and generate no sea-salt aerosol: were their
shorelines included, every cell in Michigan, Wisconsin and Ohio would report
a small distance-to-coast and the model would invent a marine chloride source
a thousand kilometres inland. :func:`assert_ocean_only` pins the property
rather than trusting it, since a future Natural Earth release could change
the layer's contents without changing its name.

**Distances are computed in EPSG:5070.** CONUS Albers is equal-area rather
than conformal, so it is not the textbook choice for distance. It is used
anyway because NADP publishes its deposition grids in exactly this CRS, so
model and observation are sampled in one projection with no reprojection
between them; over CONUS the scale error is a fraction of a percent, far
below the uncertainty in the deposition field itself. Distance is measured to
the nearest *segment* of the coastline rather than the nearest *vertex*:
vertex distance overestimates, badly, for a cell sitting beside a long
straight stretch of coast.
"""

from __future__ import annotations

import logging
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

logger = logging.getLogger(__name__)

#: Natural Earth 10m physical coastline, public domain.
COASTLINE_URL = "https://naciscdn.org/naturalearth/10m/physical/ne_10m_coastline.zip"

#: CONUS Albers equal-area - the CRS NADP publishes deposition grids in.
WORK_CRS = "EPSG:5070"

#: Boxes that are deep inside a Great Lake and far from any ocean. If the
#: coastline layer ever starts carrying lake shorelines, a vertex lands here.
GREAT_LAKE_PROBES: tuple[tuple[str, float, float, float, float], ...] = (
    ("Lake Michigan", 42.0, 44.0, -88.0, -86.0),
    ("Lake Superior", 46.5, 47.5, -89.0, -87.0),
    ("Lake Erie", 41.3, 42.3, -82.5, -80.5),
)




@dataclass
class Coastline:
    """Ocean coastline geometry, projected and indexed for nearest queries."""

    #: Projected coastline parts, in :data:`WORK_CRS`.
    geometries: list
    #: Spatial index over :attr:`geometries`.
    tree: object

    def distance_km(
        self, latitudes: NDArray[np.float64], longitudes: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Great-circle-equivalent distance to the nearest ocean coast, in km.

        Measured to the nearest coastline *segment*, not vertex.
        """
        from shapely.geometry import Point

        xs, ys = _to_work_crs(latitudes, longitudes)
        out = np.empty(len(xs), dtype=np.float64)
        for i, (x, y) in enumerate(zip(xs, ys, strict=True)):
            point = Point(float(x), float(y))
            nearest = self.tree.nearest(point)
            out[i] = self.geometries[int(nearest)].distance(point) / 1000.0
        return out

    def bearing_deg(
        self, latitudes: NDArray[np.float64], longitudes: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Compass bearing from each point toward the nearest coast, degrees."""
        from shapely.geometry import Point
        from shapely.ops import nearest_points

        xs, ys = _to_work_crs(latitudes, longitudes)
        out = np.empty(len(xs), dtype=np.float64)
        for i, (x, y) in enumerate(zip(xs, ys, strict=True)):
            point = Point(float(x), float(y))
            geom = self.geometries[int(self.tree.nearest(point))]
            on_coast = nearest_points(point, geom)[1]
            # Bearing in the projected plane: north is +y, east is +x.
            angle = np.degrees(
                np.arctan2(on_coast.x - point.x, on_coast.y - point.y),
            )
            out[i] = float(angle % 360.0)
        return out


def _to_work_crs(
    latitudes: NDArray[np.float64], longitudes: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Latitude/longitude to :data:`WORK_CRS` metres."""
    from pyproj import Transformer

    transformer = Transformer.from_crs("EPSG:4326", WORK_CRS, always_xy=True)
    xs, ys = transformer.transform(
        np.asarray(longitudes, dtype=np.float64),
        np.asarray(latitudes, dtype=np.float64),
    )
    return np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64)


def assert_ocean_only(coastline: Coastline) -> None:
    """Raise if the coastline layer carries Great Lakes shorelines.

    Checked rather than assumed: the Lakes are fresh water, so including them
    would manufacture a sea-salt source deep inland.

    The test is containment, not distance. Asking instead whether the centre
    of a Lake is "far enough" from the coast does not work, and the first
    version of this guard failed on exactly that: mid-Lake-Michigan really is
    ~947 km from the nearest ocean (the Chesapeake), so any threshold loose
    enough to admit a genuine ocean distance is also loose enough to admit a
    lake shoreline sitting right under the probe. Whether a coastline segment
    lies *inside* the Lake is unambiguous.
    """
    from shapely.geometry import box

    for name, lat0, lat1, lon0, lon1 in GREAT_LAKE_PROBES:
        xs, ys = _to_work_crs(
            np.array([lat0, lat1, lat0, lat1]),
            np.array([lon0, lon0, lon1, lon1]),
        )
        probe = box(float(xs.min()), float(ys.min()),
                    float(xs.max()), float(ys.max()))
        hits = [i for i in coastline.tree.query(probe)
                if coastline.geometries[int(i)].intersects(probe)]
        if hits:
            raise RuntimeError(
                f"the Natural Earth coastline layer includes {name}: "
                f"{len(hits)} coastline part(s) fall inside the lake itself. "
                f"Lake shorelines are fresh water and would invent a marine "
                f"chloride source far inland.",
            )


def fetch_coastline(
    *,
    cache_dir: Path | None = None,
    url: str = COASTLINE_URL,
    timeout_s: float = 300.0,
    bbox: tuple[float, float, float, float] | None = None,
) -> Coastline:
    """The ocean coastline, projected to :data:`WORK_CRS` and indexed.

    Args:
        cache_dir: Where to keep the downloaded archive.
        url: Natural Earth coastline archive.
        timeout_s: Download timeout.
        bbox: Optional ``(min_lat, max_lat, min_lon, max_lon)`` clip, applied
            with a generous pad so a nearby coast outside the box still wins.
    """
    import geopandas as gpd
    from shapely import STRtree

    cache = None if cache_dir is None else cache_dir / "ne_10m_coastline.zip"
    if cache is not None and cache.exists():
        payload = cache.read_bytes()
    else:
        with urllib.request.urlopen(url, timeout=timeout_s) as response:
            payload = response.read()
        if payload[:2] != b"PK":
            raise RuntimeError(
                f"Natural Earth did not return a zip: {payload[:200]!r}",
            )
        if cache is not None:
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_bytes(payload)

    if cache is not None:
        frame = gpd.read_file(cache)
    else:
        import io
        frame = gpd.read_file(io.BytesIO(payload))

    if bbox is not None:
        lat0, lat1, lon0, lon1 = bbox
        # A 5-degree pad: the nearest coast to a cell near the edge of the box
        # can easily lie outside it, and clipping it away would report the
        # cell as far more inland than it is.
        frame = frame.cx[lon0 - 5.0: lon1 + 5.0, lat0 - 5.0: lat1 + 5.0]

    projected = frame.to_crs(WORK_CRS)
    geometries = list(projected.geometry)
    if not geometries:
        raise RuntimeError("no coastline geometry survived the bbox clip")
    logger.info("coastline: %d parts", len(geometries))
    return Coastline(geometries=geometries, tree=STRtree(geometries))
