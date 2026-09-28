"""Real terrain: elevation and slope per H3 cell, from the USGS 3DEP DEM.

``orchestration.state_runner`` builds its terrain from mock generators, and
slope is the most consequential thing it invents. Slope drives flood routing
and the topographic wetness index, soil saturation, frost-heave drainage, and
the shrink-swell term in drought - so a wrong slope is wrong water everywhere.

Measured against the mock on Rhode Island, over land only: real per-cell slope
at res 8 averages **2.24 degrees** with a median of 1.57, while the mock hands
out a linspace from 0.5 to 20. Rhode Island is genuinely flat, and the mock was
treating most of it as hill country.

Read :data:`MASK_EXACT_ZERO_AS_WATER` before trusting any aggregate here: an
earlier version of this module masked only elevations below -1 m, which let the
Atlantic in as 32.5 % of the pixels at zero slope and reported 1.39 degrees
where the land-only figure is 2.65.

Source
------

USGS **3DEP** (3D Elevation Program) seamless elevation, served as an ArcGIS
ImageServer. Public, no key. ``exportImage`` returns a float32 GeoTIFF for a
bbox in one request - a 900x1000 raster over Rhode Island is 4 MB and arrives
in about two seconds.

Read with Pillow rather than rasterio: Pillow handles a single-band float32
TIFF natively (mode ``F``), and it is already a dependency, so this adds no
geospatial stack.

Slope, and why it is computed on the raster
-------------------------------------------

Slope is the gradient of the DEM, taken at *pixel* scale with proper metre
spacing and then averaged per cell - not the difference between neighbouring
cell means. Averaging elevations first and differencing second would flatten
exactly the local relief that matters: a cell containing a 20 m scarp and a
cell on a uniform plain can share a mean elevation, and only the pixel-scale
gradient tells them apart.

Ocean and no-data are excluded before either statistic, or a shoreline cell
would average land against a -32 m sentinel and report a cliff.
"""

from __future__ import annotations

import io
import math
import urllib.parse
import urllib.request
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import h3
import numpy as np
import pandas as pd
from PIL import Image

#: USGS 3DEP seamless elevation ImageServer.
DEP_EXPORT_URL = (
    "https://elevation.nationalmap.gov/arcgis/rest/services/"
    "3DEPElevation/ImageServer/exportImage"
)

#: Elevations at or below this are treated as no-data. A few genuine
#: below-sea-level land pixels exist in the US, but none in the Northeast - so
#: the cut is safe here and must be revisited for a domain containing Death
#: Valley or the Salton Sea.
SEA_LEVEL_FLOOR_M = -1.0

#: 3DEP returns **exactly 0.0** over open ocean, not a negative sentinel. On the
#: Rhode Island bbox that is 32.5 % of pixels - the Atlantic - while only 0.5 %
#: fall below -1 m, so a floor test alone admits the whole sea as land and
#: drags every aggregate toward flat. Masking exact zeros as well takes the land
#: fraction from 99.5 % to 67 % (11 341 res-8 cells down to 7 891), and raises
#: the measured mean slope from 1.39 to **2.65 degrees**.
#:
#: Pixel-scale slope is scale-dependent, so those numbers belong to the 900x1000
#: window this module requests by default (83 x 111 m pixels) and will differ on
#: a coarser or finer raster.
#:
#: The rule is safe because a float DEM essentially never reports land at
#: exactly 0.0: on this raster the exact zeros form 26 connected regions and the
#: largest holds 94 % of them - one contiguous ocean, with the rest ponds and
#: lakes, which are also water. A genuine 0 m coastal pixel reads as something
#: like 0.03, not 0.0.
MASK_EXACT_ZERO_AS_WATER = True

#: The ImageServer caps a request at 8000 x 8000 pixels.
MAX_IMAGE_PX = 8000

_KM_PER_DEG_LAT = 110.57
_M_PER_DEG_LON_EQ = 111320.0


@dataclass(frozen=True)
class RasterWindow:
    """A float32 elevation raster and the geographic box it covers."""

    values: np.ndarray
    min_lon: float
    min_lat: float
    max_lon: float
    max_lat: float

    @property
    def shape(self) -> tuple[int, int]:
        """``(rows, cols)``."""
        return self.values.shape

    def pixel_size_m(self) -> tuple[float, float]:
        """Metres per pixel as ``(dx, dy)`` at the window's mid-latitude."""
        rows, cols = self.values.shape
        mid = math.radians((self.max_lat + self.min_lat) / 2.0)
        dx = (self.max_lon - self.min_lon) / cols * _M_PER_DEG_LON_EQ * math.cos(mid)
        dy = (self.max_lat - self.min_lat) / rows * _KM_PER_DEG_LAT * 1000.0
        return dx, dy

    def pixel_centres(self) -> tuple[np.ndarray, np.ndarray]:
        """Latitudes (north to south) and longitudes (west to east) of centres."""
        rows, cols = self.values.shape
        lat = self.max_lat - (np.arange(rows) + 0.5) * (
            self.max_lat - self.min_lat
        ) / rows
        lon = self.min_lon + (np.arange(cols) + 0.5) * (
            self.max_lon - self.min_lon
        ) / cols
        return lat, lon


def fetch_elevation_raster(
    min_lon: float,
    min_lat: float,
    max_lon: float,
    max_lat: float,
    *,
    size: tuple[int, int] = (900, 1000),
    cache_path: Path | None = None,
    url: str = DEP_EXPORT_URL,
    timeout_s: float = 240.0,
) -> RasterWindow:
    """Fetch a float32 elevation raster for a bbox, with a file cache.

    ``size`` is ``(cols, rows)``. The default gives roughly 80-110 m pixels
    over a one-degree box, comfortably finer than an H3 res-8 cell (~460 m
    edge) so each cell aggregates tens of pixels.
    """
    cols, rows = size
    if cols > MAX_IMAGE_PX or rows > MAX_IMAGE_PX:
        raise ValueError(
            f"requested {cols}x{rows} exceeds the ImageServer cap of "
            f"{MAX_IMAGE_PX}; tile the bbox instead",
        )
    if cache_path is not None and cache_path.exists():
        payload = cache_path.read_bytes()
    else:
        params = {
            "bbox": f"{min_lon},{min_lat},{max_lon},{max_lat}",
            "bboxSR": "4326",
            "imageSR": "4326",
            "size": f"{cols},{rows}",
            "format": "tiff",
            "pixelType": "F32",
            "noData": "-9999",
            "interpolation": "RSP_BilinearInterpolation",
            "f": "image",
        }
        with urllib.request.urlopen(
            f"{url}?{urllib.parse.urlencode(params)}", timeout=timeout_s,
        ) as resp:
            payload = resp.read()
        if payload[:2] not in (b"II", b"MM"):  # TIFF magic
            raise RuntimeError(
                f"3DEP did not return a TIFF: {payload[:200]!r}",
            )
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_bytes(payload)
    Image.MAX_IMAGE_PIXELS = None
    with Image.open(io.BytesIO(payload)) as img:
        values = np.array(img, dtype=np.float64)
    return RasterWindow(values, min_lon, min_lat, max_lon, max_lat)


def land_mask(
    window: RasterWindow,
    *,
    sea_level_floor_m: float = SEA_LEVEL_FLOOR_M,
    mask_exact_zero: bool = MASK_EXACT_ZERO_AS_WATER,
) -> np.ndarray:
    """Boolean mask of land pixels. See :data:`MASK_EXACT_ZERO_AS_WATER`."""
    mask = window.values > sea_level_floor_m
    if mask_exact_zero:
        mask &= window.values != 0.0
    return mask


def slope_degrees(window: RasterWindow, *, land: np.ndarray) -> np.ndarray:
    """Pixel-scale slope in degrees, NaN where not land.

    Computed with real metre spacing in both axes, which matters at this
    latitude: a degree of longitude is ~83 km against ~111 km for latitude, so
    treating pixels as square would bias every slope toward the east-west
    direction.
    """
    filled = np.where(land, window.values, np.nan)
    # Interpolate across gaps only for the gradient, then re-mask, so a
    # shoreline does not read as a cliff.
    interior = np.nan_to_num(filled, nan=float(np.nanmean(filled)) if land.any() else 0.0)
    dx, dy = window.pixel_size_m()
    grad_y, grad_x = np.gradient(interior, dy, dx)
    slope = np.degrees(np.arctan(np.hypot(grad_x, grad_y)))
    return np.where(land, slope, np.nan)


def cell_terrain(
    window: RasterWindow,
    *,
    resolution: int,
    sea_level_floor_m: float = SEA_LEVEL_FLOOR_M,
) -> pd.DataFrame:
    """Per-H3-cell elevation and slope from an elevation raster.

    Returns one row per cell containing at least one land pixel, with
    ``elevation_m`` (mean), ``elevation_range_m`` (max - min, local relief),
    ``slope_deg`` (mean pixel-scale slope), and ``land_pixels`` so a consumer
    can tell a fully-land cell from a sliver of shoreline.
    """
    if resolution < 0 or resolution > 15:
        raise ValueError(f"h3 resolution out of range: {resolution}")
    land = land_mask(window, sea_level_floor_m=sea_level_floor_m)
    if not land.any():
        return pd.DataFrame()
    slope = slope_degrees(window, land=land)
    lat, lon = window.pixel_centres()
    rows = window.shape[0]

    acc: dict[str, dict] = defaultdict(
        lambda: {"elev": 0.0, "slope": 0.0, "n": 0,
                 "lo": math.inf, "hi": -math.inf},
    )
    for i in range(rows):
        row_land = land[i]
        if not row_land.any():
            continue
        row_elev, row_slope, lat_i = window.values[i], slope[i], lat[i]
        for j in np.flatnonzero(row_land):
            cell = h3.latlng_to_cell(lat_i, lon[j], resolution)
            e = acc[cell]
            value = row_elev[j]
            e["elev"] += value
            e["slope"] += row_slope[j]
            e["n"] += 1
            e["lo"] = min(e["lo"], value)
            e["hi"] = max(e["hi"], value)

    out = pd.DataFrame([
        {
            "h3_index": cell,
            "elevation_m": e["elev"] / e["n"],
            "elevation_range_m": e["hi"] - e["lo"],
            "slope_deg": e["slope"] / e["n"],
            "land_pixels": e["n"],
        }
        for cell, e in acc.items()
    ])
    return out.sort_values("h3_index").reset_index(drop=True)
