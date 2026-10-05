"""Real terrain: elevation and slope per H3 cell, from the USGS 3DEP DEM.

``orchestration.state_runner`` builds its terrain from mock generators, and
slope is the most consequential thing it invents. Slope drives flood routing
and the topographic wetness index, soil saturation, frost-heave drainage, and
the shrink-swell term in drought - so a wrong slope is wrong water everywhere.

Measured against the mock on Rhode Island, over land only: real per-cell slope
at res 8 averages **1.92 degrees** with a median of 1.81, while the mock hands
out a linspace from 0.5 to 20. Rhode Island is genuinely flat, and the mock was
treating most of it as hill country.

That figure belongs to the ~100 m pixels this module requests by default. At
8.9 m, :mod:`hazard_platform.sources.dem` measures 3.07 degrees over the same
state at res 9 - higher, not lower, because finer pixels resolve the local
gradients a 100 m raster averages away. Neither number is wrong; a slope
without its pixel size is.

Read :data:`MASK_EXACT_ZERO_AS_WATER` before trusting any aggregate here: an
earlier version of this module masked only elevations below -1 m, which let the
Atlantic in as 32.5 % of the pixels at zero slope and reported 1.39 degrees
where the land-only figure is 1.92. (An earlier revision of this module
reported 2.65 for that figure; it fell to 1.92 when water stopped being
filled with the mean land elevation - see :func:`slope_degrees`.)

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
import logging
import math
import time
import urllib.parse
import urllib.request
from collections import defaultdict
from pathlib import Path

import h3
import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage

from .raster import RasterWindow

logger = logging.getLogger(__name__)

#: Re-exported: the raster geometry is shared with :mod:`hazard_platform.sources.landcover`,
#: so a fix to it cannot apply to one reader and not the other.
__all__ = [
    "EXTENT_IS_EQUALISED_BY_THE_SERVER",
    "MAX_PLAUSIBLE_ELEVATION_M",
    "SPIKE_DEVIATION_M",
    "RasterWindow",
    "cell_terrain",
    "fetch_elevation_raster",
    "fill_to_nearest_land",
    "land_mask",
    "served_extent",
    "slope_degrees",
    "spike_mask",
    "square_degree_size",
]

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
#: the measured mean slope from 1.39 to **1.92 degrees**. (That second figure
#: read 2.65 until water stopped being filled with the mean land elevation,
#: which had been differencing a fictitious wall into every coastal pixel; see
#: :func:`slope_degrees`.)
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

#: Elevations above this are not elevations. 3DEP returns **uninitialised
#: float32 garbage** in places, not only the documented ``-9999`` sentinel: over
#: Nantucket the raster holds values from -1.43e19 to **+5.24e36**.
#:
#: The low side was already guarded by :data:`SEA_LEVEL_FLOOR_M` and
#: :data:`MASK_EXACT_ZERO_AS_WATER`, so nobody had checked the ceiling - and
#: ``values > -1.0`` happily admits 5.24e36 as land. It then survives the
#: nearest-land fill (which only replaces *masked* pixels) and poisons every
#: statistic computed over the window: Nantucket's county TPI came out at
#: 2.9e16 where the physical range is single-digit metres.
#:
#: 9 000 m is chosen as a bound no terrestrial elevation can reach - Everest is
#: 8 849 m and the highest point in CONUS is 4 421 m - so it cannot reject real
#: ground anywhere on Earth while rejecting every garbage pattern seen. NaN and
#: infinity are excluded by the same test, since neither compares true.
MAX_PLAUSIBLE_ELEVATION_M = 9000.0

#: Deviation from the local median above which a pixel is a spike, not terrain.
#:
#: The 9 000 m ceiling catches 3DEP's wild float32 garbage but not its merely
#: wrong values, and over Nantucket there are both. The island's real
#: distribution runs to 25.3 m at the 99.9th percentile - consistent with a
#: high point near 33 m - and then jumps to 688.5 m at the maximum. The
#: offenders are **31 isolated pixels**, 20 of them above 200 m, and every
#: connected region of them is exactly **one pixel** across. That is speckle,
#: not ground.
#:
#: Single pixels are the worst possible shape for this, because they are
#: invisible in a mean and dominate everything else: one 688 m pixel on a 60 m
#: grid is an 85-degree slope, and it lands in ``slope_max_deg``,
#: ``elevation_range_m``, ``tri_m``, ``roughness_m``, the curvatures and the
#: TPI at every radius.
#:
#: The test is against a 5x5 **median**, which is what makes 100 m safe on
#: genuinely steep ground: on a uniform slope, however steep, the median of a
#: 5x5 window is close to its centre pixel, so the deviation is near zero. Only
#: an isolated spire deviates, and a 100 m spire between adjacent pixels is not
#: a landform at any resolution this module requests.
SPIKE_DEVIATION_M = 100.0

#: Window side for the median that :data:`SPIKE_DEVIATION_M` is measured
#: against. 5 rather than 3 so that a pair of adjacent bad pixels cannot carry
#: the median with them.
SPIKE_MEDIAN_WINDOW_PX = 5

#: The ImageServer *advertises* a cap of 8000 x 8000 pixels. It does not
#: honour it: requests above roughly 32 MB of response return HTTP 500,
#: persistently and immediately on retry. Measured against the live service at
#: 30 m over Rhode Island:
#:
#: ==============  =========  =========  ======
#: request         megapixels  response   result
#: ==============  =========  =========  ======
#: 2800 x 2800        7.8      31.7 MB    OK
#: 2900 x 2900        8.4            -    500
#: 2000 x 4000        8.0      31.5 MB    OK
#: 4000 x 2000        8.0            -    500
#: 1000 x 7800        7.8      15.7 MB    OK
#: ==============  =========  =========  ======
#:
#: Note 2000x4000 succeeding where 4000x2000 fails at the same pixel count:
#: the TIFF is compressed, so the limit falls on *bytes*, which depend on how
#: much detail the terrain in that particular box contains. The failure
#: threshold is therefore not predictable from the request, and the only robust
#: strategy is to tile conservatively - which is what
#: :data:`hazard_platform.sources.dem.DEFAULT_TILE_PX` does at 2000 px
#: (16.8 MB observed, comfortably inside the limit).
MAX_IMAGE_PX = 8000

#: Response size above which the service returns 500 rather than data.
#: Informational: it cannot be enforced before the request is made.
PRACTICAL_RESPONSE_LIMIT_MB = 32.0

#: Transient failures do happen on top of the size limit, and a tiled read
#: multiplies the exposure - one 500 on tile 24 of 25 loses the whole run.
FETCH_ATTEMPTS = 4
FETCH_BACKOFF_S = 2.0



#: An ``exportImage`` request whose bbox aspect ratio does not match its
#: ``size`` aspect ratio does **not** fail and does not return the bbox asked
#: for: the server equalises degrees-per-pixel on both axes and expands the
#: deficient axis symmetrically about its centre. Measured against the live
#: service on six request shapes, :func:`served_extent` reproduces the returned
#: extent to 1e-14 degrees.
#:
#: Silent expansion is far worse than an error, because the pixels are then
#: georeferenced wrongly and every one is binned into the wrong H3 cell. For
#: the ``size=(900, 1000)`` request this module has always used:
#:
#: =======  =====================  ==========================  ==================
#: state    bbox (lon x lat, deg)  extent moved N and S         pixel-size error
#: =======  =====================  ==========================  ==================
#: RI       0.787 x 0.873          80 m                        0.17 %
#: CA       10.278 x 9.475         107 529 m                    20.5 %
#: TX       13.138 x 10.664        217 479 m                    36.9 %
#: CO       7.018 x 4.010          209 407 m                    94.5 %
#: =======  =====================  ==========================  ==================
#:
#: Rhode Island escaped by coincidence - its bbox is very nearly 9:10 - which
#: is exactly why the defect survived: the one state the platform runs on is
#: the one state where it barely shows.
EXTENT_IS_EQUALISED_BY_THE_SERVER = True


def served_extent(
    min_lon: float,
    min_lat: float,
    max_lon: float,
    max_lat: float,
    *,
    size: tuple[int, int],
) -> tuple[float, float, float, float]:
    """The extent the ImageServer will actually return for this request.

    See :data:`EXTENT_IS_EQUALISED_BY_THE_SERVER`. Returns the requested box
    unchanged when the aspect ratios already agree.
    """
    cols, rows = size
    if cols <= 0 or rows <= 0:
        raise ValueError(f"size must be positive, got {size}")
    deg = max((max_lon - min_lon) / cols, (max_lat - min_lat) / rows)
    mid_lon = (min_lon + max_lon) / 2.0
    mid_lat = (min_lat + max_lat) / 2.0
    half_w = deg * cols / 2.0
    half_h = deg * rows / 2.0
    return (mid_lon - half_w, mid_lat - half_h, mid_lon + half_w, mid_lat + half_h)


def square_degree_size(
    min_lon: float,
    min_lat: float,
    max_lon: float,
    max_lat: float,
    *,
    deg_per_px: float,
) -> tuple[int, int]:
    """Pixel dimensions that make a bbox request immune to server expansion.

    A request is honoured exactly when ``span_lon / cols == span_lat / rows``,
    so the safe way to ask for a raster is to pick one degrees-per-pixel and
    derive both dimensions from it. Note that square *in degrees* is not square
    in metres: at 41 N a square-degree pixel is 83 m east by 111 m north, which
    is why :meth:`~hazard_platform.sources.raster.RasterWindow.pixel_size_m`
    returns the two separately and every kernel takes them separately.
    """
    if deg_per_px <= 0:
        raise ValueError(f"deg_per_px must be positive, got {deg_per_px}")
    cols = max(1, round((max_lon - min_lon) / deg_per_px))
    rows = max(1, round((max_lat - min_lat) / deg_per_px))
    return cols, rows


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
    attempts: int = FETCH_ATTEMPTS,
    backoff_s: float = FETCH_BACKOFF_S,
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
        request_url = f"{url}?{urllib.parse.urlencode(params)}"
        payload = _fetch_with_retry(
            request_url, timeout_s=timeout_s, size=(cols, rows),
            attempts=attempts, backoff_s=backoff_s,
        )
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_bytes(payload)
    Image.MAX_IMAGE_PIXELS = None
    with Image.open(io.BytesIO(payload)) as img:
        values = np.array(img, dtype=np.float64)
    # Georeference to what the server RETURNED, not to what was asked for. See
    # EXTENT_IS_EQUALISED_BY_THE_SERVER: a bbox whose aspect ratio disagrees
    # with ``size`` comes back expanded, and trusting the requested box puts
    # every Colorado pixel 209 km from where it belongs.
    extent = served_extent(min_lon, min_lat, max_lon, max_lat, size=(cols, rows))
    drift_deg = max(abs(a - b) for a, b in zip(extent, (min_lon, min_lat, max_lon, max_lat)))
    if drift_deg > 1e-6:
        logger.warning(
            "3DEP expanded the request by up to %.4f deg (%.0f m) because the bbox "
            "aspect ratio does not match size=%s; the window is georeferenced to the "
            "served extent. Use square_degree_size() to request a box that is "
            "honoured exactly.",
            drift_deg, drift_deg * 110570.0, (cols, rows),
        )
    return RasterWindow(values, *extent)


def fill_to_nearest_land(values: np.ndarray, land: np.ndarray) -> np.ndarray:
    """Replace water and no-data with the nearest land elevation.

    Used only to make a gradient computable across a coastline; every
    statistic is masked back to real land pixels afterwards, so no filled
    value reaches an output. Filling with a constant instead - any constant -
    manufactures a step at the shore, and a step differenced is a slope. See
    :func:`slope_degrees`.
    """
    land = np.asarray(land, dtype=bool)
    if land.all():
        return values
    if not land.any():
        return np.zeros_like(values)
    indices = ndimage.distance_transform_edt(
        ~land, return_distances=False, return_indices=True,
    )
    return values[tuple(indices)]


def _fetch_with_retry(
    request_url: str,
    *,
    timeout_s: float,
    size: tuple[int, int],
    attempts: int = FETCH_ATTEMPTS,
    backoff_s: float = FETCH_BACKOFF_S,
) -> bytes:
    """GET a TIFF, retrying transient failures with exponential backoff.

    A size-limit 500 (see :data:`PRACTICAL_RESPONSE_LIMIT_MB`) is persistent
    and retrying it only wastes time, but the two are indistinguishable from
    the response, so every failure is retried and the final error says which
    one to suspect.
    """
    last: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            with urllib.request.urlopen(request_url, timeout=timeout_s) as resp:
                payload = resp.read()
            if payload[:2] not in (b"II", b"MM"):  # TIFF magic
                raise RuntimeError(f"3DEP did not return a TIFF: {payload[:200]!r}")
            return payload
        except Exception as exc:  # retry anything the service does
            last = exc
            if attempt < attempts:
                delay = backoff_s * 2 ** (attempt - 1)
                logger.warning(
                    "3DEP fetch failed (%s: %s); attempt %d/%d, retrying in %.0fs",
                    type(exc).__name__, exc, attempt, attempts, delay,
                )
                time.sleep(delay)
    raise RuntimeError(
        f"3DEP failed {attempts} times for a {size[0]}x{size[1]} request. If this "
        f"is an HTTP 500 it is most likely the undocumented ~"
        f"{PRACTICAL_RESPONSE_LIMIT_MB:.0f} MB response limit rather than a "
        f"transient fault - request fewer pixels per tile.",
    ) from last


def land_mask(
    window: RasterWindow,
    *,
    sea_level_floor_m: float = SEA_LEVEL_FLOOR_M,
    mask_exact_zero: bool = MASK_EXACT_ZERO_AS_WATER,
    max_elevation_m: float = MAX_PLAUSIBLE_ELEVATION_M,
    despeckle: bool = True,
) -> np.ndarray:
    """Boolean mask of land pixels: bounded on both sides, and despeckled.

    Three separate things can make a pixel not-ground, and each was found the
    hard way:

    * below :data:`SEA_LEVEL_FLOOR_M`, or exactly ``0.0`` - see
      :data:`MASK_EXACT_ZERO_AS_WATER`, which is how the Atlantic used to be
      counted as flat land;
    * above :data:`MAX_PLAUSIBLE_ELEVATION_M` - 3DEP's uninitialised float32
      values, up to 5.24e36;
    * an isolated spike, however plausible its value in isolation - see
      :data:`SPIKE_DEVIATION_M`.

    This is the single definition of "real ground" for both readers, which is
    why the neighbourhood test lives here rather than in one caller: a spike
    masked for the DEM suite and not for ``cell_terrain`` would give the two a
    silently different idea of the same window.
    """
    values = window.values
    mask = (values > sea_level_floor_m) & (values < max_elevation_m)
    if mask_exact_zero:
        mask &= values != 0.0
    if despeckle and mask.any():
        mask &= ~spike_mask(values, mask)
    return mask


def spike_mask(
    values: np.ndarray,
    land: np.ndarray,
    *,
    deviation_m: float = SPIKE_DEVIATION_M,
    window_px: int = SPIKE_MEDIAN_WINDOW_PX,
) -> np.ndarray:
    """Land pixels that deviate from their local median by more than ``deviation_m``.

    See :data:`SPIKE_DEVIATION_M`. Water is filled with the nearest land value
    before the median so that a shoreline pixel is compared against the land it
    continues from rather than against a sentinel - otherwise every coastal
    pixel would look like a spike and the guard would eat the coastline.
    """
    if not land.any():
        return np.zeros(values.shape, dtype=bool)
    filled = fill_to_nearest_land(values, land)
    local = ndimage.median_filter(filled, size=window_px, mode="nearest")
    return land & (np.abs(filled - local) > deviation_m)


def slope_degrees(window: RasterWindow, *, land: np.ndarray) -> np.ndarray:
    """Pixel-scale slope in degrees, NaN where not land.

    Computed with real metre spacing in both axes, which matters at this
    latitude: a degree of longitude is ~83 km against ~111 km for latitude, so
    treating pixels as square would bias every slope toward the east-west
    direction.

    Water is filled with its **nearest land value** before differencing and
    masked out again afterwards. An earlier version filled it with the
    raster's mean land elevation, which is a cliff wherever that mean differs
    from the local ground - on a coastline, everywhere. Measured on 9 m pixels
    over a ramped synthetic shore, shoreline slope read 45.4 degrees under the
    constant fill against 3.2 under the nearest-land fill, and the whole-domain
    mean land slope was inflated by a third. On real 3 m lidar near
    Narragansett Bay the shoreline figures were 28.5 and 0.36 degrees.
    :func:`hazard_platform.sources.dem.coastal_slope_bias` measures it on any
    window.
    """
    interior = fill_to_nearest_land(window.values, land)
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
