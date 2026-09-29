"""Real land cover per H3 cell: NLCD class mix, tree canopy, and impervious.

Source: the MRLC GeoServer WMS (https://www.mrlc.gov/geoserver/mrlc_display/wms),
which serves the National Land Cover Database for the conterminous US. Three
layers are read:

* ``NLCD_2021_Land_Cover_L48``  -- the 21-class thematic classification
* ``nlcd_tcc_conus_2021_v2021-4`` -- tree canopy cover, percent
* ``NLCD_2021_Impervious_L48``  -- impervious surface, percent

This replaces ``mock.landcover.generate_mock_landcover``, whose classes were a
spatially-correlated random field drawn from state-level class weights. The
mock got the *proportions* roughly right but placed them arbitrarily, so no
cell's roughness or canopy corresponded to what is actually on the ground.

Decoding, and why it needs a guard
----------------------------------
WMS ``GetMap`` renders for display, so even with ``format=image/geotiff`` the
land-cover response is a *palette* image: the stored pixel value is a palette
index, not the NLCD class code. Empirically the index order is the canonical
NLCD class list (:data:`PALETTE_CLASS_ORDER`), with index 0 as nodata.

The palette's RGB values cannot be used to recover the class, and this is a
trap worth stating plainly: NLCD's published legend gives class 43 (mixed
forest) and class 73 (lichens) the *same* colour, 181/201/142. A
nearest-colour decode therefore mislabels every mixed-forest pixel, which in
New England is a large share of the map. So the index order is the authority
and RGB is only ever a cross-check that the order has not shifted --
:func:`decode_landcover` verifies each index against the legend colour and
raises if MRLC ever reorders the palette, which would otherwise silently
relabel the entire raster.

The two percent layers are also palette images, but there the index *is* the
percentage (validated against the thematic layer: mean impervious rises
8 / 36 / 64 / 89 percent across NLCD developed-open / low / medium / high,
matching the class definitions, and canopy reads 75-80 percent over the three
forest classes against 6 percent over dense urban). Impervious uses 101 as
nodata rather than a value in range.

What this module deliberately does not do
-----------------------------------------
It reports land cover only. The mapping from NLCD class to aerodynamic
roughness length z0 lives in the orchestration layer, which already owns that
table; duplicating it here would create two definitions of z0 that could
drift apart.

Because a cell is summarised by its *modal* class, sub-cell heterogeneity is
discarded -- a cell that is 51 percent forest and 49 percent developed is
reported as forest. ``nlcd_class_fraction`` records how dominant the modal
class actually was, and the grouped fractions carry the rest of the mix, so a
consumer can tell a uniform cell from a mixed one instead of assuming purity.
"""

from __future__ import annotations

import io
import urllib.parse
import urllib.request
from collections import defaultdict
from pathlib import Path

import h3
import numpy as np
import pandas as pd
from PIL import Image

from .raster import RasterWindow

NLCD_WMS_URL = "https://www.mrlc.gov/geoserver/mrlc_display/wms"

LANDCOVER_LAYER = "NLCD_2021_Land_Cover_L48"
CANOPY_LAYER = "nlcd_tcc_conus_2021_v2021-4"
IMPERVIOUS_LAYER = "NLCD_2021_Impervious_L48"

#: Palette index ``i`` holds ``PALETTE_CLASS_ORDER[i - 1]``; index 0 is nodata.
PALETTE_CLASS_ORDER: tuple[int, ...] = (
    11, 12, 21, 22, 23, 24, 31, 32, 41, 42, 43,
    51, 52, 71, 72, 73, 74, 81, 82, 90, 95,
)

#: Published NLCD legend colours, used ONLY to detect a palette reorder.
#: Entries are ``None`` for classes that do not occur in the validation
#: extent and whose legend colour this module has therefore never confirmed
#: against the served palette -- asserting an unverified colour would turn a
#: guard into a false alarm. The 15 confirmed anchors span the full index
#: range (1 through 21), which is enough to catch any reordering.
NLCD_LEGEND_RGB: dict[int, tuple[int, int, int] | None] = {
    11: (70, 107, 159),    # open water
    12: None,              # perennial ice/snow
    21: (222, 197, 197),   # developed, open space
    22: (217, 146, 130),   # developed, low intensity
    23: (235, 0, 0),       # developed, medium intensity
    24: (171, 0, 0),       # developed, high intensity
    31: (179, 172, 159),   # barren land
    32: None,              # unconsolidated shore
    41: (104, 171, 95),    # deciduous forest
    42: (28, 95, 44),      # evergreen forest
    43: (181, 197, 143),   # mixed forest
    51: None,              # dwarf scrub
    52: (204, 184, 121),   # shrub/scrub
    71: (223, 223, 194),   # grassland/herbaceous
    72: None,              # sedge/herbaceous
    73: None,              # lichens
    74: None,              # moss
    81: (220, 217, 57),    # pasture/hay
    82: (171, 108, 40),    # cultivated crops
    90: (184, 217, 235),   # woody wetlands
    95: (108, 159, 184),   # emergent herbaceous wetlands
}

#: The served palette is quantised, so colours differ from the published
#: legend by a few counts per channel. The largest deviation observed across
#: the confirmed anchors is 4; 8 leaves headroom without admitting a
#: neighbouring class (the closest distinct legend pair is further apart).
PALETTE_RGB_TOLERANCE = 8

NODATA_INDEX = 0
IMPERVIOUS_NODATA = 101
PERCENT_MAX = 100

#: Groups whose fractions are reported per cell. Every class in
#: :data:`PALETTE_CLASS_ORDER` belongs to exactly one group, so the fractions
#: over a cell's classified pixels sum to 1.
CLASS_GROUPS: dict[str, tuple[int, ...]] = {
    "water": (11, 12),
    "developed": (21, 22, 23, 24),
    "barren": (31, 32),
    "forest": (41, 42, 43),
    "shrub_grass": (51, 52, 71, 72, 73, 74),
    "agriculture": (81, 82),
    "wetland": (90, 95),
}

MAX_IMAGE_PX = 4000


def _wms_params(layer: str, bbox: tuple[float, float, float, float],
                size: tuple[int, int]) -> dict[str, str]:
    min_lon, min_lat, max_lon, max_lat = bbox
    cols, rows = size
    # WMS 1.1.1 with SRS= takes bbox as lon/lat; 1.3.0 with CRS=EPSG:4326
    # swaps to lat/lon, which is a silent transposition if got wrong, so
    # this reader pins 1.1.1 deliberately.
    return {
        "service": "WMS",
        "version": "1.1.1",
        "request": "GetMap",
        "layers": layer,
        "srs": "EPSG:4326",
        "bbox": f"{min_lon},{min_lat},{max_lon},{max_lat}",
        "width": str(cols),
        "height": str(rows),
        "format": "image/geotiff",
    }


def fetch_nlcd_raster(
    min_lon: float,
    min_lat: float,
    max_lon: float,
    max_lat: float,
    *,
    layer: str = LANDCOVER_LAYER,
    size: tuple[int, int] = (900, 1000),
    cache_path: Path | None = None,
    url: str = NLCD_WMS_URL,
    timeout_s: float = 240.0,
) -> tuple[RasterWindow, list[int] | None]:
    """Fetch one NLCD layer for a bbox, returning the window and its palette.

    ``size`` is ``(cols, rows)``. The default gives roughly 80-110 m pixels
    over a one-degree box -- close to NLCD's native 30 m after the server's
    own resampling, and fine enough that an H3 res-8 cell aggregates tens of
    pixels.

    The palette is returned alongside the window because decoding the
    thematic layer needs it for the reorder guard; it is ``None`` for a
    response that carries no palette.
    """
    cols, rows = size
    if cols > MAX_IMAGE_PX or rows > MAX_IMAGE_PX:
        raise ValueError(
            f"requested {cols}x{rows} exceeds the WMS cap of {MAX_IMAGE_PX}; "
            "tile the bbox instead",
        )
    if cache_path is not None and cache_path.exists():
        payload = cache_path.read_bytes()
    else:
        params = _wms_params(layer, (min_lon, min_lat, max_lon, max_lat), size)
        with urllib.request.urlopen(
            f"{url}?{urllib.parse.urlencode(params)}", timeout=timeout_s,
        ) as resp:
            payload = resp.read()
        if payload[:2] not in (b"II", b"MM"):  # TIFF magic
            # A WMS reports failure as an XML ServiceException with a 200.
            raise RuntimeError(
                f"MRLC did not return a TIFF for {layer!r}: {payload[:300]!r}",
            )
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_bytes(payload)
    Image.MAX_IMAGE_PIXELS = None
    with Image.open(io.BytesIO(payload)) as img:
        palette = img.getpalette()
        values = np.array(img, dtype=np.uint8)
    if values.ndim != 2:
        raise RuntimeError(
            f"expected a single-band palette raster for {layer!r}, "
            f"got shape {values.shape}; the server may have rendered RGB",
        )
    # The cache key is the caller's filename, which encodes neither the bbox
    # nor the size. A cache written for a different request would otherwise be
    # returned silently, and the resulting window would claim a bbox its
    # pixels do not cover -- every cell assignment downstream would be shifted.
    if values.shape != (rows, cols):
        raise RuntimeError(
            f"raster for {layer!r} is {values.shape[1]}x{values.shape[0]} but "
            f"{cols}x{rows} was requested"
            + (f"; the cache at {cache_path} was written for a different "
               "request and must be deleted" if cache_path is not None
               and cache_path.exists() else ""),
        )
    return RasterWindow(values, min_lon, min_lat, max_lon, max_lat), palette


def verify_palette(palette: list[int] | None, indices: np.ndarray) -> None:
    """Raise if the served palette no longer matches the NLCD legend order.

    Only indices actually present in the raster are checked, against only the
    classes whose legend colour is confirmed in :data:`NLCD_LEGEND_RGB`. A
    reorder shifts every index, so any single confirmed anchor catches it.
    """
    if palette is None:
        raise RuntimeError(
            "land-cover response carried no palette, so its pixel values "
            "cannot be decoded to NLCD classes",
        )
    present = [
        int(v) for v in np.unique(indices) if int(v) != NODATA_INDEX
    ]
    checked = 0
    for idx in present:
        if idx > len(PALETTE_CLASS_ORDER):
            raise RuntimeError(
                f"palette index {idx} exceeds the {len(PALETTE_CLASS_ORDER)} "
                "known NLCD classes; the served palette has changed",
            )
        expected = NLCD_LEGEND_RGB[PALETTE_CLASS_ORDER[idx - 1]]
        if expected is None:
            continue
        rgb = tuple(palette[3 * idx: 3 * idx + 3])
        drift = max(abs(a - b) for a, b in zip(rgb, expected))
        if drift > PALETTE_RGB_TOLERANCE:
            cls = PALETTE_CLASS_ORDER[idx - 1]
            raise RuntimeError(
                f"palette index {idx} should be NLCD class {cls} "
                f"(legend RGB {expected}) but the served colour is {rgb}, "
                f"off by {drift} > {PALETTE_RGB_TOLERANCE}; the palette order "
                "has changed and every pixel would be mislabelled",
            )
        checked += 1
    # An all-nodata raster has nothing to decode and nothing to guard; it is
    # an empty result, not an unguarded one.
    if present and checked == 0:
        raise RuntimeError(
            "no palette index could be verified against the NLCD legend, so "
            "the class decode is unguarded",
        )


def decode_landcover(window: RasterWindow, palette: list[int] | None) -> np.ndarray:
    """Palette indices -> NLCD class codes, with 0 for nodata.

    Verifies the palette order first; see the module docstring for why a
    colour-based decode is not safe here.
    """
    verify_palette(palette, window.values)
    classes = np.zeros(window.values.shape, dtype=np.int16)
    for idx, cls in enumerate(PALETTE_CLASS_ORDER, start=1):
        classes[window.values == idx] = cls
    return classes


def decode_percent(window: RasterWindow, *, nodata: int | None = None) -> np.ndarray:
    """A percent layer's palette indices -> float percent, NaN where nodata.

    Values above 100 that are not the declared nodata are an unrecognised
    encoding rather than a saturated percentage, so they raise instead of
    being clipped into a plausible-looking number.
    """
    values = window.values.astype(np.float64)
    if nodata is not None:
        values[window.values == nodata] = np.nan
    bad = np.isfinite(values) & (values > PERCENT_MAX)
    if bad.any():
        raise RuntimeError(
            f"percent layer holds {int(bad.sum())} pixel(s) above "
            f"{PERCENT_MAX} that are not the declared nodata "
            f"({nodata}); values seen: {sorted(set(values[bad].tolist()))[:8]}",
        )
    return values


def cell_landcover(
    window: RasterWindow,
    palette: list[int] | None,
    *,
    resolution: int,
    canopy: np.ndarray | None = None,
    impervious: np.ndarray | None = None,
) -> pd.DataFrame:
    """Per-H3-cell land cover from an NLCD raster.

    Returns one row per cell containing at least one classified pixel, with
    the modal ``nlcd_class``, the modal share ``nlcd_class_fraction``, a
    ``*_fraction`` column per group in :data:`CLASS_GROUPS`, and
    ``landcover_pixels``. ``canopy`` and ``impervious`` are optional
    percent rasters on the same grid; when supplied they are averaged over
    each cell's classified pixels into ``canopy_cover_pct`` and
    ``impervious_pct``.

    Ties for the modal class are broken toward the lower class code so the
    result does not depend on dictionary iteration order.
    """
    if resolution < 0 or resolution > 15:
        raise ValueError(f"h3 resolution out of range: {resolution}")
    classes = decode_landcover(window, palette)
    for name, extra in (("canopy", canopy), ("impervious", impervious)):
        if extra is not None and extra.shape != window.values.shape:
            raise ValueError(
                f"{name} raster shape {extra.shape} does not match the "
                f"land-cover raster {window.values.shape}",
            )
    classified = classes != 0
    if not classified.any():
        return pd.DataFrame()

    lat, lon = window.pixel_centres()
    rows = window.shape[0]
    acc: dict[str, dict] = defaultdict(
        lambda: {"counts": defaultdict(int), "n": 0,
                 "canopy": 0.0, "canopy_n": 0,
                 "imp": 0.0, "imp_n": 0},
    )
    for i in range(rows):
        row_ok = classified[i]
        if not row_ok.any():
            continue
        row_cls, lat_i = classes[i], lat[i]
        row_can = None if canopy is None else canopy[i]
        row_imp = None if impervious is None else impervious[i]
        for j in np.flatnonzero(row_ok):
            e = acc[h3.latlng_to_cell(lat_i, lon[j], resolution)]
            e["counts"][int(row_cls[j])] += 1
            e["n"] += 1
            if row_can is not None and np.isfinite(row_can[j]):
                e["canopy"] += float(row_can[j])
                e["canopy_n"] += 1
            if row_imp is not None and np.isfinite(row_imp[j]):
                e["imp"] += float(row_imp[j])
                e["imp_n"] += 1

    group_of = {c: g for g, members in CLASS_GROUPS.items() for c in members}
    records = []
    for cell, e in acc.items():
        n = e["n"]
        modal = min(e["counts"], key=lambda c: (-e["counts"][c], c))
        row = {
            "h3_index": cell,
            "nlcd_class": modal,
            "nlcd_class_fraction": e["counts"][modal] / n,
            "landcover_pixels": n,
        }
        for group in CLASS_GROUPS:
            row[f"{group}_fraction"] = 0.0
        for cls, count in e["counts"].items():
            row[f"{group_of[cls]}_fraction"] += count / n
        if canopy is not None:
            row["canopy_cover_pct"] = (
                e["canopy"] / e["canopy_n"] if e["canopy_n"] else np.nan
            )
        if impervious is not None:
            row["impervious_pct"] = (
                e["imp"] / e["imp_n"] if e["imp_n"] else np.nan
            )
        records.append(row)

    out = pd.DataFrame(records)
    return out.sort_values("h3_index").reset_index(drop=True)
