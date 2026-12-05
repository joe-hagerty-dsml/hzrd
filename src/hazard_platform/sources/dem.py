"""High-fidelity terrain: the full DEM derivative suite, per H3 cell.

``sources.elevation`` answers the question it was built for - what is the mean
elevation and mean slope of this cell - from one coarse raster in one request.
This module answers a wider one: *what shape is this ground, and where does
water go on it*, at the finest resolution 3DEP will serve.

Why that is a different problem
-------------------------------

Elevation and slope are the only terrain the hazard pipelines currently
measure, and between them they cannot distinguish:

* a converging hollow from a diverging spur at the same slope - the wet cell
  from the dry one (:func:`~hazard_platform.foundation.terrain.raster_kernels.curvature`);
* broken ground from a smooth tilted plane - a uniform 30-degree hillside and
  a boulder field score the same slope
  (:func:`~hazard_platform.foundation.terrain.raster_kernels.vector_ruggedness_measure`);
* a cell 2 m above its channel from one 40 m above it - the single strongest
  topographic flood signal there is
  (:func:`~hazard_platform.foundation.terrain.raster_kernels.height_above_nearest_drainage`);
* a lee slope from a windward slope of identical steepness
  (:func:`~hazard_platform.foundation.terrain.raster_kernels.topographic_shelter_sx`);
* a ridge crest from a valley floor at the same elevation and grade
  (:func:`~hazard_platform.foundation.terrain.raster_kernels.topographic_position_index`).

Each of those is variance that no amount of refitting an elevation or slope
coefficient can reach, because the information is not in those two columns at
any resolution.

Resolution, and what it actually costs
--------------------------------------

The 3DEP ImageServer reports a native pixel size of **1 m** - it serves
best-available lidar, not the 10 m seamless product - and caps a single request
at 8000 x 8000. Measured on a 1.1 km box in inland Rhode Island, the extra
resolution is real and not interpolation:

==============  ==============  ==============
statistic       0.8 m pixels    8 m pixels
==============  ==============  ==============
mean slope      2.61 deg        2.18 deg
p95 slope       11.35 deg       8.77 deg
max slope       56.02 deg       20.73 deg
==============  ==============  ==============

The 56-degree pixel is a road cut. The 8 m raster cannot hold it.

What it costs over the Rhode Island bbox, as :func:`tile_plan` reports it:

=========  ==========  =====  =========  ============  ===============
target px  delivered   tiles  megapixels  download      H3 assignment
=========  ==========  =====  =========  ============  ===============
30 m       22.6x30.0 m     4        10      0.04 GB     ~0.3 min
10 m        7.5x10.0 m    30        92       0.37 GB    ~2.6 min
3 m         2.3x 3.0 m   270     1 019       4.1 GB     ~7 min
1 m         0.8x 1.0 m 2 288     9 175        37 GB     ~28 min
=========  ==========  =====  =========  ============  ===============

"Delivered" is east x north, and it is not square: see :func:`tile_plan` for
why the request has to be square in *degrees* instead, and why the target is
taken from the latitude scale so the delivered resolution is never coarser
than asked for on either axis.

So 1 m is a corridor-and-substation resolution, not a statewide one, and
:data:`DEFAULT_MAX_DOWNLOAD_MB` makes the caller say so out loud before a run
starts pulling 37 GB. Nothing here holds the whole raster: tiles are fetched,
reduced to per-cell partial sums, and discarded, so peak memory is one tile
regardless of domain size.

Two scales, deliberately
------------------------

A derivative is only meaningful at the scale it was taken, and the derivatives
here split cleanly in two:

**Local form** (:func:`cell_surface_form`) - slope, aspect, curvature,
ruggedness, roughness, near-field position. All are 3x3-to-30 m neighbourhood
operations, so they are computed per tile at the full requested resolution and
benefit from every metre of it.

**Flow and far-field shelter** (:func:`cell_flow_and_shelter`) - flow
accumulation, wetness, stream power, height above drainage, hillslope position,
sky view, upwind shelter. None of these is a local operation: flow
accumulation at a pixel depends on every pixel draining to it, which crosses
any tile boundary you care to draw, and a horizon search needs kilometres of
terrain in one array. These are computed **once on a single coarser
domain-wide raster** (default 30 m) because that is the honest way to do them,
and :func:`cell_terrain` stamps the resolution of each group onto the frame so
a 30 m TWI is never mistaken for a 1 m one.

The shoreline fill
------------------

``elevation.slope_degrees`` fills water with the *global mean* elevation before
differencing. On Rhode Island that stands a 30 m wall of fictitious land in
the Atlantic and makes every coastal pixel a cliff. This module fills water
with its **nearest land value** instead (:func:`_fill_to_nearest_land`), which
leaves the shoreline flat, as water is. See
:func:`hazard_platform.sources.dem.coastal_slope_bias` for the measured size of
that difference.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import h3
import numpy as np
import pandas as pd
from scipy import ndimage

from hazard_platform.foundation.terrain import raster_kernels as rk

from .cache import SourceCache
from .elevation import (
    DEP_EXPORT_URL,
    fetch_elevation_raster,
    land_mask,
)
from .elevation import (
    fill_to_nearest_land as _fill_to_nearest_land,
)
from .raster import RasterWindow

logger = logging.getLogger(__name__)

__all__ = [
    "DEFAULT_MAX_DOWNLOAD_MB",
    "DemPlan",
    "FlowScales",
    "SurfaceScales",
    "TileSpec",
    "assign_h3_row",
    "cell_flow_and_shelter",
    "cell_surface_form",
    "cell_terrain",
    "coastal_slope_bias",
    "stream_tiles",
    "tile_plan",
]

#: Per-tile pixel cap. Well below the server's 8000, because the tile is held
#: in memory alongside roughly fifteen derived float64 arrays of the same
#: shape: 8000 x 8000 would be 512 MB per array and ~8 GB per tile, while
#: 2000 x 2000 is 32 MB per array and a ~0.5 GB working set.
DEFAULT_TILE_PX = 2000

#: The ImageServer's own advertised cap, for the error message when a caller
#: overrides ``tile_px``. The service does not actually honour it; see
#: :data:`hazard_platform.sources.elevation.PRACTICAL_RESPONSE_LIMIT_MB`.
MAX_REQUEST_PX = 8000

#: Working limit on the single domain-wide hydrology raster, in pixels. Not a
#: service limit - that one is on the response size and is handled by tiling
#: the download - but a memory and runtime one: depression filling is a
#: priority flood in Python, measured at 9.6 s for 3.4 Mpx, so 40 Mpx is about
#: two minutes of fill plus a 320 MB array and several derivatives beside it.
MAX_DOMAIN_PX = 40_000_000

#: Refuse to start a run that would pull more than this, unless the caller
#: raises it explicitly. A 1 m statewide request is 23 GB and 1465 requests;
#: that is a decision, not a default.
DEFAULT_MAX_DOWNLOAD_MB = 2048.0

#: Bytes per pixel on the wire (float32 TIFF, effectively uncompressed).
_BYTES_PER_PX = 4.0

#: Approximate H3 edge length in metres by resolution, used only to choose the
#: scan stride in :func:`assign_h3_row`. Accuracy is irrelevant - a wrong value
#: costs speed, never correctness.
_H3_EDGE_M = {
    6: 3230.0, 7: 1220.0, 8: 461.0, 9: 174.0, 10: 65.9, 11: 24.9, 12: 9.4,
}


@dataclass(frozen=True)
class SurfaceScales:
    """Neighbourhood sizes for the local-form pass, in metres.

    Every radius here becomes a halo requirement: a 30 m TPI on a 1 m raster
    needs 30 extra pixels on each side of every tile, fetched and then thrown
    away. :func:`tile_plan` sizes the halo from these values, so widening them
    silently widens the download.
    """

    tpi_radius_m: float = 30.0
    roughness_radius_m: float = 15.0
    vrm_window_px: int = 3
    steep_thresholds_deg: tuple[float, ...] = (5.0, 10.0, 20.0)

    def halo_px(
        self, px_dx_m: float, px_dy_m: float, *, min_radius_m: float = 0.0,
    ) -> int:
        """Pixels of overlap needed so no kernel reads past a tile edge.

        Sized from the **finer** axis: a metre radius spans more pixels where
        the pixels are smaller, and one halo has to cover both directions.

        ``min_radius_m`` must match the floor the caller will actually apply to
        these radii. A coarse read clamps a too-tight radius upward, and a halo
        sized from the unclamped value would then be too small - reintroducing
        the seam precisely in the case the clamp was added to support.
        """
        finest = min(px_dx_m, px_dy_m)
        if finest <= 0:
            raise ValueError(f"pixel spacing must be positive, got {px_dx_m}, {px_dy_m}")
        needed = [
            max(self.tpi_radius_m, min_radius_m) / finest + 1.0,
            # Doubled: residual_roughness is two stacked box filters, so its
            # reach is 2 * radius. A halo sized for one filter leaves a ring of
            # fictitious roughness along every tile seam.
            2.0 * max(self.roughness_radius_m, min_radius_m) / finest + 1.0,
            self.vrm_window_px / 2.0 + 1.0,
            2.0,  # Horn gradients and curvature read one ring; TRI another
        ]
        return math.ceil(max(needed))


@dataclass(frozen=True)
class FlowScales:
    """Parameters for the domain-wide flow and shelter pass."""

    #: Target pixel size for the hydrology raster. 30 m puts roughly 110
    #: pixels in an H3 res-9 cell, which is enough to route through, while
    #: keeping the whole domain in one array - the non-negotiable requirement
    #: for flow accumulation.
    pixel_size_m: float = 30.0
    #: Flow accumulation above which a cell is treated as a channel, in
    #: *cells*. 500 cells at 30 m is a 0.45 km2 contributing area.
    drainage_threshold_cells: float = 500.0
    #: Radii for hillslope position. These are the scales a tiled pass cannot
    #: reach without a halo larger than the tile.
    tpi_radii_m: tuple[float, ...] = (150.0, 500.0, 2000.0)
    #: Horizon search distance for sky view and upwind shelter.
    horizon_distance_m: float = 2000.0
    horizon_directions: int = 8
    horizon_steps: int = 24
    #: Direction the wind blows FROM, matching
    #: ``TerrainFoundationConfig.prevailing_wind_direction_deg``.
    prevailing_wind_direction_deg: float = 270.0
    #: Degrees of bbox padding so a horizon search near the domain edge sees
    #: real terrain instead of a replicated edge. 0.02 deg is ~2 km.
    edge_pad_deg: float = 0.02


@dataclass(frozen=True)
class TileSpec:
    """One padded raster request, and how much of it to throw away.

    ``min_lon`` .. ``max_lat`` is the **padded** box actually requested;
    ``trim_*`` are the pixel counts to drop from each side afterwards to
    recover the tile's core. The halo exists so that gradients, curvature and
    neighbourhood statistics at the core's edge see real neighbours. Relying on
    edge replication instead would stamp a seam of wrong slope along every tile
    boundary in the domain - a grid of artefacts that looks like terrain.
    """

    row: int
    col: int
    min_lon: float
    min_lat: float
    max_lon: float
    max_lat: float
    cols: int
    rows: int
    trim_left: int
    trim_right: int
    trim_top: int
    trim_bottom: int

    @property
    def total_px(self) -> int:
        """Pixels in the padded request, halo included."""
        return self.cols * self.rows

    def core_slice(self) -> tuple[slice, slice]:
        """Index the core out of an array shaped like the padded request."""
        return (
            slice(self.trim_top, self.rows - self.trim_bottom),
            slice(self.trim_left, self.cols - self.trim_right),
        )

    def core_window(self, values: np.ndarray) -> RasterWindow:
        """Geographic window of the trimmed core of an array shaped like this tile.

        ``values`` may be the elevation itself or any derivative of it, so long
        as it has the padded shape - the core box is a property of the tile, not
        of the quantity.
        """
        if values.shape != (self.rows, self.cols):
            raise ValueError(
                f"array shape {values.shape} does not match tile {(self.rows, self.cols)}",
            )
        rs, cs = self.core_slice()
        lon_per_px = (self.max_lon - self.min_lon) / self.cols
        lat_per_px = (self.max_lat - self.min_lat) / self.rows
        return RasterWindow(
            values[rs, cs],
            self.min_lon + self.trim_left * lon_per_px,
            self.max_lat - (self.rows - self.trim_bottom) * lat_per_px,
            self.min_lon + (self.cols - self.trim_right) * lon_per_px,
            self.max_lat - self.trim_top * lat_per_px,
        )


@dataclass(frozen=True)
class DemPlan:
    """A tiling of a bbox, with the cost of executing it."""

    tiles: tuple[TileSpec, ...]
    target_px_m: float
    pixel_size_m: tuple[float, float]
    halo_px: int
    bbox: tuple[float, float, float, float]

    @property
    def total_px(self) -> int:
        """Pixels fetched across every tile, halo overlap included."""
        return sum(t.total_px for t in self.tiles)

    @property
    def download_mb(self) -> float:
        """Estimated download at 4 bytes per pixel (float32 TIFF)."""
        return self.total_px * _BYTES_PER_PX / 1e6

    def describe(self) -> str:
        """One-line summary for the log line that precedes a long fetch."""
        dx, dy = self.pixel_size_m
        return (
            f"{len(self.tiles)} tiles, {self.total_px / 1e6:.0f} Mpx at "
            f"{dx:.1f}x{dy:.1f} m, ~{self.download_mb:.0f} MB, halo {self.halo_px} px"
        )


def tile_plan(
    min_lon: float,
    min_lat: float,
    max_lon: float,
    max_lat: float,
    *,
    target_px_m: float,
    tile_px: int = DEFAULT_TILE_PX,
    halo_px: int = 16,
) -> DemPlan:
    """Tile a bbox into padded requests of at most ``tile_px`` per side.

    Tiles cover the bbox exactly: the core boxes abut without gap or overlap,
    and each request is grown by ``halo_px`` on every side that has a
    neighbour. The outermost sides of the domain get no halo - there is no
    neighbour to fetch - so the domain's own outer ring of pixels remains a
    one-sided estimate, which is unavoidable and small.
    """
    if target_px_m <= 0:
        raise ValueError(f"target_px_m must be positive, got {target_px_m}")
    if tile_px < 8 or tile_px > MAX_REQUEST_PX:
        raise ValueError(
            f"tile_px must be in [8, {MAX_REQUEST_PX}] (the ImageServer cap), got {tile_px}",
        )
    if max_lon <= min_lon or max_lat <= min_lat:
        raise ValueError(f"degenerate bbox: {(min_lon, min_lat, max_lon, max_lat)}")
    if halo_px < 0 or 2 * halo_px >= tile_px:
        raise ValueError(f"halo_px={halo_px} must be >= 0 and well under tile_px/2")

    mid = math.radians((min_lat + max_lat) / 2.0)
    m_per_deg_lon = 111320.0 * math.cos(mid)
    m_per_deg_lat = 110570.0
    # ONE degrees-per-pixel for both axes. A request whose bbox aspect ratio
    # disagrees with its pixel dimensions is silently expanded by the server
    # (see elevation.EXTENT_IS_EQUALISED_BY_THE_SERVER), and for a tiled read
    # that is fatal rather than merely wrong: each tile gets expanded by a
    # different amount, so the tiles no longer abut, pixels land in the wrong
    # H3 cells, and the per-cell mean elevation shifts by metres. Choosing one
    # deg_per_px makes every tile's ratio exact by construction.
    #
    # It is set from the LATITUDE scale, the larger metres-per-degree, so that
    # the delivered resolution is at least as fine as requested on both axes:
    # 10 m north and 7.5 m east at 41 N, never 13 m north.
    deg_per_px = target_px_m / m_per_deg_lat
    width_px = max(1, round((max_lon - min_lon) / deg_per_px))
    height_px = max(1, round((max_lat - min_lat) / deg_per_px))
    # Snap the box out to a whole number of pixels so the tiling is exact.
    max_lon = min_lon + width_px * deg_per_px
    min_lat = max_lat - height_px * deg_per_px

    lon_per_px = lat_per_px = deg_per_px
    n_cols = math.ceil(width_px / tile_px)
    n_rows = math.ceil(height_px / tile_px)

    tiles: list[TileSpec] = []
    for r in range(n_rows):
        for c in range(n_cols):
            j0, j1 = c * tile_px, min((c + 1) * tile_px, width_px)
            i0, i1 = r * tile_px, min((r + 1) * tile_px, height_px)
            left = min(halo_px, j0)
            right = min(halo_px, width_px - j1)
            top = min(halo_px, i0)
            bottom = min(halo_px, height_px - i1)
            tiles.append(
                TileSpec(
                    row=r, col=c,
                    min_lon=min_lon + (j0 - left) * lon_per_px,
                    max_lon=min_lon + (j1 + right) * lon_per_px,
                    # Row 0 is the NORTHERN edge, so a larger row index is
                    # further south: the latitude box runs downward from max_lat.
                    max_lat=max_lat - (i0 - top) * lat_per_px,
                    min_lat=max_lat - (i1 + bottom) * lat_per_px,
                    cols=(j1 - j0) + left + right,
                    rows=(i1 - i0) + top + bottom,
                    trim_left=left, trim_right=right,
                    trim_top=top, trim_bottom=bottom,
                ),
            )
    return DemPlan(
        tiles=tuple(tiles),
        target_px_m=target_px_m,
        pixel_size_m=(lon_per_px * m_per_deg_lon, lat_per_px * m_per_deg_lat),
        halo_px=halo_px,
        bbox=(min_lon, min_lat, max_lon, max_lat),
    )


def stream_tiles(
    plan: DemPlan,
    *,
    cache: SourceCache | None = None,
    url: str = DEP_EXPORT_URL,
    timeout_s: float = 240.0,
    max_download_mb: float = DEFAULT_MAX_DOWNLOAD_MB,
) -> Iterator[tuple[TileSpec, np.ndarray]]:
    """Fetch each tile in turn, yielding the padded elevation array.

    Yields rather than returns so a 23 GB plan never exists in memory: the
    caller reduces each tile and drops it.

    The cache key includes the tile's own box **and its pixel dimensions**.
    That is not incidental - keying a cached raster on the state code alone
    (as ``state_runner`` did) silently serves a 900x1000 file to a request for
    8000x8000, so a resolution upgrade appears to succeed and changes nothing.
    """
    if plan.download_mb > max_download_mb:
        raise ValueError(
            f"plan would download {plan.download_mb:.0f} MB "
            f"({len(plan.tiles)} requests at {plan.target_px_m:.1f} m); "
            f"the cap is {max_download_mb:.0f} MB. Raise max_download_mb to "
            f"accept it, or coarsen target_px_m / shrink the bbox.",
        )
    logger.info("dem: %s", plan.describe())
    for n, spec in enumerate(plan.tiles, start=1):
        path: Path | None = None
        if cache is not None:
            path = cache.path_for(
                "dem",
                {
                    "bbox": [spec.min_lon, spec.min_lat, spec.max_lon, spec.max_lat],
                    "size": [spec.cols, spec.rows],
                    "url": url,
                },
                "tif",
            )
        window = fetch_elevation_raster(
            spec.min_lon, spec.min_lat, spec.max_lon, spec.max_lat,
            size=(spec.cols, spec.rows), cache_path=path, url=url, timeout_s=timeout_s,
        )
        if window.values.shape != (spec.rows, spec.cols):
            raise RuntimeError(
                f"tile {spec.row},{spec.col}: asked for {(spec.rows, spec.cols)}, "
                f"got {window.values.shape}",
            )
        if n == 1 or n % 25 == 0 or n == len(plan.tiles):
            logger.info("  dem tile %d/%d", n, len(plan.tiles))
        yield spec, window.values


def assign_h3_row(
    lat: float,
    lons: np.ndarray,
    resolution: int,
    *,
    stride: int,
    codes: dict[str, int],
    order: list[str],
) -> np.ndarray:
    """H3 cell index per pixel along one raster row, as small integer codes.

    Exact, and much cheaper than one lookup per pixel. H3 cells are convex, so
    a straight segment whose two endpoints fall in the same cell lies entirely
    within that cell - which means the interior of a run can be filled without
    testing it. Only runs whose endpoints disagree are resolved pixel by pixel.

    Measured on a 2000 x 2000 tile at res 9: 11.8 % of pixels need a lookup at
    1 m (0.74 s/tile), rising to 100 % at 10 m where the stride collapses to 1
    and the method degrades gracefully to the naive scan.

    (The convexity argument is about geodesics, and a constant-latitude line is
    not one; over the tens of metres a stride spans, the difference is far
    below H3's own boundary precision.)
    """
    n = int(lons.size)
    out = np.empty(n, dtype=np.int32)
    if n == 0:
        return out
    stride = max(1, int(stride))
    anchors = np.arange(0, n, stride, dtype=np.int64)
    if anchors[-1] != n - 1:
        anchors = np.append(anchors, n - 1)

    def code_of(cell: str) -> int:
        got = codes.get(cell)
        if got is None:
            got = len(order)
            codes[cell] = got
            order.append(cell)
        return got

    a_cells = [h3.latlng_to_cell(lat, float(lons[a]), resolution) for a in anchors]
    a_codes = [code_of(c) for c in a_cells]
    if anchors.size == 1:
        out[:] = a_codes[0]
        return out
    for k in range(anchors.size - 1):
        a, b = int(anchors[k]), int(anchors[k + 1])
        if a_cells[k] == a_cells[k + 1]:
            out[a: b + 1] = a_codes[k]
        else:
            out[a] = a_codes[k]
            out[b] = a_codes[k + 1]
            for t in range(a + 1, b):
                out[t] = code_of(
                    h3.latlng_to_cell(lat, float(lons[t]), resolution),
                )
    return out


def _h3_codes(
    window: RasterWindow, resolution: int, *, px_m: float,
    codes: dict[str, int], order: list[str],
) -> np.ndarray:
    """H3 code per pixel for a whole window. See :func:`assign_h3_row`."""
    lat, lon = window.pixel_centres()
    edge = _H3_EDGE_M.get(resolution, 174.0)
    stride = max(1, int(0.1 * edge / max(px_m, 1e-6)))
    out = np.empty(window.shape, dtype=np.int32)
    for i in range(window.shape[0]):
        out[i] = assign_h3_row(
            float(lat[i]), lon, resolution, stride=stride, codes=codes, order=order,
        )
    return out


# --------------------------------------------------------------------------- #
# Pass 1: local surface form, tiled at full resolution
# --------------------------------------------------------------------------- #


@dataclass
class _Accumulator:
    """Streaming per-cell sums over an unknown, growing set of cells.

    Partial sums are added into one set of global arrays that grow as new cells
    appear, rather than kept per tile and concatenated at the end. With 1617
    tiles and 11 000 cells the per-tile route would hold ~2.8 GB of mostly-zero
    partials, which defeats the point of streaming the tiles in the first place.
    """

    names: tuple[str, ...]
    sums: dict[str, np.ndarray] = field(default_factory=dict)
    count: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    water: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    elev_min: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    elev_max: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    slope_max: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))

    def __post_init__(self) -> None:
        for name in self.names:
            self.sums[name] = np.zeros(0, dtype=np.float64)

    def _grow(self, size: int) -> None:
        if size <= self.count.size:
            return
        pad = size - self.count.size
        for name in self.names:
            self.sums[name] = np.concatenate([self.sums[name], np.zeros(pad)])
        self.count = np.concatenate([self.count, np.zeros(pad)])
        self.water = np.concatenate([self.water, np.zeros(pad)])
        self.elev_min = np.concatenate([self.elev_min, np.full(pad, np.inf)])
        self.elev_max = np.concatenate([self.elev_max, np.full(pad, -np.inf)])
        self.slope_max = np.concatenate([self.slope_max, np.full(pad, -np.inf)])

    def add(
        self,
        n_cells: int,
        codes: np.ndarray,
        values: dict[str, np.ndarray],
        *,
        water_codes: np.ndarray,
    ) -> None:
        self._grow(n_cells)
        size = self.count.size
        self.count += np.bincount(codes, minlength=size)[:size]
        if water_codes.size:
            self.water += np.bincount(water_codes, minlength=size)[:size]
        for name in self.names:
            self.sums[name] += np.bincount(
                codes, weights=values[name], minlength=size,
            )[:size]
        # Extremes need a grouped reduction rather than a weighted sum. pandas
        # does it in C on one frame; ``np.minimum.at`` is exact but an order of
        # magnitude slower on a four-million-pixel tile.
        grouped = pd.DataFrame(
            {
                "code": codes,
                "elev": values["elevation_m"],
                "slope": values["slope_deg"],
            },
        ).groupby("code", sort=False).agg(
            elev_min=("elev", "min"), elev_max=("elev", "max"),
            slope_max=("slope", "max"),
        )
        idx = grouped.index.to_numpy()
        # Fancy indexing returns a copy, so these must be read-modify-write
        # assignments. ``np.minimum(self.elev_min[idx], ..., out=self.elev_min[idx])``
        # looks equivalent and silently writes into a temporary.
        self.elev_min[idx] = np.minimum(self.elev_min[idx], grouped["elev_min"].to_numpy())
        self.elev_max[idx] = np.maximum(self.elev_max[idx], grouped["elev_max"].to_numpy())
        self.slope_max[idx] = np.maximum(self.slope_max[idx], grouped["slope_max"].to_numpy())


def _circular_mean_deg(mean_sin: np.ndarray, mean_cos: np.ndarray) -> np.ndarray:
    """Mean azimuth in degrees from mean unit-vector components, NaN if cancelled."""
    resultant = np.hypot(mean_sin, mean_cos)
    az = np.degrees(np.arctan2(mean_sin, mean_cos)) % 360.0
    return np.where(resultant > 1e-9, az, np.nan)


def cell_surface_form(
    min_lon: float,
    min_lat: float,
    max_lon: float,
    max_lat: float,
    *,
    resolution: int,
    target_px_m: float = 10.0,
    scales: SurfaceScales | None = None,
    cache: SourceCache | None = None,
    tile_px: int = DEFAULT_TILE_PX,
    max_download_mb: float = DEFAULT_MAX_DOWNLOAD_MB,
    url: str = DEP_EXPORT_URL,
) -> pd.DataFrame:
    """Per-H3-cell local surface form from a tiled high-resolution DEM.

    One row per cell containing at least one land pixel. All statistics are
    over **land pixels only**; ``water_pixels`` is reported alongside so a
    shoreline sliver is distinguishable from a fully-terrestrial cell.

    Columns, grouped by what they can explain that slope cannot:

    ``elevation_m``, ``elevation_min_m``, ``elevation_max_m``,
    ``elevation_range_m``, ``elevation_std_m``
        Position and internal relief. ``elevation_range_m`` is the within-cell
        spread, which at 1 m resolution is a real measurement of how much the
        cell mean is hiding.
    ``slope_deg``, ``slope_std_deg``, ``slope_max_deg``, ``slope_frac_gt_*``
        Steepness, its heterogeneity, and the fraction of the cell above each
        threshold. The fractions matter because a mean slope of 3 degrees can
        be a uniform 3-degree field or a flat field containing one 25-degree
        embankment, and those fail differently.
    ``aspect_deg``, ``aspect_consistency``, ``northness``, ``eastness``
        Direction, aggregated as a **vector** mean - averaging azimuths
        arithmetically would put the mean of 350 and 10 degrees at due south.
        ``aspect_consistency`` is the resultant length in [0, 1]: 1 means every
        pixel faces the same way, near 0 means the cell is a dome or a basin
        whose mean aspect is meaningless no matter how it is computed.
    ``profile_curvature``, ``plan_curvature``
        Flow acceleration and flow convergence. Positive plan curvature is a
        converging hollow.
    ``tri_m``, ``vrm``, ``roughness_m``
        Three different senses of rough: slope-inclusive (TRI), slope-free
        (VRM), and detrended RMS relief (roughness).
    ``tpi_<r>m``
        Near-field hillslope position at radius ``r``.
    ``heat_load_index``
        McCune & Keon solar loading, which folds slope, aspect and latitude
        into one monotone-in-heat number.
    ``pixel_size_m``
        The resolution every row above was measured at. Mandatory, not
        decorative: slope statistics are not comparable across resolutions, and
        a frame without this column cannot be safely joined to another.
    """
    scales = scales or SurfaceScales()
    # Two passes over tile_plan: the first only to learn the true pixel sizes
    # (which are not target_px_m, and differ between axes), the second to size
    # the halo from them. Sizing the halo from target_px_m instead would
    # under-fetch on the finer axis and reintroduce the seam.
    probe = tile_plan(
        min_lon, min_lat, max_lon, max_lat,
        target_px_m=target_px_m, tile_px=tile_px, halo_px=0,
    )
    probe_dx, probe_dy = probe.pixel_size_m
    halo = scales.halo_px(probe_dx, probe_dy, min_radius_m=1.5 * max(probe_dx, probe_dy))
    plan = tile_plan(
        min_lon, min_lat, max_lon, max_lat,
        target_px_m=target_px_m, tile_px=tile_px, halo_px=halo,
    )
    px_dx, px_dy = plan.pixel_size_m
    # A neighbourhood radius is a request in metres, but a box filter needs at
    # least 3 pixels on both axes to mean anything, so a coarse read cannot
    # honour a tight radius. Clamp rather than raise: asking for 30 m pixels is
    # a legitimate request and should not be rejected because a default radius
    # does not fit in it. The effective radii are stamped onto every row, next
    # to the pixel size, so a frame always carries the scale it was measured at.
    min_radius_m = 1.5 * max(px_dx, px_dy)
    tpi_radius_m = max(scales.tpi_radius_m, min_radius_m)
    roughness_radius_m = max(scales.roughness_radius_m, min_radius_m)
    if (tpi_radius_m, roughness_radius_m) != (
        scales.tpi_radius_m, scales.roughness_radius_m,
    ):
        logger.warning(
            "dem: %.1f x %.1f m pixels cannot represent the requested radii "
            "(tpi %.1f m, roughness %.1f m); using %.1f m and %.1f m",
            px_dx, px_dy, scales.tpi_radius_m, scales.roughness_radius_m,
            tpi_radius_m, roughness_radius_m,
        )
    # The column keeps the REQUESTED radius in its name so that frames read at
    # different resolutions still join; the effective radius lives in a column.
    tpi_col = f"tpi_{scales.tpi_radius_m:g}m"
    steep_cols = {t: f"slope_frac_gt_{t:g}" for t in scales.steep_thresholds_deg}

    names = (
        "elevation_m", "elevation_sq", "slope_deg", "slope_sq",
        "northness", "eastness", "aspect_sin", "aspect_cos", "aspect_defined",
        "profile_curvature", "plan_curvature", "total_curvature",
        "tri_m", "vrm", "roughness_m", tpi_col, "heat_load_index",
        *steep_cols.values(),
    )
    acc = _Accumulator(names=names)
    codes: dict[str, int] = {}
    order: list[str] = []

    for spec, padded in stream_tiles(
        plan, cache=cache, url=url, max_download_mb=max_download_mb,
    ):
        padded_window = RasterWindow(
            padded, spec.min_lon, spec.min_lat, spec.max_lon, spec.max_lat,
        )
        land = land_mask(padded_window)
        if not land.any():
            continue
        # Derivatives run on the PADDED tile over a nearest-land fill, then get
        # trimmed. Both halves matter: the halo keeps a tile seam from reading
        # as a scarp, and the fill keeps the shoreline from reading as one.
        filled = _fill_to_nearest_land(padded, land)
        deriv = rk.surface_derivatives(filled, px_dx, px_dy)
        tri = rk.terrain_ruggedness_index(filled)
        vrm = rk.vector_ruggedness_measure(
            deriv.slope_deg, deriv.aspect_deg, window=scales.vrm_window_px,
        )
        rough = rk.residual_roughness(
            filled, radius_m=roughness_radius_m, dx=px_dx, dy=px_dy,
        )
        tpi = rk.topographic_position_index(
            filled, radius_m=tpi_radius_m, dx=px_dx, dy=px_dy,
        )
        lat_pad, _ = padded_window.pixel_centres()
        lat_grid = np.repeat(lat_pad[:, None], padded.shape[1], axis=1)
        hli = rk.heat_load_index(deriv.slope_deg, deriv.aspect_deg, lat_grid)

        rs, cs = spec.core_slice()
        core_land = land[rs, cs]
        if not core_land.any():
            continue
        core_window = spec.core_window(padded)
        cell_codes = _h3_codes(
            core_window, resolution, px_m=px_dx, codes=codes, order=order,
        )
        sel = core_land
        flat_codes = cell_codes[sel].astype(np.int64)
        water_codes = cell_codes[~sel].astype(np.int64)

        def take(arr: np.ndarray, rs=rs, cs=cs, sel=sel) -> np.ndarray:
            # Slices bound as defaults, not captured: correct today because
            # every call happens inside this iteration, but this keeps it
            # correct if the closure is ever deferred or collected per tile.
            return arr[rs, cs][sel].astype(np.float64)

        slope = take(deriv.slope_deg)
        aspect = take(deriv.aspect_deg)
        defined = np.isfinite(aspect)
        elev = take(padded)
        values = {
            "elevation_m": elev,
            "elevation_sq": elev * elev,
            "slope_deg": slope,
            "slope_sq": slope * slope,
            "northness": take(deriv.northness),
            "eastness": take(deriv.eastness),
            # Unit vectors for the circular mean: unweighted, so a cell's mean
            # aspect is the direction its pixels face rather than the direction
            # its steepest pixels face. (northness/eastness carry the
            # slope-weighted version.)
            "aspect_sin": np.where(defined, np.sin(np.deg2rad(aspect)), 0.0),
            "aspect_cos": np.where(defined, np.cos(np.deg2rad(aspect)), 0.0),
            "aspect_defined": defined.astype(np.float64),
            "profile_curvature": take(deriv.profile_curvature),
            "plan_curvature": take(deriv.plan_curvature),
            "total_curvature": take(deriv.total_curvature),
            "tri_m": take(tri),
            "vrm": take(vrm),
            "roughness_m": take(rough),
            tpi_col: take(tpi),
            "heat_load_index": take(hli),
        }
        for threshold, col in steep_cols.items():
            values[col] = (slope > threshold).astype(np.float64)
        acc.add(len(order), flat_codes, values, water_codes=water_codes)

    if not order:
        return pd.DataFrame()

    n = acc.count
    keep = n > 0
    out = pd.DataFrame({"h3_index": np.asarray(order)[keep]})
    mean = {name: acc.sums[name][keep] / n[keep] for name in names}

    out["elevation_m"] = mean["elevation_m"]
    out["elevation_min_m"] = acc.elev_min[keep]
    out["elevation_max_m"] = acc.elev_max[keep]
    out["elevation_range_m"] = acc.elev_max[keep] - acc.elev_min[keep]
    out["elevation_std_m"] = _std_from_moments(mean["elevation_sq"], mean["elevation_m"])
    out["slope_deg"] = mean["slope_deg"]
    out["slope_std_deg"] = _std_from_moments(mean["slope_sq"], mean["slope_deg"])
    out["slope_max_deg"] = acc.slope_max[keep]
    for col in steep_cols.values():
        out[col] = mean[col]

    defined_frac = mean["aspect_defined"]
    # Renormalise the circular mean by the number of pixels that HAD an aspect.
    # Dividing by the full pixel count instead would read a cell that is half
    # flat as having a weak, ambiguous aspect when the sloped half agrees
    # perfectly - conflating "no direction" with "no consensus".
    safe = np.where(defined_frac > 0, defined_frac, 1.0)
    mean_sin = mean["aspect_sin"] / safe
    mean_cos = mean["aspect_cos"] / safe
    out["aspect_deg"] = _circular_mean_deg(mean_sin, mean_cos)
    out["aspect_consistency"] = np.where(
        defined_frac > 0, np.hypot(mean_sin, mean_cos), np.nan,
    )
    out["aspect_defined_frac"] = defined_frac
    out["northness"] = mean["northness"]
    out["eastness"] = mean["eastness"]
    for col in (
        "profile_curvature", "plan_curvature", "total_curvature",
        "tri_m", "vrm", "roughness_m", tpi_col, "heat_load_index",
    ):
        out[col] = mean[col]
    out["land_pixels"] = n[keep]
    out["water_pixels"] = acc.water[keep]
    out["pixel_size_m"] = float(np.hypot(px_dx, px_dy) / math.sqrt(2.0))
    out["pixel_size_east_m"] = px_dx
    out["pixel_size_north_m"] = px_dy
    out["tpi_radius_m"] = tpi_radius_m
    out["roughness_radius_m"] = roughness_radius_m
    return out.sort_values("h3_index").reset_index(drop=True)


def _std_from_moments(mean_sq: np.ndarray, mean: np.ndarray) -> np.ndarray:
    """Population std from the first two moments, clamped at zero.

    ``E[x^2] - E[x]^2`` is algebraically non-negative but not numerically: on a
    cell whose pixels are all 43.871 m, catastrophic cancellation lands it at
    -1e-11 and the square root becomes NaN. The clamp is the whole reason this
    helper exists rather than an inline expression.
    """
    return np.sqrt(np.maximum(mean_sq - mean * mean, 0.0))


# --------------------------------------------------------------------------- #
# Pass 2: flow and far-field shelter, domain-wide
# --------------------------------------------------------------------------- #


def cell_flow_and_shelter(
    min_lon: float,
    min_lat: float,
    max_lon: float,
    max_lat: float,
    *,
    resolution: int,
    scales: FlowScales | None = None,
    cache: SourceCache | None = None,
    url: str = DEP_EXPORT_URL,
) -> pd.DataFrame:
    """Per-H3-cell routed hydrology and far-field shelter, domain-wide.

    Deliberately **not** tiled and deliberately coarser than
    :func:`cell_surface_form`. Flow accumulation at a pixel is a function of
    every pixel that drains to it, and a 2 km horizon search needs 2 km of
    terrain in the same array; both cross tile boundaries by nature, so both
    are computed once on a single raster covering the whole domain. The price
    is resolution - ``FlowScales.pixel_size_m`` defaults to 30 m so that the
    domain fits one request - and the price is worth paying, because a per-tile
    flow map is not a coarse answer but a wrong one, discontinuous at every
    seam.

    The request is padded by ``FlowScales.edge_pad_deg`` beyond the bbox so
    that cells near the edge are sheltered by terrain that really exists, and
    so that a basin straddling the boundary routes correctly. The padding is
    cropped before aggregation.

    Columns:

    ``flow_accumulation``
        Upslope contributing cells, cell-mean. Routed D8 over a
        depression-filled surface, not inferred from local relief.
    ``flow_accumulation_max``
        The largest value in the cell - the channel, where the mean is diluted
        by the hillslope around it.
    ``twi``, ``spi``
        Wetness ``ln(a/tan b)`` and stream power ``ln(a*tan b)``, on the routed
        area in metres.
    ``hand_m``
        Height above the nearest modelled channel. Near-zero on a floodplain
        at any elevation.
    ``tpi_<r>m``
        Hillslope position at radii a tiled pass cannot reach.
    ``sky_view_factor``
        Fraction of hemisphere visible - radiative confinement, for frost and
        cold-pool questions.
    ``shelter_sx_deg``
        Winstral upwind horizon angle for the prevailing wind. Positive is
        sheltered, negative is exposed above the upwind terrain.
    ``flow_pixel_size_m``
        Resolution of this group, which is NOT the resolution of
        :func:`cell_surface_form`. The two are stamped separately because they
        are different measurements of different things.
    """
    scales = scales or FlowScales()
    pad = scales.edge_pad_deg
    box = (min_lon - pad, min_lat - pad, max_lon + pad, max_lat + pad)
    # Square in degrees, for the reason given in tile_plan: a mismatched aspect
    # ratio is expanded by the server without error, and a flow raster
    # georeferenced 200 km from its terrain routes water through the wrong
    # basins entirely.
    deg_per_px = scales.pixel_size_m / 110570.0
    cols = max(2, round((box[2] - box[0]) / deg_per_px))
    rows = max(2, round((box[3] - box[1]) / deg_per_px))
    box = (box[0], box[3] - rows * deg_per_px, box[0] + cols * deg_per_px, box[3])
    if cols * rows > MAX_DOMAIN_PX:
        raise ValueError(
            f"a domain-wide hydrology raster at {scales.pixel_size_m:g} m would be "
            f"{cols}x{rows} = {cols * rows / 1e6:.0f} Mpx, past the "
            f"{MAX_DOMAIN_PX / 1e6:.0f} Mpx working limit. Flow routing cannot be "
            "tiled - a per-tile flow map is discontinuous at every seam, not merely "
            "coarse - so coarsen FlowScales.pixel_size_m or split the domain along a "
            "drainage divide.",
        )

    # The DOWNLOAD is tiled; the COMPUTATION is not. Those are different
    # constraints and conflating them is what makes this function look
    # contradictory: the service refuses a single request above roughly 32 MB
    # of response (see elevation.PRACTICAL_RESPONSE_LIMIT_MB, which a 30 m
    # statewide raster exceeds), so the elevations arrive in pieces and are
    # stitched into one array before a single routing pass runs over the whole
    # domain. Halo is zero here because stitching raw elevations needs no
    # overlap - the halo exists for derivatives, which are taken afterwards on
    # the assembled raster.
    fetch_plan = tile_plan(
        *box, target_px_m=scales.pixel_size_m, tile_px=DEFAULT_TILE_PX, halo_px=0,
    )
    box = fetch_plan.bbox
    planned_cols = sum(t.cols for t in fetch_plan.tiles if t.row == 0)
    planned_rows = sum(t.rows for t in fetch_plan.tiles if t.col == 0)
    if (planned_rows, planned_cols) != (rows, cols):
        raise RuntimeError(
            f"hydrology raster is {rows}x{cols} but the tiling covers "
            f"{planned_rows}x{planned_cols}; the two pixel-size derivations "
            "have diverged",
        )
    mosaic = np.full((rows, cols), np.nan, dtype=np.float64)
    lon_per_px = (box[2] - box[0]) / cols
    lat_per_px = (box[3] - box[1]) / rows
    for spec, padded in stream_tiles(
        fetch_plan, cache=cache, url=url, timeout_s=600.0,
        max_download_mb=max(2048.0, fetch_plan.download_mb * 1.1),
    ):
        i0 = round((box[3] - spec.max_lat) / lat_per_px)
        j0 = round((spec.min_lon - box[0]) / lon_per_px)
        mosaic[i0: i0 + spec.rows, j0: j0 + spec.cols] = padded
    if np.isnan(mosaic).any():
        raise RuntimeError(
            f"the hydrology mosaic has {int(np.isnan(mosaic).sum())} unfilled pixels; "
            "the tiling did not cover the domain",
        )
    window = RasterWindow(mosaic, *box)
    dx, dy = window.pixel_size_m()
    logger.info(
        "dem flow: %dx%d at %.1fx%.1f m over %s, from %d tiles",
        rows, cols, dx, dy, tuple(round(v, 4) for v in box), len(fetch_plan.tiles),
    )

    land = land_mask(window)
    if not land.any():
        return pd.DataFrame()
    filled_dem = _fill_to_nearest_land(window.values, land)

    hydro = rk.fill_depressions(filled_dem, valid=land)
    receiver = rk.d8_receivers(hydro, dx=dx, dy=dy, valid=land)
    fa = rk.d8_flow_accumulation(receiver)
    slope = rk.slope_degrees(*rk.horn_gradients(hydro, dx, dy))
    twi = rk.topographic_wetness_index(
        fa, slope, cell_area_m2=dx * dy, cell_width_m=dx,
    )
    spi = rk.stream_power_index(
        fa, slope, cell_area_m2=dx * dy, cell_width_m=dx,
    )
    hand = rk.height_above_nearest_drainage(
        hydro, receiver, fa,
        drainage_threshold_cells=scales.drainage_threshold_cells, valid=land,
    )
    svf = rk.sky_view_factor(
        filled_dem, dx=dx, dy=dy,
        max_distance_m=scales.horizon_distance_m,
        n_directions=scales.horizon_directions,
        n_steps=scales.horizon_steps,
    )
    sx = rk.topographic_shelter_sx(
        filled_dem, dx=dx, dy=dy,
        wind_direction_deg=scales.prevailing_wind_direction_deg,
        max_distance_m=scales.horizon_distance_m,
        n_steps=scales.horizon_steps,
    )
    tpi = {
        f"tpi_{r:g}m": rk.topographic_position_index(filled_dem, radius_m=r, dx=dx, dy=dy)
        for r in scales.tpi_radii_m
    }

    # Crop the padding. Routing and horizons needed it; aggregation must not
    # see it, or cells outside the domain appear in the output.
    lat, lon = window.pixel_centres()
    keep_rows = np.flatnonzero((lat >= min_lat) & (lat <= max_lat))
    keep_cols = np.flatnonzero((lon >= min_lon) & (lon <= max_lon))
    if keep_rows.size == 0 or keep_cols.size == 0:
        return pd.DataFrame()
    rs = slice(int(keep_rows[0]), int(keep_rows[-1]) + 1)
    cs = slice(int(keep_cols[0]), int(keep_cols[-1]) + 1)

    core = RasterWindow(
        window.values[rs, cs],
        float(lon[cs.start] - (lon[1] - lon[0]) / 2.0),
        float(lat[cs.stop - 1] - (lat[0] - lat[1]) / 2.0),
        float(lon[cs.stop - 1] + (lon[1] - lon[0]) / 2.0),
        float(lat[rs.start] + (lat[0] - lat[1]) / 2.0),
    )
    codes: dict[str, int] = {}
    order: list[str] = []
    cell_codes = _h3_codes(core, resolution, px_m=dx, codes=codes, order=order)
    sel = land[rs, cs]
    if not sel.any():
        return pd.DataFrame()
    flat_codes = cell_codes[sel].astype(np.int64)

    columns: dict[str, np.ndarray] = {
        "flow_accumulation": fa[rs, cs][sel],
        "twi": twi[rs, cs][sel],
        "spi": spi[rs, cs][sel],
        "hand_m": hand[rs, cs][sel],
        "sky_view_factor": svf[rs, cs][sel],
        "shelter_sx_deg": sx[rs, cs][sel],
        **{name: arr[rs, cs][sel] for name, arr in tpi.items()},
    }
    frame = pd.DataFrame({"code": flat_codes, **columns})
    agg = frame.groupby("code", sort=True).mean()
    fa_max = frame.groupby("code", sort=True)["flow_accumulation"].max()
    out = agg.reset_index()
    out.insert(0, "h3_index", np.asarray(order)[out["code"].to_numpy()])
    out["flow_accumulation_max"] = fa_max.to_numpy()
    out["flow_pixels"] = frame.groupby("code", sort=True).size().to_numpy()
    out = out.drop(columns=["code"])
    out["flow_pixel_size_m"] = float(np.hypot(dx, dy) / math.sqrt(2.0))
    return out.sort_values("h3_index").reset_index(drop=True)


def cell_terrain(
    min_lon: float,
    min_lat: float,
    max_lon: float,
    max_lat: float,
    *,
    resolution: int,
    target_px_m: float = 10.0,
    surface_scales: SurfaceScales | None = None,
    flow_scales: FlowScales | None = None,
    cache: SourceCache | None = None,
    max_download_mb: float = DEFAULT_MAX_DOWNLOAD_MB,
    include_flow: bool = True,
    url: str = DEP_EXPORT_URL,
) -> pd.DataFrame:
    """Both passes, joined on ``h3_index``: the full terrain parameter set.

    An outer join, not an inner one. The two passes disagree about which cells
    exist, and the disagreement is informative rather than an error: the 30 m
    hydrology raster misses slivers of land that the 1 m pass resolves, and its
    coarser land mask can admit a cell the fine pass calls all water. Dropping
    either side would silently shrink the domain, so cells present in only one
    pass keep NaN for the other pass's columns - which is the truth about them.
    """
    form = cell_surface_form(
        min_lon, min_lat, max_lon, max_lat,
        resolution=resolution, target_px_m=target_px_m, scales=surface_scales,
        cache=cache, max_download_mb=max_download_mb, url=url,
    )
    if not include_flow:
        return form
    flow = cell_flow_and_shelter(
        min_lon, min_lat, max_lon, max_lat,
        resolution=resolution, scales=flow_scales, cache=cache, url=url,
    )
    if form.empty:
        return flow
    if flow.empty:
        return form
    merged = form.merge(flow, on="h3_index", how="outer")
    only_form = int(merged["flow_pixels"].isna().sum())
    only_flow = int(merged["land_pixels"].isna().sum())
    if only_form or only_flow:
        logger.info(
            "  terrain: %d cells seen only by the %.0f m pass, %d only by the %.0f m pass",
            only_form, form["pixel_size_m"].iloc[0] if len(form) else float("nan"),
            only_flow, flow["flow_pixel_size_m"].iloc[0] if len(flow) else float("nan"),
        )
    return merged.sort_values("h3_index").reset_index(drop=True)


def coastal_slope_bias(window: RasterWindow) -> dict[str, float]:
    """Measure what filling water with the global mean does to coastal slope.

    ``elevation.slope_degrees`` fills non-land pixels with the raster's mean
    land elevation before differencing. Wherever that mean differs from the
    local ground - which on a coast is everywhere - the shoreline becomes a
    step, and the step is differenced as slope.

    Returns the mean land slope under both fills and the inflation factor for
    the shoreline pixels specifically, so the size of the effect is a measured
    number rather than an assertion.
    """
    land = land_mask(window)
    if not land.any() or land.all():
        return {"shoreline_pixels": 0.0}
    dx, dy = window.pixel_size_m()
    constant = np.where(land, window.values, float(np.nanmean(window.values[land])))
    nearest = _fill_to_nearest_land(window.values, land)
    slope_const = rk.slope_degrees(*rk.horn_gradients(constant, dx, dy))
    slope_near = rk.slope_degrees(*rk.horn_gradients(nearest, dx, dy))
    shore = land & ndimage.binary_dilation(~land, structure=np.ones((3, 3), bool))
    return {
        "shoreline_pixels": float(shore.sum()),
        "land_pixels": float(land.sum()),
        "mean_slope_constant_fill": float(slope_const[land].mean()),
        "mean_slope_nearest_fill": float(slope_near[land].mean()),
        "shoreline_slope_constant_fill": float(slope_const[shore].mean()),
        "shoreline_slope_nearest_fill": float(slope_near[shore].mean()),
    }
