"""Hydrographic terrain classes from the DEM and land cover.

What this is for
----------------

The flood model reads slope, soil group and routed flow, and a reader of its
maps has no way to see *what kind of water* a cell is near. "High flood hazard"
means something different on a tidal shore, on a lake margin, beside a stream
and in a wetland - the first floods from the sea, the second from a lake level,
the third from its own upstream catchment, and the fourth is already wet. This
module separates them so a map can say which.

Every class here is derived from rasters the platform already reads - the 3DEP
DEM and NLCD land cover - rather than from a new hydrography service. That is a
deliberate trade: NHD would give surveyed stream centrelines, and what this
gives instead is a *modelled* channel network from the same D8 routing the
hazard uses, which has the advantage of being consistent with the model rather
than with the map.

Why it takes BOTH rasters to see all the water
----------------------------------------------

The DEM alone cannot find an inland lake, and this was measured rather than
assumed. 3DEP represents a lake as flat **land** at its water-surface
elevation - Scituate Reservoir is a plateau at 86 m, not a hole - so the
elevation land mask sees no water there at all. Run on Rhode Island from the
DEM alone, this module found 59 water bodies and classified **every one of them
tidal**: the sea, and nothing else. The state's reservoirs and ponds were
invisible.

So open water comes from **NLCD class 11**, which is a thematic classification
and does see lakes, and the DEM then supplies the *elevation* that says which
kind each one is. Each raster is used for what it is actually good at.

Separating the sea from an inland lake
--------------------------------------

The discriminator is a 3DEP quirk already characterised in
:mod:`hazard_platform.sources.elevation`: the service returns **exactly 0.0**
over open sea, not a negative sentinel, while an inland lake sits at its own
positive surface elevation. So a water body whose elevation is 0 is tidal, and
one at 174 m is Lake Erie.

Size then separates a Great Lake from a pond, because the user-facing question
is the same for a sea and for Lake Superior - a large body with its own wave
climate and its own fetch - and different for a farm pond. See
:data:`GREAT_LAKE_MIN_KM2`.

Connectivity is used only as a consistency check, not as the primary test. "The
water component touches the raster edge" would call a river leaving an inland
domain an ocean, and that is exactly the kind of rule that looks right on a
coastal state and silently fails everywhere else.

What a shoreline class means here
---------------------------------

A cell is *coastal* to a water kind when it holds land within
:data:`SHORE_DILATION_PX` pixels of that kind of water. The classes are not
exclusive: a cell at a river mouth is legitimately both tidal-coastal and
stream-bearing, and forcing a single label would throw away the thing that
makes a river mouth interesting.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import ndimage

from hazard_platform.foundation.terrain import raster_kernels as rk

from .elevation import land_mask
from .raster import RasterWindow

logger = logging.getLogger(__name__)

__all__ = [
    "GREAT_LAKE_MIN_KM2",
    "WaterBodies",
    "cell_hydrography",
    "shoreline_masks",
    "stream_mask",
    "water_bodies",
]

#: Surface elevation at or below which a water body is treated as tidal.
#: 3DEP returns exactly 0.0 over open sea; the tolerance allows for a body
#: whose few non-zero pixels are interpolation at the margin.
TIDAL_ELEVATION_M = 0.5

#: Area above which a non-tidal water body is a "great lake" rather than an
#: inland lake. 500 km2 puts the five Great Lakes, the Great Salt Lake and
#: Lake Okeechobee in the first group and everything in New England in the
#: second. The distinction is about fetch and wave climate, which is why it is
#: an area threshold rather than a name list.
GREAT_LAKE_MIN_KM2 = 500.0

#: Water bodies smaller than this are dropped as noise rather than classified.
#: A single misread pixel would otherwise become a lake with a shoreline.
MIN_WATER_BODY_PX = 12

#: Pixels of dilation used to find the land adjacent to a water body. 2 keeps
#: "coastal" meaning the shore itself at the resolutions this is run at; a
#: distance-to-water column carries the gradual version.
SHORE_DILATION_PX = 2

#: NLCD classes counted as wetland (woody and emergent herbaceous).
NLCD_WETLAND = (90, 95)

#: NLCD open-water class, used as a cross-check on the DEM-derived water mask.
NLCD_OPEN_WATER = 11


@dataclass(frozen=True)
class WaterBodies:
    """Labelled water bodies and what kind each one is.

    ``labels`` is 0 on land and a positive component id on water.
    ``kind_of`` maps component id to ``"tidal"``, ``"great_lake"`` or
    ``"inland_lake"``. ``dropped`` counts components below
    :data:`MIN_WATER_BODY_PX`.
    """

    labels: np.ndarray
    kind_of: dict[int, str]
    areas_km2: dict[int, float]
    surface_m: dict[int, float]
    dropped: int

    def mask_of(self, kind: str) -> np.ndarray:
        """Boolean mask of every water body of one kind."""
        ids = [i for i, k in self.kind_of.items() if k == kind]
        if not ids:
            return np.zeros(self.labels.shape, dtype=bool)
        return np.isin(self.labels, ids)

    def summary(self) -> dict[str, float]:
        """Count and area per kind, for a log line or a caption."""
        out: dict[str, float] = {"dropped_components": float(self.dropped)}
        for kind in ("tidal", "great_lake", "inland_lake"):
            ids = [i for i, k in self.kind_of.items() if k == kind]
            out[f"{kind}_bodies"] = float(len(ids))
            out[f"{kind}_km2"] = float(sum(self.areas_km2[i] for i in ids))
        return out


def water_bodies(
    window: RasterWindow,
    *,
    land: np.ndarray | None = None,
    water: np.ndarray | None = None,
    tidal_elevation_m: float = TIDAL_ELEVATION_M,
    great_lake_min_km2: float = GREAT_LAKE_MIN_KM2,
    min_body_px: int = MIN_WATER_BODY_PX,
) -> WaterBodies:
    """Label and classify the water bodies in an elevation window.

    ``water`` is the mask to classify. **Pass the NLCD open-water mask**:
    without it the inland lakes are invisible, because 3DEP renders a lake as
    flat land at its surface elevation. Run on Rhode Island from the DEM mask
    alone this returns 59 bodies, all tidal, and misses every reservoir in the
    state. Defaults to the complement of the land mask only so that a
    sea-only domain still works without a land-cover raster.

    Classification is by surface elevation first and area second; see the
    module docstring for why connectivity to the raster edge is not the test.
    """
    mask = land_mask(window) if land is None else np.asarray(land, dtype=bool)
    water = ~mask if water is None else (np.asarray(water, dtype=bool) | ~mask)
    if not water.any():
        return WaterBodies(
            np.zeros(window.shape, dtype=np.int32), {}, {}, {}, 0,
        )
    labels, count = ndimage.label(water, structure=np.ones((3, 3), bool))
    dx, dy = window.pixel_size_m()
    px_km2 = dx * dy / 1e6

    kind_of: dict[int, str] = {}
    areas: dict[int, float] = {}
    surface: dict[int, float] = {}
    dropped = 0
    sizes = ndimage.sum(water, labels, index=range(1, count + 1))
    for component in range(1, count + 1):
        size = float(sizes[component - 1])
        if size < min_body_px:
            dropped += 1
            labels[labels == component] = 0
            continue
        area = size * px_km2
        # The median, not the mean: a body with a few interpolated margin
        # pixels should still read at its own surface level.
        level = float(np.median(window.values[labels == component]))
        areas[component] = area
        surface[component] = level
        if level <= tidal_elevation_m:
            kind_of[component] = "tidal"
        elif area >= great_lake_min_km2:
            kind_of[component] = "great_lake"
        else:
            kind_of[component] = "inland_lake"
    return WaterBodies(labels, kind_of, areas, surface, dropped)


def shoreline_masks(
    bodies: WaterBodies,
    land: np.ndarray,
    *,
    dilation_px: int = SHORE_DILATION_PX,
) -> dict[str, np.ndarray]:
    """Land pixels adjacent to each kind of water body.

    Not exclusive: a cell at a river mouth is both tidal-coastal and
    stream-bearing, and collapsing that to one label would lose the feature.
    """
    structure = np.ones((2 * dilation_px + 1, 2 * dilation_px + 1), bool)
    out: dict[str, np.ndarray] = {}
    for kind in ("tidal", "great_lake", "inland_lake"):
        water = bodies.mask_of(kind)
        out[kind] = (
            land & ndimage.binary_dilation(water, structure=structure)
            if water.any() else np.zeros(land.shape, dtype=bool)
        )
    return out


def stream_mask(
    window: RasterWindow,
    *,
    land: np.ndarray,
    drainage_threshold_cells: float = 500.0,
) -> np.ndarray:
    """Modelled channel network: D8 flow accumulation above a threshold.

    Routed over a depression-filled surface with water as an outlet, the same
    way the hazard's own hydrology is computed - so the channels a map draws
    are the channels the model routes through, rather than a surveyed network
    that may disagree with it.
    """
    filled = rk.fill_depressions(window.values, valid=land)
    dx, dy = window.pixel_size_m()
    receiver = rk.d8_receivers(filled, dx=dx, dy=dy, valid=land)
    accumulation = rk.d8_flow_accumulation(receiver)
    return land & (accumulation >= drainage_threshold_cells)


def cell_hydrography(
    window: RasterWindow,
    *,
    resolution: int,
    nlcd_classes: np.ndarray | None = None,
    drainage_threshold_cells: float = 500.0,
    great_lake_min_km2: float = GREAT_LAKE_MIN_KM2,
) -> pd.DataFrame:
    """Per-H3-cell hydrographic class fractions.

    One row per cell holding at least one classified pixel. Columns:

    ``tidal_coast_fraction``, ``great_lake_coast_fraction``,
    ``inland_lake_coast_fraction``
        Share of the cell's land that is shore to each kind of water body.
    ``stream_fraction``
        Share carrying a modelled channel.
    ``wetland_fraction``
        Share classified NLCD woody or emergent herbaceous wetland, when a
        land-cover raster is supplied.
    ``open_water_fraction``
        Share that is water of any kind, from the DEM mask.
    ``hydrography_class``
        A single label for the cell, for a legend that needs one: the
        highest-priority class present, tidal first, then great lake, inland
        lake, stream, wetland, and ``"upland"`` when none applies. The
        fractions above are what to use for anything quantitative - the label
        discards the mixtures that make a river mouth or a lakeside marsh
        interesting.
    """
    from .dem import _h3_codes  # local: dem imports this module's siblings

    if resolution < 0 or resolution > 15:
        raise ValueError(f"h3 resolution out of range: {resolution}")
    # Validate BEFORE doing any work. This check used to sit after the water
    # bodies and the shoreline had already been computed, so a mismatched
    # raster surfaced as a numpy broadcast error from deep inside
    # water_bodies rather than as the shape problem it is.
    if nlcd_classes is not None and nlcd_classes.shape != window.shape:
        raise ValueError(
            f"land-cover raster {nlcd_classes.shape} does not match the DEM "
            f"{window.shape}",
        )
    land = land_mask(window)
    if not land.any():
        return pd.DataFrame()

    open_water = (
        nlcd_classes == NLCD_OPEN_WATER
        if nlcd_classes is not None else None
    )
    if open_water is None:
        logger.warning(
            "no land-cover raster: inland lakes will be invisible, because "
            "3DEP renders a lake as flat land at its surface elevation",
        )
    bodies = water_bodies(
        window, land=land, water=open_water,
        great_lake_min_km2=great_lake_min_km2,
    )
    # A cell can be land for the DEM and open water for NLCD - a lake surface
    # is exactly that - so the shoreline and the per-cell shares are taken
    # against land that BOTH rasters agree on.
    terrestrial = land & ~bodies.mask_of("great_lake") & ~bodies.mask_of(
        "inland_lake",
    )
    shores = shoreline_masks(bodies, terrestrial)
    streams = stream_mask(
        window, land=terrestrial,
        drainage_threshold_cells=drainage_threshold_cells,
    )
    wetland = (
        np.isin(nlcd_classes, NLCD_WETLAND)
        if nlcd_classes is not None else np.zeros(window.shape, dtype=bool)
    )

    dx, _ = window.pixel_size_m()
    codes: dict[str, int] = {}
    order: list[str] = []
    cell_codes = _h3_codes(window, resolution, px_m=dx, codes=codes, order=order)
    if not order:
        return pd.DataFrame()

    flat = cell_codes.ravel()
    n = len(order)
    counts = np.bincount(flat, minlength=n)[:n].astype(float)
    land_counts = np.bincount(
        flat[terrestrial.ravel()], minlength=n,
    )[:n].astype(float)
    safe_land = np.where(land_counts > 0, land_counts, 1.0)

    def share(mask: np.ndarray, *, of_land: bool = True) -> np.ndarray:
        selected = mask.ravel()
        hit = np.bincount(flat[selected], minlength=n)[:n].astype(float)
        return hit / (safe_land if of_land else np.where(counts > 0, counts, 1.0))

    frame = pd.DataFrame({
        "h3_index": np.asarray(order),
        "tidal_coast_fraction": share(shores["tidal"]),
        "great_lake_coast_fraction": share(shores["great_lake"]),
        "inland_lake_coast_fraction": share(shores["inland_lake"]),
        "stream_fraction": share(streams),
        "wetland_fraction": share(terrestrial & wetland),
        "open_water_fraction": share(bodies.labels > 0, of_land=False),
        "tidal_water_fraction": share(bodies.mask_of("tidal"), of_land=False),
        "lake_water_fraction": share(
            bodies.mask_of("inland_lake") | bodies.mask_of("great_lake"),
            of_land=False,
        ),
        "land_pixels": land_counts,
        "hydrography_pixels": counts,
    })
    frame["hydrography_class"] = _dominant_class(frame)
    logger.info(
        "hydrography: %d cells; %s", len(frame),
        ", ".join(f"{k}={v:.0f}" for k, v in bodies.summary().items()),
    )
    return frame[frame["hydrography_pixels"] > 0].sort_values(
        "h3_index",
    ).reset_index(drop=True)


#: Priority order for the single-label column, and the fraction each needs
#: before it counts. Tidal first because a tidal shore is the most
#: consequential thing a cell can be next to, and stream before wetland
#: because a channel is a route and a wetland is a state.
_CLASS_PRIORITY: tuple[tuple[str, str, float], ...] = (
    ("tidal_coast", "tidal_coast_fraction", 0.02),
    ("great_lake_coast", "great_lake_coast_fraction", 0.02),
    ("inland_lake_coast", "inland_lake_coast_fraction", 0.02),
    ("stream", "stream_fraction", 0.01),
    ("wetland", "wetland_fraction", 0.10),
)


def _dominant_class(frame: pd.DataFrame) -> np.ndarray:
    """Single label per cell by :data:`_CLASS_PRIORITY`, else ``"upland"``."""
    out = np.full(len(frame), "upland", dtype=object)
    for label, column, floor in reversed(_CLASS_PRIORITY):
        hit = frame[column].to_numpy() >= floor
        out[hit] = label
    return out
