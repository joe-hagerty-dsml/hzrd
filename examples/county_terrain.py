"""Per-county terrain aggregates, for fitting hazard models against outcomes.

The county-level validations (``validate_drought_usdm.py``,
``validate_hazards_storm_events.py``) score a model sampled on a 0.1 degree
micro-bbox around each county centroid against a county-wide observed label.
This module measures the terrain of **those same boxes** with
:mod:`hazard_platform.sources.dem` and reduces it to one row per FIPS, so
terrain parameters can enter the composite fits on exactly the footprint the
weather was sampled on.

Matching the footprint is the point. Aggregating terrain over the whole county
polygon while the met comes from an 11 km square at the centroid would pair a
predictor with a label describing different ground, and any skill found that
way would be unattributable.

Two honest limits
-----------------

**Flow accumulation is truncated by the box.** A catchment draining into an
11 km square from outside it is invisible, so absolute upslope area is a floor,
not a measurement. ``FLOW_PAD_DEG`` pads the hydrology raster by 0.30 degrees
(~33 km) specifically to push that error off the quantities that matter:
``twi`` and ``hand_m`` are defined relative to the *nearest* channel, so a
33 km pad captures the drainage that sets them for small and medium basins.
Raw ``flow_accumulation`` over a major river is still understated and is
reported but should not be preferred over TWI and HAND in a fit.

**Every statistic carries its pixel size.** Slope, roughness and curvature are
scale-dependent - the same ground reads 2.18 degrees of mean slope at 8 m and
2.61 at 0.8 m - so the aggregates here are stamped with the resolution they
were measured at, and frames measured at different resolutions must not be
pooled.

Aggregation
-----------

Cell means are combined **weighted by land pixels**, which makes the result an
area mean over land rather than a mean of cell means: a cell holding a 40-pixel
sliver of shoreline would otherwise count as much as a cell holding 1 200
pixels of it. Direction is aggregated through ``northness`` and ``eastness``
rather than azimuth, because an azimuth cannot be averaged.

Alongside each mean, ``*_across_cells_std`` records how much the parameter
varies *between* cells in the box. That is a different quantity from the
within-cell standard deviations the DEM reader already returns, and for a
county-scale predictor it is often the more informative one: a box that is half
ridge and half valley floor has a wholly unremarkable mean TPI.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from hazard_platform.sources import dem
from hazard_platform.sources.cache import SourceCache

logger = logging.getLogger(__name__)

#: Surface-form resolution. A 0.1 degree box at 10 m is ~1.2 Mpx and ~5 MB, so
#: the full 94-county roster is well under a gigabyte.
SURFACE_PX_M = 10.0

#: Hydrology resolution. Coarser than the surface pass on purpose, and the
#: trade-off was measured rather than guessed. Per county, for the padded box:
#:
#: ========  =========  ==========  =======
#: flow px   pad (deg)  megapixels  seconds
#: ========  =========  ==========  =======
#: 30 m        0.30         6.7       42.0
#: 30 m        0.15         2.2       23.4
#: 60 m        0.30         1.7       14.8
#: 60 m        0.15         0.5        5.4
#: ========  =========  ==========  =======
#:
#: 60 m with the full pad is the right corner: the pad is what makes TWI and
#: HAND *correct* (a truncated catchment is a wrong answer, not a coarse one),
#: while halving the resolution only coarsens the drainage network, which at
#: county scale is already far finer than the label. 94 counties take ~23
#: minutes and are cached.
#:
#: Depression filling and the sky-view search dominate: 16.6 s and 18.4 s of
#: the 42 s at 30 m / 0.30 deg.
FLOW_PX_M = 60.0

#: Padding on the hydrology raster, in degrees (~33 km). See the module
#: docstring: this is what makes TWI and HAND meaningful on a small box.
FLOW_PAD_DEG = 0.30

#: Parameters carried through to the per-county frame. Deliberately not the
#: full reader output: ``tri_m`` is omitted because it is slope restated
#: (r = 0.993 with mean slope, 1.4 % of its variance independent of elevation
#: and slope), so including it would add collinearity and no information.
PARAMETERS: tuple[str, ...] = (
    "elevation_m", "elevation_range_m", "elevation_std_m",
    "slope_deg", "slope_std_deg", "slope_max_deg",
    "slope_frac_gt_5", "slope_frac_gt_10", "slope_frac_gt_20",
    "northness", "eastness", "aspect_consistency",
    "profile_curvature", "plan_curvature", "total_curvature",
    "vrm", "roughness_m",
    "tpi_30m", "tpi_150m", "tpi_500m", "tpi_2000m",
    "heat_load_index", "sky_view_factor", "shelter_sx_deg",
    "twi", "spi", "hand_m", "flow_accumulation", "flow_accumulation_max",
)

#: Parameters whose between-cell spread is also carried. Spread matters most
#: where the mean is near-zero by symmetry (curvature, TPI, northness) or where
#: heterogeneity is the physical story (slope, TWI, HAND).
SPREAD_PARAMETERS: tuple[str, ...] = (
    "elevation_m", "slope_deg", "northness", "eastness",
    "plan_curvature", "tpi_150m", "twi", "hand_m", "heat_load_index",
)


def _aggregate(cells: pd.DataFrame) -> dict[str, float]:
    """Reduce one county's cell frame to a single row of terrain aggregates."""
    land = cells["land_pixels"].fillna(0.0).to_numpy(dtype=float)
    out: dict[str, float] = {
        "terrain_cells": float(len(cells)),
        "terrain_land_pixels": float(land.sum()),
    }
    for column in PARAMETERS:
        if column not in cells.columns:
            continue
        values = cells[column].to_numpy(dtype=float)
        usable = np.isfinite(values)
        if not usable.any():
            out[column] = float("nan")
            continue
        # The flow columns come from a coarser pass and cover a different
        # subset of cells, so weight by land pixels where they exist and fall
        # back to an unweighted mean where the weights are all zero.
        weights = np.where(usable, land, 0.0)
        total = weights.sum()
        out[column] = float(
            np.average(values[usable], weights=weights[usable])
            if total > 0
            else values[usable].mean(),
        )
    for column in SPREAD_PARAMETERS:
        if column not in cells.columns:
            continue
        values = cells[column].to_numpy(dtype=float)
        usable = np.isfinite(values)
        out[f"{column}_across_cells_std"] = (
            float(values[usable].std(ddof=1)) if usable.sum() > 1 else float("nan")
        )
    for column in ("pixel_size_m", "flow_pixel_size_m"):
        if column in cells.columns:
            stamped = cells[column].dropna()
            out[column] = float(stamped.iloc[0]) if len(stamped) else float("nan")
    return out


#: Largest county footprint measured, in degrees per side. Some western
#: counties are enormous - San Bernardino is 20 000 square miles - and a
#: footprint that large stops being "this county's terrain" and becomes a
#: regional average, while costing proportionally more to fetch.
MAX_FOOTPRINT_DEG = 0.60


def county_box(
    lat: float,
    lon: float,
    land_sqmi: float,
    *,
    max_deg: float = MAX_FOOTPRINT_DEG,
) -> tuple[float, float, float, float]:
    """A box of the county's own AREA, centred on its centroid.

    The micro-bbox the met is sampled on is 0.1 degrees - about 11 km - while
    the USDM label describes the WHOLE county, which is 40 km across on
    average. For weather that mismatch is mild: a precipitation deficit at the
    centroid is a fair sample of the county's deficit. For terrain it is not,
    because terrain varies sharply over a few kilometres, so an 11 km box can
    easily be the flat part of a county whose label is being set by its hills.

    This is the footprint that matches the label rather than the met, and
    running both is what makes a null result interpretable: a terrain term
    rejected on *both* footprints is rejected on its merits, while one rejected
    only on the micro box might just have been measured in the wrong place.

    Square by construction, since the gazetteer gives area and not shape.
    """
    side_km = math.sqrt(max(land_sqmi, 0.0)) * 1.609344
    half_lat = side_km / 2.0 / 110.57
    cos_lat = max(math.cos(math.radians(lat)), 1e-6)
    half_lon = side_km / 2.0 / (111.320 * cos_lat)
    half_lat = min(half_lat, max_deg / 2.0)
    half_lon = min(half_lon, max_deg / 2.0)
    return (lon - half_lon, lat - half_lat, lon + half_lon, lat + half_lat)


def county_terrain(
    counties: Iterable,
    *,
    boxes: dict[str, tuple[float, float, float, float]] | None = None,
    cache: SourceCache | None = None,
    resolution: int = 9,
    surface_px_m: float = SURFACE_PX_M,
    flow_px_m: float = FLOW_PX_M,
    flow_pad_deg: float = FLOW_PAD_DEG,
    include_flow: bool = True,
) -> pd.DataFrame:
    """One row of terrain aggregates per county, keyed by ``fips``.

    ``counties`` is any iterable of ``validate_drought_usdm.County``. A county
    whose box holds no land - the Census gazetteer puts a few coastal
    centroids over water - is skipped with a warning rather than failing the
    run, the same way the met reader skips it.
    """
    cache = cache or SourceCache.from_env()
    rows: list[dict[str, float]] = []
    counties = list(counties)
    for n, county in enumerate(counties, start=1):
        if boxes is not None and county.fips in boxes:
            min_lon, min_lat, max_lon, max_lat = boxes[county.fips]
        else:
            box = county.bbox
            min_lon, min_lat = box.min_lon, box.min_lat
            max_lon, max_lat = box.max_lon, box.max_lat
        try:
            cells = dem.cell_terrain(
                min_lon, min_lat, max_lon, max_lat,
                resolution=resolution,
                target_px_m=surface_px_m,
                flow_scales=dem.FlowScales(
                    pixel_size_m=flow_px_m, edge_pad_deg=flow_pad_deg,
                ),
                cache=cache,
                include_flow=include_flow,
            )
        except Exception as exc:
            logger.warning(
                "%s %s: terrain unavailable (%s: %s)",
                county.state, county.name, type(exc).__name__, exc,
            )
            continue
        if cells.empty:
            logger.warning(
                "%s %s: no land in the centroid box; skipping",
                county.state, county.name,
            )
            continue
        row = {
            "fips": county.fips, "county": county.name, "state": county.state,
            "footprint_deg": float(max_lon - min_lon),
            # Carried so the fits can control for geography: a county-scale
            # terrain parameter can be latitude in disguise, and
            # heat_load_index is 97.9 % latitude. See
            # fit_terrain_v2.GEOGRAPHY_CONTROLS.
            "centroid_lat": float((min_lat + max_lat) / 2.0),
            "centroid_lon": float((min_lon + max_lon) / 2.0),
        }
        row |= _aggregate(cells)
        rows.append(row)
        if n % 10 == 0 or n == len(counties):
            logger.info("county terrain: %d/%d", n, len(counties))
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values("fips").reset_index(drop=True)


def load_or_build(
    path: Path,
    counties: Iterable,
    **kwargs: object,
) -> pd.DataFrame:
    """Read cached county terrain, or build and write it.

    The cache is a plain parquet keyed by nothing but its path, so a change of
    resolution needs a different path. That is deliberate rather than lazy: a
    terrain frame silently mixing two resolutions is exactly the failure the
    ``pixel_size_m`` stamp exists to prevent, and a parameter-hashed key would
    hide which one is on disk.
    """
    if path.exists():
        frame = pd.read_parquet(path)
        logger.info("county terrain: %d counties from %s", len(frame), path)
        return frame
    frame = county_terrain(counties, **kwargs)  # type: ignore[arg-type]
    if not frame.empty:
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(path, index=False)
        logger.info("county terrain: wrote %d counties to %s", len(frame), path)
    return frame


def terrain_feature_columns(frame: pd.DataFrame) -> Sequence[str]:
    """Terrain columns in ``frame`` that are usable as fit features.

    Excludes the metadata and anything constant or all-NaN across the roster -
    a constant column carries no information and makes the design matrix
    singular, which a fit reports as a convergence problem rather than as the
    data problem it is.
    """
    skip = {
        "fips", "county", "state", "terrain_cells", "terrain_land_pixels",
        "pixel_size_m", "flow_pixel_size_m", "footprint_deg",
        "centroid_lat", "centroid_lon",
    }
    usable = []
    for column in frame.columns:
        if column in skip or not np.issubdtype(frame[column].dtype, np.number):
            continue
        values = frame[column].to_numpy(dtype=float)
        if not np.isfinite(values).any():
            continue
        if np.nanstd(values) == 0.0:
            continue
        usable.append(column)
    return tuple(usable)
