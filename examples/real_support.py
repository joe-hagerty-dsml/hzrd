"""Measured terrain, soils, land cover and conductor for the demo support frames.

``generate_all_hazards.py`` builds each hazard's support frame by sweeping the
driving parameter across the grid with ``np.linspace`` - clay from 0.05 to 0.60,
slope from 0.4 to 22 degrees, z0 from 0.0002 to 1.5 m. That is deliberate and
pedagogically useful: a sweep puts each hazard's threshold *inside* the domain,
so the choropleth shows cells that trip next to cells that do not.

It is also not Rhode Island. Every quantity those sweeps invent is now measured
by a real-data reader, and the readers disagree with the sweeps sharply:

===================  =====================  ============================
quantity             swept value            measured (Rhode Island)
===================  =====================  ============================
slope_deg            linspace 0.4 .. 22     mean 3.07, p95 7.0 (8.9 m DEM)
z0_m                 0.5 flat, or a sweep   mean 0.563, water 27.9 % of
                                            cells at 0.001
clay_fraction        linspace 0.05 .. 0.60  mean 0.05 - RI soils are sandy
hsg                  one quarter each       B 283 / D 262 / C 106 / A 174
canopy_fraction      linspace 0.0 .. 0.8    mean 0.425
===================  =====================  ============================

This module overlays the measured values onto a swept frame, so a dashboard can
show what Rhode Island actually is rather than what makes the prettiest
gradient. The consequence is honest and worth stating up front: **some
choropleths flatten.** A swept slope produces a smooth 0.4-to-22-degree ramp
across the map; the real state is flat, so the real map is flatter. That is the
finding, not a regression - the sweep was making a coastal plain look like hill
country.

Only columns the support frame already defines are overwritten, and only for
cells a reader actually measured; everything else keeps its swept value. Several
quantities have no reader yet and stay swept on purpose - flow accumulation,
coast distance and bearing, extraterrestrial radiation, and every asset
attribute (span, attachment height, clearance, conductor diameter, current,
damping). Those are listed in :data:`SWEPT_BY_DESIGN` so the gap is visible
rather than implied.

The readers never raise: with no network and no cache, each returns an empty
frame and the support stays fully swept, so the dashboards still build offline.
Set ``HZRD_DEMO_REAL_SUPPORT=0`` to force that path.
"""

from __future__ import annotations

import logging
import math
import os
from dataclasses import dataclass, field
from pathlib import Path

import h3
import numpy as np
import pandas as pd

from hazard_platform.orchestration import state_runner as sr
from hazard_platform.sources.cache import SourceCache

logger = logging.getLogger(__name__)

DEFAULT_CACHE = Path(__file__).parent / "demo_outputs" / "cache" / "sources"

#: Support columns with no reader behind them yet, kept swept deliberately.
#:
#: ``flow_accumulation`` is the exception that needs stating: a reader DOES
#: exist for it - ``sources.dem`` routes D8 flow over a depression-filled DEM -
#: and the raw column is still not substituted here, because the proxy is
#: clipped to [1, 500] "arbitrary units" while the routed count reaches 133 606
#: cells on Rhode Island. Over 37 762 measured cells the proxy's rank
#: correlation with the routed value is **-0.007** and they share 0.0 % of
#: their log variance: the proxy is a function of elevation and slope, so it
#: contains no drainage information at all.
#:
#: What the deferral no longer covers is the TWI. The measured ``twi`` column
#: below IS overlaid, and ``hazards.flood`` now prefers it over deriving one
#: from ``flow_accumulation`` - see ``flood/config.py`` for the measured
#: distributions and for why ``twi_reference`` needed no retune. So the
#: quantity the flood index actually consumes is measured; only the raw
#: accumulation count, which feeds flow concentration and ponding, is still
#: swept.
SWEPT_BY_DESIGN: tuple[str, ...] = (
    "flow_accumulation", "reference_elevation_m",
    "marine_exposure", "marine_exposure_index",
    "wind_exposure", "fetch_km", "gust_factor", "ra_mj_m2_day",
    "span_m", "attachment_height_m", "design_clearance_m",
    "conductor_diameter_m", "current_a", "damping_index",
    "drainage_limitation", "land_cover_modifier",
    "infiltration_capacity_mm_hr", "drainage_factor", "storage_capacity_mm",
    "surface_wetness_index", "lateral_redistribution_factor",
)


@dataclass
class RealLayers:
    """The measured layers for one grid, any of which may be empty."""

    terrain: pd.DataFrame = field(default_factory=pd.DataFrame)
    soils: pd.DataFrame = field(default_factory=pd.DataFrame)
    landcover: pd.DataFrame = field(default_factory=pd.DataFrame)
    conductor: pd.DataFrame = field(default_factory=pd.DataFrame)
    coast: pd.DataFrame = field(default_factory=pd.DataFrame)

    @property
    def any_measured(self) -> bool:
        """True if at least one reader returned rows."""
        return any(
            not f.empty
            for f in (self.terrain, self.soils, self.landcover,
                      self.conductor, self.coast)
        )

    def summary(self) -> str:
        """One line naming what each reader returned, for the run log."""
        return ", ".join(
            f"{name} {0 if f.empty else len(f)}"
            for name, f in (
                ("terrain", self.terrain), ("soils", self.soils),
                ("landcover", self.landcover), ("conductor", self.conductor),
                ("coast", self.coast),
            )
        )


def enabled() -> bool:
    """False when ``HZRD_DEMO_REAL_SUPPORT`` is set to a falsey value."""
    return os.environ.get("HZRD_DEMO_REAL_SUPPORT", "1").lower() not in (
        "0", "false", "no",
    )


def grid_resolution(grid: pd.DataFrame) -> int:
    """The TRUE H3 resolution of a demo grid.

    Every builder renames its index column to ``h3_index_res9`` whatever the
    actual resolution is, so the name cannot be trusted - a res-8 grid carries
    res-8 cells under a res9 label. Ask H3 instead.
    """
    return int(h3.get_resolution(str(grid["h3_index_res9"].iloc[0])))


#: In-process memo for :func:`load`, keyed on what actually changes the answer.
#:
#: Every dashboard builds a support frame per hazard, and ``load`` reads the
#: full measured stack each time. That was cheap when the terrain layer was one
#: 0.9 Mpx raster; it is not now that it reads **90 Mpx over 30 tiles** at 10 m
#: and aggregates every pixel into H3. Sixteen hazards times a four-minute
#: terrain read is an hour of identical work, and the layers do not vary by
#: hazard at all - they are a property of the state and the resolution.
#:
#: The frames are handed out by reference, so a caller that mutates one would
#: corrupt every later hazard. ``_apply_*_attributes`` in ``state_runner`` all
#: copy before writing, which is what makes this safe.
_LAYER_MEMO: dict[tuple[str, int, str, float], RealLayers] = {}


#: Pixels per H3 cell the demo terrain read aims for.
#:
#: ``state_runner`` defaults to 10 m because a production run wants the finest
#: terrain the service will give. A dashboard does not: it aggregates to the
#: demo grid's own resolution, and 10 m over Rhode Island is 90 megapixels in
#: 30 tiles whose H3 assignment alone takes **7.5 minutes** - for a res-8 grid
#: where it buys roughly two thousand pixels per cell to compute a mean from.
#:
#: 200 pixels a cell is ample for the means and fractions a map shows, and it
#: sizes the request from the grid instead of hardcoding a number that is wrong
#: at some other resolution: ~60 m for res 8, ~23 m for res 9.
#:
#: What this costs, and it is disclosed rather than hidden: the scale-dependent
#: statistics - ``slope_max_deg``, ``roughness_m``, ``vrm`` - are measured at a
#: coarser pixel here than in a real state run, and will read lower. Every
#: frame carries ``pixel_size_m`` so the two are never silently compared.
DEMO_PIXELS_PER_CELL = 200

#: Floor on the demo pixel size. Below this the request stops being cheap again.
DEMO_MIN_PX_M = 10.0


def demo_terrain_px_m(resolution: int) -> float:
    """Pixel size that gives :data:`DEMO_PIXELS_PER_CELL` per H3 cell."""
    import h3

    area_m2 = h3.average_hexagon_area(resolution, unit="m^2")
    return max(DEMO_MIN_PX_M, math.sqrt(area_m2 / DEMO_PIXELS_PER_CELL))


def load(
    grid: pd.DataFrame,
    *,
    state_code: str = "RI",
    cache_root: Path | None = None,
    terrain_px_m: float | None = None,
) -> RealLayers:
    """Fetch every measured layer for ``grid``, or return empties.

    Reuses ``state_runner``'s own layer functions rather than reimplementing
    them, so a dashboard shows exactly what a real state run would.

    Memoised per ``(state, resolution, cache root)``; see :data:`_LAYER_MEMO`.

    **The memo is check-then-act and not thread-safe.** Called from a threaded
    harness - ``validate_hazards_storm_events.py`` uses six workers - every
    thread can miss the memo before any of them populates it, so the 3DEP read
    happens once per worker instead of once. Measured: six DEM reads for a
    20-county run. That is wasted work and NOT a correctness problem, because
    each thread asks for the same state, resolution and pixel size and so
    computes identical layers; the harness's determinism check confirms the
    output is bitwise identical across runs. A lock would remove the waste,
    but it would also serialise the first read behind one thread, so the
    trade is deliberate rather than overlooked.
    """
    if not enabled():
        logger.info("real support disabled by HZRD_DEMO_REAL_SUPPORT")
        return RealLayers()
    resolution = grid_resolution(grid)
    state = sr.bbox_for_state(state_code)
    cache = SourceCache(root=cache_root or DEFAULT_CACHE)
    px_m = terrain_px_m or demo_terrain_px_m(resolution)
    key = (state_code, resolution, str(cache.root), round(px_m, 3))
    if key in _LAYER_MEMO:
        logger.info(
            "real support: reusing the measured layers for %s at res %d",
            state_code, resolution,
        )
        return _LAYER_MEMO[key]
    layers = RealLayers(
        terrain=sr._terrain_layer(
            state, resolution, cache, terrain_px_m=px_m,
        ),
        soils=sr._soils_layer(state, grid, cache),
        landcover=sr._landcover_layer(state, resolution, cache),
        conductor=sr._conductor_layer(state, resolution, cache),
        coast=sr._coast_layer(state, grid, cache),
    )
    logger.info("real support at res %d: %s", resolution, layers.summary())
    _LAYER_MEMO[key] = layers
    return layers


def _measured(
    grid: pd.DataFrame, layer: pd.DataFrame, column: str, *, scale: float = 1.0,
) -> pd.Series | None:
    """Values of ``column`` aligned to ``grid`` rows, or None if unavailable."""
    if layer.empty or column not in layer.columns:
        return None
    lookup = dict(zip(layer["h3_index"], layer[column], strict=False))
    out = grid["h3_index_res9"].map(lookup)
    if out.notna().sum() == 0:
        return None
    return out * scale if scale != 1.0 else out


def overlay(
    support: pd.DataFrame, layers: RealLayers, grid: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Replace swept values with measured ones where a reader has them.

    A column is only touched if the support frame already defines it, so this
    never introduces a column a pipeline is not expecting. Cells the readers
    did not reach keep their swept value, which is why the result is a blend
    rather than an all-or-nothing switch.
    """
    if not layers.any_measured:
        return support
    key = grid if grid is not None else support
    if "h3_index_res9" not in key.columns:
        return support
    out = support.copy()
    applied: list[str] = []

    def put(column: str, values: pd.Series | None) -> None:
        if values is None or column not in out.columns:
            return
        values = pd.Series(np.asarray(values, dtype="float64"), index=out.index)
        out[column] = values.fillna(pd.Series(out[column], index=out.index))
        applied.append(column)

    put("elevation_m", _measured(key, layers.terrain, "elevation_m"))
    put("slope_deg", _measured(key, layers.terrain, "slope_deg"))
    put("elevation_range_m", _measured(key, layers.terrain, "elevation_range_m"))
    # Aspect was a correlated random field scaled to 0-360 degrees, and it
    # drives wind exposure, solar exposure and galloping shelter. Measured
    # against the DEM over 41 681 Rhode Island cells, the mock's mean absolute
    # angular error was 85.1 degrees where pure chance is 90, and the
    # correlation of its direction components with the real ones was -0.018
    # and +0.011 - so it carried no directional information whatsoever.
    put("aspect_deg", _measured(key, layers.terrain, "aspect_deg"))
    # Everything below had no mock at all; these columns exist only where the
    # consuming support frame already declares them, so `put` no-ops otherwise.
    for column in (
        "slope_max_deg", "slope_std_deg", "elevation_std_m",
        "northness", "eastness", "aspect_consistency",
        "profile_curvature", "plan_curvature", "total_curvature",
        "vrm", "tri_m", "roughness_m",
        "tpi_30m", "tpi_150m", "tpi_500m", "tpi_2000m",
        "heat_load_index", "sky_view_factor", "shelter_sx_deg",
        "twi", "spi", "hand_m", "flow_accumulation_max",
    ):
        put(column, _measured(key, layers.terrain, column))

    put("clay_fraction", _measured(key, layers.soils, "clay_pct", scale=0.01))
    put("silt_fraction", _measured(key, layers.soils, "silt_pct", scale=0.01))
    put("sand_fraction", _measured(key, layers.soils, "sand_pct", scale=0.01))
    put("awc_mm", _measured(key, layers.soils, "awc_mm"))
    put("runoff_coefficient", _measured(key, layers.soils, "hsg_runoff_index"))

    # Hydrologic soil group is categorical, so it cannot go through `put`.
    # The design class collapses SSURGO's dual groups (A/D -> D); the raw
    # letter would miss flood's hsg_to_base entirely.
    hsg = _measured_categorical(key, layers.soils, "hydgrp_design")
    if hsg is None:
        hsg = _measured_categorical(key, layers.soils, "hydgrp")
    if hsg is not None and "hsg" in out.columns:
        out["hsg"] = hsg.fillna(pd.Series(out["hsg"], index=out.index))
        applied.append("hsg")

    # Roughness comes from the measured class through the runner's own table,
    # so there is one definition of z0 rather than two that can drift.
    nlcd = _measured_categorical(key, layers.landcover, "nlcd_class")
    if nlcd is not None and "z0_m" in out.columns:
        z0 = nlcd.map(sr.NLCD_Z0_M)
        out["z0_m"] = z0.fillna(pd.Series(out["z0_m"], index=out.index))
        applied.append("z0_m")

    # Distance to the ocean is the main spatial driver of salt spray and of
    # corrosion's marine term, and it was swept until the coastline reader
    # existed. Bearing matters too: the whitecap term asks whether the wind is
    # blowing ONSHORE, which a single default bearing cannot express.
    put("distance_to_coast_km",
        _measured(key, layers.coast, "distance_to_coast_km"))
    put("coast_bearing_deg", _measured(key, layers.coast, "coast_bearing_deg"))

    put("canopy_fraction",
        _measured(key, layers.landcover, "canopy_cover_pct", scale=0.01))
    put("open_water_fraction", _measured(key, layers.landcover, "water_fraction"))
    put("impervious_fraction",
        _measured(key, layers.landcover, "impervious_pct", scale=0.01))

    put("line_bearing_deg", _measured(key, layers.conductor, "line_bearing_deg"))

    if applied:
        logger.debug("measured columns applied: %s", ", ".join(sorted(applied)))
    return out


def _measured_categorical(
    grid: pd.DataFrame, layer: pd.DataFrame, column: str,
) -> pd.Series | None:
    """Like :func:`_measured` but without the float coercion."""
    if layer.empty or column not in layer.columns:
        return None
    lookup = dict(zip(layer["h3_index"], layer[column], strict=False))
    out = grid["h3_index_res9"].map(lookup)
    return None if out.notna().sum() == 0 else out
