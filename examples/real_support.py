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
slope_deg            linspace 0.4 .. 22     mean 2.65, p95 6.3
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
SWEPT_BY_DESIGN: tuple[str, ...] = (
    "flow_accumulation", "reference_elevation_m", "distance_to_coast_km",
    "coast_bearing_deg", "marine_exposure", "marine_exposure_index",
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

    @property
    def any_measured(self) -> bool:
        """True if at least one reader returned rows."""
        return any(
            not f.empty
            for f in (self.terrain, self.soils, self.landcover, self.conductor)
        )

    def summary(self) -> str:
        """One line naming what each reader returned, for the run log."""
        return ", ".join(
            f"{name} {0 if f.empty else len(f)}"
            for name, f in (
                ("terrain", self.terrain), ("soils", self.soils),
                ("landcover", self.landcover), ("conductor", self.conductor),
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


def load(
    grid: pd.DataFrame,
    *,
    state_code: str = "RI",
    cache_root: Path | None = None,
) -> RealLayers:
    """Fetch every measured layer for ``grid``, or return empties.

    Reuses ``state_runner``'s own layer functions rather than reimplementing
    them, so a dashboard shows exactly what a real state run would.
    """
    if not enabled():
        logger.info("real support disabled by HZRD_DEMO_REAL_SUPPORT")
        return RealLayers()
    resolution = grid_resolution(grid)
    state = sr.bbox_for_state(state_code)
    cache = SourceCache(root=cache_root or DEFAULT_CACHE)
    layers = RealLayers(
        terrain=sr._terrain_layer(state, resolution, cache),
        soils=sr._soils_layer(state, grid, cache),
        landcover=sr._landcover_layer(state, resolution, cache),
        conductor=sr._conductor_layer(state, resolution, cache),
    )
    logger.info("real support at res %d: %s", resolution, layers.summary())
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
