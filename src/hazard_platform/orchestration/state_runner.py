"""End-to-end state runner.

Usage::

    python -m hazard_platform.orchestration.state_runner \
        --state RI [--days 30] [--end-date 2020-12-31] \
        [--h3-resolution 10] [--max-cells N] \
        [--output-dir /out] [--no-viz]

What it does:

1. Resolve the state to a bounding box (`STATE_BBOXES`).
2. Build the **canonical fine hex grid** for the bbox at the requested H3
   resolution (default res-10 ~ 70 m hex, RI ~ 440 k cells).
3. Pull **gridMET** (4 km daily met forcing) over the bbox + date range
   from the climatologylab THREDDS server, with cache.
4. Build the **resolution crosswalk** so each hex inherits the value of
   its enclosing 4 km gridMET cell (mass-conserving for intensive vars).
5. Materialize per-hazard **support frames** from the existing mock
   generators (terrain, soils, landcover, coast, marine) until the
   DEM/NLCD/SSURGO readers land in subsequent phases.
6. Run every applicable hazard pipeline on the joined (real met +
   mocked support) frame.
7. Write each gold table as parquet under
   ``$HZRD_OUT_DIR/<state>/<hazard>.parquet`` and (optionally) render
   the per-hazard HTML viz suite.

The container's ENTRYPOINT calls this module directly. It also runs
locally outside Docker as long as ``HZRD_CACHE_DIR`` (or ``--cache-dir``)
is writeable.
"""

from __future__ import annotations

import argparse
import datetime
import logging
import os
import sys
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np
import pandas as pd

from hazard_platform.config.loader import load_domain_config
from hazard_platform.config.models import BoundingBox, DomainConfig
from hazard_platform.foundation.resolution import build_resolution_crosswalk
from hazard_platform.foundation.terrain import kernels as _terrain_kernels
from hazard_platform.foundation.terrain.config import TerrainFoundationConfig
from hazard_platform.hazards.corrosion.pipeline import CorrosionHazardPipeline
from hazard_platform.hazards.drought.pipeline import DroughtHazardPipeline
from hazard_platform.hazards.flood.pipeline import FloodHazardPipeline
from hazard_platform.hazards.frost_heave.pipeline import FrostHeaveHazardPipeline
from hazard_platform.hazards.galloping.pipeline import GallopingHazardPipeline
from hazard_platform.hazards.ice.pipeline import IceHazardPipeline
from hazard_platform.hazards.salt_spray.pipeline import SaltSprayHazardPipeline
from hazard_platform.hazards.snow.pipeline import SnowHazardPipeline
from hazard_platform.hazards.soil.pipeline import SoilHazardPipeline
from hazard_platform.hazards.thermal.pipeline import ThermalHazardPipeline
from hazard_platform.hazards.thermal_sag.pipeline import ThermalSagHazardPipeline
from hazard_platform.hazards.wet_dry.pipeline import WetDryHazardPipeline
from hazard_platform.hazards.wind.pipeline import WindHazardPipeline
from hazard_platform.hazards.wind_fatigue.pipeline import WindFatigueHazardPipeline
from hazard_platform.orchestration.state_bbox import (
    StateBBox,
    bbox_for_state,
    recommend_h3_resolution,
)
from hazard_platform.sources import GridMETReader
from hazard_platform.sources import landcover as _nlcd
from hazard_platform.sources import nadp as _nadp
from hazard_platform.sources import tdep as _tdep
from hazard_platform.sources.base import ReadRequest
from hazard_platform.sources.cache import SourceCache, default_cache_dir
from hazard_platform.sources.dem import (
    cell_terrain as _dem_cell_terrain,
)
from hazard_platform.sources.landcover import (
    cell_landcover as _nlcd_cell_landcover,
)
from hazard_platform.sources.landcover import (
    fetch_nlcd_raster as _nlcd_fetch,
)
from hazard_platform.sources.soils import (
    cell_soils as _sda_cell_soils,
)
from hazard_platform.sources.transmission import (
    BBox as _TxBBox,
)
from hazard_platform.sources.transmission import (
    assert_complete as _tx_assert_complete,
)
from hazard_platform.sources.transmission import (
    conductor_cells as _tx_conductor_cells,
)
from hazard_platform.sources.transmission import (
    fetch_transmission_lines as _tx_fetch,
)
from hazard_platform.spatial.domain import build_fine_grid

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

#: Target DEM pixel size for a state run, in metres. Over Rhode Island, 10 m is
#: 30 tiles and ~0.37 GB; 3 m is 270 tiles and 4.1 GB; 1 m is 2288 tiles and
#: 37 GB. The surface-form pass benefits from every metre of it, so this is the
#: knob to turn for a corridor study - but statewide, 10 m is the point where
#: cost stops being free.
DEFAULT_TERRAIN_PX_M = 10.0


# ---------------------------------------------------------------------------
# Inputs assembly
# ---------------------------------------------------------------------------
_TEMPLATE_DOMAIN_YAML = Path("configs/domain/rhode_island.yaml")


def _domain_from_state(state: StateBBox, h3_resolution: int) -> DomainConfig:
    """Load the RI YAML as a template and rebind to ``state``'s bbox/fips.

    Avoids requiring a YAML per state while still inheriting the validated
    mock-data sub-config the platform expects.
    """
    template = load_domain_config(_TEMPLATE_DOMAIN_YAML)
    return template.model_copy(
        update={
            "name": state.name.lower().replace(" ", "_"),
            "state_fips": state.fips,
            "bounding_box": BoundingBox(
                min_lon=state.min_lon, min_lat=state.min_lat,
                max_lon=state.max_lon, max_lat=state.max_lat,
            ),
            "h3_resolution": h3_resolution,
        }
    )


def _build_canonical_grid(domain: DomainConfig, h3_resolution: int) -> pd.DataFrame:
    """Return the canonical hex grid for the domain at ``h3_resolution``.

    For res > 9, ``build_fine_grid`` is used (which produces both the fine
    cell id and the parent res-9 id); we promote the fine column to the
    canonical name ``h3_index_res9`` the existing hazard pipelines read
    (the column name is historical — the cells are at whatever resolution
    we built).

    For res <= 9, ``build_domain_grid`` is used directly.
    """
    if h3_resolution > 9:
        fine = build_fine_grid(domain, fine_resolution=h3_resolution)
        fine = fine.drop(
            columns=[c for c in ("h3_index_res9",) if c in fine.columns]
        )
        fine = fine.rename(columns={f"h3_index_res{h3_resolution}": "h3_index_res9"})
    else:
        from hazard_platform.spatial.domain import build_domain_grid
        # build_domain_grid uses domain.h3_resolution; build a fresh domain
        # copy with the requested resolution so the cells are the right size.
        d = domain.model_copy(update={"h3_resolution": h3_resolution})
        fine = build_domain_grid(d)
        if h3_resolution != 9 and "h3_index_res9" not in fine.columns:
            fine = fine.rename(columns={f"h3_index_res{h3_resolution}": "h3_index_res9"})
    if "grid_cell_id" not in fine.columns:
        fine["grid_cell_id"] = [f"g_{i}" for i in range(len(fine))]
    return fine.reset_index(drop=True)


def _join_met_to_hex(met: pd.DataFrame, hex_grid: pd.DataFrame) -> pd.DataFrame:
    """Broadcast 4 km gridMET cells onto fine hex cells via the resolution crosswalk.

    For each fine hex, nearest source (gridMET) cell is the apportionment
    source (weight 1 / N_children, sums to 1 across each gridMET cell).
    Joining the source's daily values gives every hex a daily met record.
    """
    # The gridMET frame has many dates; pick one date's worth of cells to
    # build the source grid (the spatial frame is date-invariant).
    sample_date = met["date"].iloc[0]
    source_grid = (
        met[met["date"] == sample_date]
        [["grid_cell_id", "centroid_lat", "centroid_lon"]]
        .drop_duplicates("grid_cell_id")
        .reset_index(drop=True)
    )
    xwalk = build_resolution_crosswalk(
        source_grid,
        hex_grid,
        source_id_col="grid_cell_id",
        target_id_col="h3_index_res9",
    )
    # xwalk: source_grid_cell_id, target_hex_id, area_weight
    bridge = xwalk.rename(
        columns={"source_grid_cell_id": "grid_cell_id",
                 "target_hex_id": "h3_index_res9"}
    )
    # Join met values onto every (hex, date) pair via the source cell id.
    met_no_centroid = met.drop(columns=["centroid_lat", "centroid_lon"])
    joined = bridge.merge(met_no_centroid, on="grid_cell_id", how="left")
    # Re-attach hex centroids so the hazard pipelines & viz see them.
    joined = joined.merge(
        hex_grid[["h3_index_res9", "centroid_lat", "centroid_lon"]],
        on="h3_index_res9", how="left",
    )
    # Wind pipeline expects a `timestamp`; reuse the date at midnight UTC.
    joined["timestamp"] = pd.to_datetime(joined["date"])
    return joined


# ---------------------------------------------------------------------------
# Mock support frames (until DEM/NLCD/SSURGO readers land)
# ---------------------------------------------------------------------------
# NLCD class -> roughness length z0 (m) — Stull / WMO convention.
NLCD_Z0_M = {
    11: 0.001,  # open water
    12: 0.001,  # perennial ice/snow
    21: 0.3,    # developed open
    22: 0.5,    # developed low
    23: 0.8,    # developed medium
    24: 1.2,    # developed high
    31: 0.05,   # barren
    41: 1.0,    # deciduous forest
    42: 1.1,    # evergreen forest
    43: 1.0,    # mixed forest
    52: 0.1,    # shrub/scrub
    71: 0.05,   # grassland
    81: 0.06,   # pasture
    82: 0.06,   # cropland
    90: 0.4,    # woody wetlands
    95: 0.03,   # emergent herbaceous wetlands
}

# Canopy-cover proxy per NLCD class, for foundation.moisture.surface_retention.
# Forested classes hold surface moisture and damp the drying half of a cycle.
NLCD_CANOPY_FRACTION: dict[int, float] = {
    11: 0.0,   # open water
    21: 0.10,  # developed, open space
    22: 0.08,  # developed, low intensity
    23: 0.05,  # developed, medium intensity
    24: 0.02,  # developed, high intensity
    31: 0.0,   # barren
    41: 0.85,  # deciduous forest
    42: 0.90,  # evergreen forest
    43: 0.88,  # mixed forest
    52: 0.40,  # shrub/scrub
    71: 0.15,  # grassland
    81: 0.10,  # pasture/hay
    82: 0.08,  # cultivated crops
    90: 0.75,  # woody wetlands
    95: 0.25,  # emergent herbaceous wetlands
}



def _conductor_layer(
    state: StateBBox, h3_resolution: int, cache: SourceCache,
) -> pd.DataFrame:
    """Real per-cell conductor attributes for the state, or an empty frame.

    Replaces the constant ``line_bearing_deg = 90.0`` with the measured axis
    of the transmission lines that actually run through each cell. That
    constant is load-bearing: galloping, thermal sag and salt spray all
    resolve wind onto the conductor axis, and on Rhode Island only about a
    fifth of conductor-carrying cells run within 15 degrees of east-west.
    Validated in ``examples/validate_conductor_alignment.py``, which measured
    the constant sending two hazards wrong in OPPOSITE directions: galloping
    onset identically zero under a westerly wind (a wind parallel to the
    assumed axis has no crosswind component, so the hazard cannot fire), and
    thermal sag overstated by ~0.44 m because a parallel wind receives only
    the 0.35 parallel-wind cooling floor.

    Never fatal. The fetch is cached, but a run with no cache and no network
    still has to produce hazards, so a failure here logs and returns empty -
    and the caller falls back to the documented default rather than dying.
    """
    cache_path = cache.root / "transmission" / f"hifld_{state.code.lower()}.geojson"
    try:
        payload = _tx_fetch(
            _TxBBox(state.min_lon, state.min_lat, state.max_lon, state.max_lat),
            cache_path=cache_path,
        )
        _tx_assert_complete(payload)
        cells = _tx_conductor_cells(
            payload.get("features", []), resolution=h3_resolution,
        )
    except Exception as exc:  # never fatal, see the docstring
        logger.warning(
            "transmission layer unavailable (%s: %s); falling back to the "
            "default line bearing", type(exc).__name__, exc,
        )
        return pd.DataFrame()
    if cells.empty:
        logger.warning("no transmission conductor found for %s", state.code)
        return cells
    logger.info(
        "transmission: %d cells carry conductor (%.0f km), %d junction cells",
        len(cells), cells["conductor_km"].sum(),
        int((cells["bearing_spread_deg"] > 20.0).sum()),
    )
    return cells


def _terrain_layer(
    state: StateBBox,
    h3_resolution: int,
    cache: SourceCache,
    *,
    terrain_px_m: float = DEFAULT_TERRAIN_PX_M,
    terrain_max_download_mb: float = 4096.0,
    include_flow: bool = True,
) -> pd.DataFrame:
    """The full terrain parameter set from the USGS 3DEP DEM, or empty.

    Slope and elevation were the only terrain the mock generators were ever
    replaced on, and slope is the most consequential invention: it drives flood
    routing and the topographic wetness index, soil saturation, frost-heave
    drainage and the shrink-swell term in drought. Measured on Rhode Island,
    real per-cell slope at res 8 on a 100 m raster averages **1.92 degrees**, and
    3.07 degrees at res 9 on an 8.9 m one, while the mock hands out a linspace
    from 0.5 to 20 - so most of a genuinely flat state was being
    treated as hill country. (An earlier reading of 1.4 came from a land mask
    that admitted the Atlantic; see
    :data:`~hazard_platform.sources.elevation.MASK_EXACT_ZERO_AS_WATER`.)

    This now reads :func:`hazard_platform.sources.dem.cell_terrain` instead,
    which measures the rest of the surface as well - aspect, curvature,
    ruggedness, hillslope position, routed flow accumulation, wetness, height
    above drainage, sky view and upwind shelter. Two of those replace outright
    inventions rather than merely refining a measurement:

    * ``aspect_deg`` was a **correlated random field scaled to 0-360 degrees**
      (``mock.terrain``), and it feeds wind exposure, solar exposure and
      galloping shelter.
    * ``flow_accumulation`` was a monotone function of elevation and slope
      (``10 + 40 * relief_rank / (1 + slope)``), so the topographic wetness
      index it fed carried no drainage information at all - no basin, no
      channel, no convergence.

    Never fatal, for the same reason as :func:`_conductor_layer`: a run with no
    cache and no network must still produce hazards, on the mock terrain, with
    a warning rather than a traceback.
    """
    try:
        cells = _dem_cell_terrain(
            state.min_lon, state.min_lat, state.max_lon, state.max_lat,
            resolution=h3_resolution,
            target_px_m=terrain_px_m,
            cache=cache,
            max_download_mb=terrain_max_download_mb,
            include_flow=include_flow,
        )
    except Exception as exc:  # never fatal, see the docstring
        logger.warning(
            "terrain layer unavailable (%s: %s); falling back to mock terrain",
            type(exc).__name__, exc,
        )
        return pd.DataFrame()
    if cells.empty:
        logger.warning("no land pixels found for %s", state.code)
        return cells
    logger.info(
        "terrain: %d cells from 3DEP at %.1f m, elevation %.0f-%.0f m, "
        "slope mean %.2f deg (max %.1f), aspect measured on %.0f%% of pixels",
        len(cells), float(cells["pixel_size_m"].iloc[0]),
        cells["elevation_m"].min(), cells["elevation_m"].max(),
        cells["slope_deg"].mean(), cells["slope_max_deg"].max(),
        100.0 * cells["aspect_defined_frac"].mean(),
    )
    if "twi" in cells.columns:
        logger.info(
            "  routed hydrology at %.0f m: TWI %.1f-%.1f, HAND median %.1f m, "
            "%d cells on a modelled channel",
            float(cells["flow_pixel_size_m"].dropna().iloc[0]),
            cells["twi"].min(), cells["twi"].max(), cells["hand_m"].median(),
            int((cells["hand_m"] <= 0.5).sum()),
        )
    return cells


def _apply_terrain_attributes(
    sup: pd.DataFrame, terrain: pd.DataFrame,
) -> pd.DataFrame:
    """Overlay the measured terrain parameter set onto the base support frame.

    Applied to the SHARED frame before the per-hazard frames are derived from
    it, so every hazard that reads slope - flood, soil, frost_heave, drought,
    wind - sees the same measured value rather than each deriving its own from
    the mock.

    ``flow_accumulation`` from the DEM lands as ``flow_accumulation_dem``, not
    under its own name. The existing ``flow_accumulation`` column is a
    synthesised proxy on a different scale entirely - 1 to 500 "arbitrary
    units" against a routed cell count that reaches six figures in a channel -
    and overwriting one with the other would silently reinterpret every
    coefficient tuned against the proxy. :func:`_mock_support_frames` chooses
    between them explicitly instead.
    """
    if terrain.empty:
        return sup
    out = sup.copy()
    cells = set(terrain["h3_index"])

    # Columns the mock also produces: the measured value REPLACES the mock one
    # where a cell was measured, and the mock survives where it was not (open
    # water). A cell scoring a hazard on ocean is a separate question from a
    # cell scoring one on the wrong slope.
    for column in ("elevation_m", "slope_deg", "aspect_deg"):
        if column not in terrain.columns:
            continue
        measured = out["h3_index_res9"].map(
            dict(zip(terrain["h3_index"], terrain[column])),
        )
        out[column] = measured.fillna(out[column])

    # Columns the mock never had. These get NaN where unmeasured rather than a
    # filled-in default, except where zero is the physically right answer for a
    # cell with no measured relief. A silent default here would be the worst of
    # both worlds: a number that looks measured and is not.
    for column, fill in (
        ("elevation_range_m", 0.0),
        ("elevation_std_m", 0.0),
        ("slope_std_deg", 0.0),
        ("slope_max_deg", None),
        ("slope_frac_gt_5", None),
        ("slope_frac_gt_10", None),
        ("slope_frac_gt_20", None),
        ("aspect_consistency", None),
        ("aspect_defined_frac", None),
        ("northness", 0.0),
        ("eastness", 0.0),
        ("profile_curvature", 0.0),
        ("plan_curvature", 0.0),
        ("total_curvature", 0.0),
        ("tri_m", None),
        ("vrm", None),
        ("roughness_m", None),
        ("tpi_30m", None),
        ("heat_load_index", None),
        ("twi", None),
        ("spi", None),
        ("hand_m", None),
        ("flow_accumulation_dem", None),
        ("flow_accumulation_max", None),
        ("sky_view_factor", None),
        ("shelter_sx_deg", None),
        ("tpi_150m", None),
        ("tpi_500m", None),
        ("tpi_2000m", None),
        ("pixel_size_m", None),
        ("flow_pixel_size_m", None),
    ):
        source = "flow_accumulation" if column == "flow_accumulation_dem" else column
        if source not in terrain.columns:
            continue
        mapped = out["h3_index_res9"].map(
            dict(zip(terrain["h3_index"], terrain[source])),
        )
        out[column] = mapped if fill is None else mapped.fillna(fill)

    matched = int(out["h3_index_res9"].isin(cells).sum())
    new_cols = sum(1 for c in terrain.columns if c != "h3_index")
    logger.info(
        "  terrain: %d of %d cells got measured terrain (%d parameters)",
        matched, len(out), new_cols,
    )
    if "aspect_deg" in terrain.columns:
        logger.info(
            "    aspect is now MEASURED on %d cells (it was a random field)", matched,
        )
    return out


def _landcover_layer(
    state: StateBBox, h3_resolution: int, cache: SourceCache,
) -> pd.DataFrame:
    """Real per-cell land cover, canopy and impervious cover from NLCD, or empty.

    Land cover reaches more hazards than any other static layer, because
    ``nlcd_class`` sets aerodynamic roughness: wind loading reads z0 directly,
    and wind fatigue reads it the opposite way round, so a wrong class moves
    two hazards in opposite directions. Canopy feeds the drying half of
    wet-dry cycling and the shielding term in salt spray, and open-water
    fraction gates marine exposure.

    The mock drew classes from a spatially-correlated random field with
    state-level class weights, so the *proportions* were plausible but no
    individual cell corresponded to what is on the ground.

    Two things this layer adds that a single class cannot. Canopy and
    impervious cover arrive as measured percentages rather than per-class
    constants, and the class mix is reported as fractions: at res 9 the modal
    class holds only 66 % of a cell on average, and **31 % of cells have no
    majority class at all**, so a single label is a lossy summary that the
    fractions let a consumer see through.

    Never fatal, as with the terrain, soils and conductor layers.
    """
    root = cache.root / "landcover"
    code = state.code.lower()
    box = (state.min_lon, state.min_lat, state.max_lon, state.max_lat)
    try:
        window, palette = _nlcd_fetch(
            *box, layer=_nlcd.LANDCOVER_LAYER,
            cache_path=root / f"nlcd_landcover_{code}.tif",
        )
        canopy_win, _ = _nlcd_fetch(
            *box, layer=_nlcd.CANOPY_LAYER,
            cache_path=root / f"nlcd_canopy_{code}.tif",
        )
        imp_win, _ = _nlcd_fetch(
            *box, layer=_nlcd.IMPERVIOUS_LAYER,
            cache_path=root / f"nlcd_impervious_{code}.tif",
        )
        cells = _nlcd_cell_landcover(
            window, palette, resolution=h3_resolution,
            canopy=_nlcd.decode_percent(canopy_win),
            impervious=_nlcd.decode_percent(
                imp_win, nodata=_nlcd.IMPERVIOUS_NODATA,
            ),
        )
    except Exception as exc:  # never fatal, see the docstring
        logger.warning(
            "landcover layer unavailable (%s: %s); falling back to mock "
            "land cover", type(exc).__name__, exc,
        )
        return pd.DataFrame()
    if cells.empty:
        logger.warning("no classified NLCD pixels found for %s", state.code)
        return cells
    logger.info(
        "landcover: %d cells, modal-class share mean %.2f, canopy mean %.0f%%, "
        "impervious mean %.0f%%",
        len(cells), cells["nlcd_class_fraction"].mean(),
        cells["canopy_cover_pct"].mean(), cells["impervious_pct"].mean(),
    )
    return cells


def _apply_landcover_attributes(
    sup: pd.DataFrame, landcover: pd.DataFrame,
) -> pd.DataFrame:
    """Overlay measured land cover onto the shared support frame.

    Applied before the per-hazard frames are derived, so wind and wind fatigue
    both read the same measured roughness class rather than each deriving one
    from the mock.

    Cells with no classified pixel keep the mock class: they are open ocean
    outside the NLCD extent, and a null class must not be read as water, which
    is a real class with a real roughness.
    """
    if landcover.empty:
        return sup
    out = sup.copy()
    measured = out["h3_index_res9"].map(
        dict(zip(landcover["h3_index"], landcover["nlcd_class"])),
    )
    out["nlcd_class"] = measured.fillna(out["nlcd_class"]).astype(int)
    # Measured percentages replace the per-class constants downstream.
    for column in ("canopy_cover_pct", "impervious_pct", "nlcd_class_fraction"):
        if column in landcover.columns:
            out[f"nlcd_{column}"] = out["h3_index_res9"].map(
                dict(zip(landcover["h3_index"], landcover[column])),
            )
    for group in _nlcd.CLASS_GROUPS:
        name = f"{group}_fraction"
        out[f"nlcd_{name}"] = out["h3_index_res9"].map(
            dict(zip(landcover["h3_index"], landcover[name])),
        )
    logger.info(
        "  landcover: %d of %d cells got a measured NLCD class",
        int(out["h3_index_res9"].isin(set(landcover["h3_index"])).sum()),
        len(out),
    )
    return out


def _coast_layer(
    state: StateBBox, hex_grid: pd.DataFrame, cache: SourceCache,
) -> pd.DataFrame:
    """Real per-cell distance and bearing to the ocean, or an empty frame.

    ``distance_to_coast_km`` is the primary spatial driver of the salt-spray
    model and of the marine term in corrosion, and until this layer existed it
    was swept synthetically - which meant neither model could be compared
    against an observed deposition field at all, because the quantity that
    sets the answer was invented.

    The coastline layer is ocean-only, and that is asserted rather than
    assumed: the Great Lakes are fresh water and generate no sea salt, so lake
    shorelines would hand a marine chloride source to cells a thousand
    kilometres inland. See
    :func:`~hazard_platform.sources.coastline.assert_ocean_only`.

    Never fatal, as with the terrain, conductor and soils layers: a run with
    no cache and no network must still produce hazards, on the swept distance,
    with a warning rather than a traceback.
    """
    from hazard_platform.sources.coastline import (
        assert_ocean_only,
        fetch_coastline,
    )

    cells = hex_grid[["h3_index_res9", "centroid_lat", "centroid_lon"]].rename(
        columns={"h3_index_res9": "h3_index"},
    ).drop_duplicates("h3_index")
    try:
        coast = fetch_coastline(
            cache_dir=cache.root / "coastline",
            bbox=(state.min_lat, state.max_lat, state.min_lon, state.max_lon),
        )
        assert_ocean_only(coast)
        lat = cells["centroid_lat"].to_numpy(dtype=float)
        lon = cells["centroid_lon"].to_numpy(dtype=float)
        out = cells[["h3_index"]].copy()
        out["distance_to_coast_km"] = coast.distance_km(lat, lon)
        out["coast_bearing_deg"] = coast.bearing_deg(lat, lon)
    except Exception as exc:  # never fatal, see the docstring
        logger.warning(
            "coast layer unavailable (%s: %s); falling back to swept distance",
            type(exc).__name__, exc,
        )
        return pd.DataFrame()
    logger.info(
        "coast: %d cells, distance %.1f-%.1f km (median %.1f)",
        len(out), out["distance_to_coast_km"].min(),
        out["distance_to_coast_km"].max(),
        out["distance_to_coast_km"].median(),
    )
    return out


def _soils_layer(
    state: StateBBox, hex_grid: pd.DataFrame, cache: SourceCache,
) -> pd.DataFrame:
    """Real per-cell soil properties from SSURGO, or an empty frame.

    Four hazards read soils: frost heave needs silt and clay for frost
    susceptibility - its triad rests on a frost-susceptible soil - wet-dry needs
    clay for shrink-swell, soil saturation needs available water capacity, and
    flood needs the hydrologic soil group.

    Flood's HSG is the reason this matters most. It was derived from clay
    percentage, and measured against SSURGO on 841 Rhode Island land cells that
    proxy is **right 21 % of the time**. Because the soils here are sandy - clay
    averages 5 % - the proxy calls almost everything group A, free-draining;
    the real distribution is B 283, D 262, C 106, A 174. **262 cells the proxy
    calls A are really D**, the most runoff-prone class, because HSG accounts
    for depth to restrictive layer and depth to water table, so sandy soil over
    a shallow water table is D with no clay in it at all. The AWC proxy is
    similarly low: 103 mm against a real 259, with its 250 mm cap exceeded in
    308 of 841 cells.

    Never fatal, as with the terrain and conductor layers.
    """
    cells = hex_grid[["h3_index_res9", "centroid_lat", "centroid_lon"]].rename(
        columns={"h3_index_res9": "h3_index"},
    )
    root = cache.root / "soils"
    try:
        soils = _sda_cell_soils(
            cells,
            mukey_cache=root / f"ssurgo_mukeys_{state.code.lower()}.json",
            property_cache=root / f"ssurgo_props_{state.code.lower()}.json",
        )
    except Exception as exc:  # never fatal, see the docstring
        logger.warning(
            "soils layer unavailable (%s: %s); falling back to mock soils",
            type(exc).__name__, exc,
        )
        return pd.DataFrame()
    if soils.empty:
        logger.warning("no SSURGO map units found for %s", state.code)
        return soils
    logger.info(
        "soils: %d cells mapped, %d with horizon data, %d map units",
        len(soils), int(soils["has_soil_data"].sum()), soils["mukey"].nunique(),
    )
    return soils


def _apply_soil_attributes(
    sup: pd.DataFrame, soils: pd.DataFrame,
) -> pd.DataFrame:
    """Overlay measured soil properties onto the shared support frame.

    Applied before the per-hazard frames derive from it, so flood, soil,
    frost_heave, wet_dry and drought all read the same measured soil.

    Cells without horizon data keep the mock values. Those are water and some
    urban map units - 16 % of Rhode Island land cells - and a null clay fraction
    must not be read as zero clay.
    """
    if soils.empty:
        return sup
    usable = soils[soils["has_soil_data"]]
    if usable.empty:
        return sup
    out = sup.copy()
    for target, source in (
        ("clay_pct", "clay_pct"), ("silt_pct", "silt_pct"),
        ("sand_pct", "sand_pct"),
    ):
        measured = out["h3_index_res9"].map(
            dict(zip(usable["h3_index"], usable[source])),
        )
        out[target] = measured.fillna(out[target])
    # Carried through so the per-hazard builders can use the REAL class and
    # capacity instead of deriving a proxy from clay percentage.
    for column in (
        "hydgrp", "hydgrp_design", "drainagecl", "awc_mm", "hsg_runoff_index",
    ):
        # A caller may hand over a frame from an older reader that lacks one of
        # these; a missing column is a column with no measurement, not a crash.
        if column not in usable.columns:
            continue
        out[f"ssurgo_{column}"] = out["h3_index_res9"].map(
            dict(zip(usable["h3_index"], usable[column])),
        )
    logger.info(
        "  soils: %d of %d cells got measured clay/silt/sand",
        int(out["h3_index_res9"].isin(set(usable["h3_index"])).sum()), len(out),
    )
    return out


def _apply_conductor_attributes(
    frames: dict[str, pd.DataFrame], conductor: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """Overlay measured conductor attributes onto the support frames.

    Cells with no transmission line keep the configured default, and are
    flagged rather than dropped: dropping them would change which cells
    appear in the gold tables, and HIFLD covers TRANSMISSION only - the
    distribution network that blankets the rest of the state is not in it, so
    "no conductor here" is a statement about transmission, not about wires.
    """
    if conductor.empty:
        return frames
    bearing = dict(zip(conductor["h3_index"], conductor["line_bearing_deg"]))
    km = dict(zip(conductor["h3_index"], conductor["conductor_km"]))
    out = {}
    for key, frame in frames.items():
        if "line_bearing_deg" not in frame.columns:
            out[key] = frame
            continue
        updated = frame.copy()
        measured = updated["h3_index_res9"].map(bearing)
        updated["line_bearing_deg"] = measured.fillna(
            updated["line_bearing_deg"],
        )
        updated["conductor_km"] = updated["h3_index_res9"].map(km).fillna(0.0)
        matched = int(measured.notna().sum())
        logger.info(
            "  %s: %d of %d cells got a measured bearing",
            key, matched, len(updated),
        )
        out[key] = updated
    return out


def _mock_support_frames(
    domain: DomainConfig,
    hex_grid: pd.DataFrame,
    measured_terrain: pd.DataFrame | None = None,
    measured_soils: pd.DataFrame | None = None,
    measured_landcover: pd.DataFrame | None = None,
    *,
    use_routed_flow: bool = False,
) -> dict[str, pd.DataFrame]:
    """Build per-hazard support frames using the existing mock generators.

    Generators return positional frames keyed by row order against the input
    grid; this function attaches their value columns back to ``hex_grid``
    rows in order and derives the per-hazard columns each pipeline reads.
    """
    from hazard_platform.mock import (
        generate_mock_coast,
        generate_mock_landcover,
        generate_mock_soils,
        generate_mock_terrain,
    )

    terrain = generate_mock_terrain(hex_grid, domain).reset_index(drop=True)
    landcover = generate_mock_landcover(hex_grid, domain).reset_index(drop=True)
    coast = generate_mock_coast(hex_grid, domain).reset_index(drop=True)
    soils = generate_mock_soils(hex_grid, domain).reset_index(drop=True)

    base = hex_grid[["h3_index_res9", "centroid_lat", "centroid_lon"]].reset_index(drop=True)
    sup = pd.concat(
        [
            base,
            terrain[["elevation_m", "slope_deg", "aspect_deg"]],
            landcover[["nlcd_class", "canopy_cover_pct"]],
            coast[["distance_to_coast_km", "coastal_exposure_index"]],
            soils[["texture_class", "clay_pct", "sand_pct", "silt_pct"]],
        ],
        axis=1,
    )
    # Real elevation and slope replace the mock ones HERE, on the shared frame,
    # before the per-hazard frames are derived from it - so flood, soil,
    # frost_heave, drought and wind all read the same measured terrain.
    sup = _apply_terrain_attributes(
        sup, pd.DataFrame() if measured_terrain is None else measured_terrain,
    )
    sup = _apply_soil_attributes(
        sup, pd.DataFrame() if measured_soils is None else measured_soils,
    )
    sup = _apply_landcover_attributes(
        sup, pd.DataFrame() if measured_landcover is None else measured_landcover,
    )

    # Wind support
    wind = sup.copy()
    wind["z0_m"] = wind["nlcd_class"].map(NLCD_Z0_M).fillna(0.3)
    wind["marine_exposure"] = (
        (30.0 / wind["distance_to_coast_km"].clip(lower=1.0)).clip(upper=1.0)
    )
    wind["gust_factor"] = 1.7

    # Drought support
    drought = sup.copy()
    drought["clay_fraction"] = (drought["clay_pct"] / 100.0).clip(0.05, 0.5)
    drought["ra_mj_m2_day"] = 25.0  # latitude-invariant proxy

    # Soil saturation support — derive from texture/drainage proxies.
    soil_sup = sup.copy()
    soil_sup["runoff_coefficient"] = (sup["clay_pct"] / 100.0).clip(0.1, 0.7)
    soil_sup["infiltration_capacity_mm_hr"] = (sup["sand_pct"] / 5.0).clip(2.0, 25.0)
    soil_sup["drainage_factor"] = 0.5
    soil_sup["storage_capacity_mm"] = 50.0 + sup["silt_pct"]
    soil_sup["surface_wetness_index"] = 0.4
    soil_sup["lateral_redistribution_factor"] = 0.2

    # Corrosion support
    corrosion_sup = base.copy()
    corrosion_sup["marine_exposure_index"] = wind["marine_exposure"]

    # Flood support — terrain routing + soil hydrologic group.
    flood_sup = sup.copy()
    # NRCS hydrologic soil group proxied from clay content until a real
    # gSSURGO HSG attribute is ingested: sandier soils infiltrate (A),
    # clayey soils shed (D).
    clay_pct = sup["clay_pct"]
    # Real SSURGO class where we have it, the clay proxy only as a fallback.
    # The proxy is right 21 % of the time (measured on 841 RI land cells): HSG
    # accounts for depth to restrictive layer and to water table, so sandy soil
    # over a shallow water table is group D with almost no clay, and the proxy
    # calls it A - free-draining - understating runoff badly.
    proxy_hsg = np.select(
        [clay_pct < 10.0, clay_pct < 20.0, clay_pct < 35.0],
        ["A", "B", "C"],
        default="D",
    )
    # The DESIGN class, not the raw one: flood's hsg_to_base holds only
    # A/B/C/D, so a dual "A/D" would miss it and take base_default 0.30 in
    # place of D's 0.55 - see sources.soils.design_hydgrp.
    if "ssurgo_hydgrp_design" in sup.columns:
        flood_sup["hsg"] = sup["ssurgo_hydgrp_design"].fillna(
            pd.Series(proxy_hsg, index=sup.index),
        )
    elif "ssurgo_hydgrp" in sup.columns:
        flood_sup["hsg"] = sup["ssurgo_hydgrp"].fillna(pd.Series(proxy_hsg, index=sup.index))
    else:
        flood_sup["hsg"] = proxy_hsg
    # Available water capacity: measured where SSURGO has it. The silt proxy
    # below averages 103 mm against a real 259, and its 250 mm cap was exceeded
    # in 308 of 841 cells.
    proxy_awc = (50.0 + sup["silt_pct"] * 2.0).clip(40.0, 250.0)
    flood_sup["awc_mm"] = (
        sup["ssurgo_awc_mm"].fillna(proxy_awc)
        if "ssurgo_awc_mm" in sup.columns else proxy_awc
    )
    # Flow accumulation. The proxy below is a monotone function of elevation
    # and slope - gentle low-lying cells are assumed to collect more upslope
    # area - so it contains no drainage information: no basin, no channel, no
    # convergence. ``sources.dem`` now routes D8 flow over a
    # depression-filled DEM and reports the real thing.
    #
    # The routed value is NOT substituted by default, and the reason is
    # calibration rather than confidence. The two quantities live on different
    # scales - the proxy is clipped to [1, 500] "arbitrary units" while a
    # routed count reaches six figures in a channel - and the flood index
    # compares the TWI derived from it against ``cfg.terrain.twi_reference``,
    # a threshold tuned against the proxy. Swapping the input silently shifts
    # every TWI by a large constant and quietly retunes a calibrated index.
    # So the routed column rides along under its own name for analysis and
    # validation, and the switch is explicit.
    elev = sup["elevation_m"]
    elev_ref = float(elev.mean())
    flood_sup["reference_elevation_m"] = elev_ref
    relief_rank = (elev_ref - elev).clip(lower=0.0) / max(
        float(elev.std() or 1.0), 1.0,
    )
    flood_sup["flow_accumulation_proxy"] = (
        10.0 + 40.0 * relief_rank / (1.0 + sup["slope_deg"].clip(lower=0.0))
    ).clip(1.0, 500.0)
    routed = sup.get("flow_accumulation_dem")
    if use_routed_flow and routed is not None and routed.notna().any():
        flood_sup["flow_accumulation"] = routed.fillna(
            flood_sup["flow_accumulation_proxy"],
        )
        logger.info(
            "  flood: using ROUTED flow accumulation on %d cells "
            "(median %.0f cells against a proxy median of %.0f) - the TWI "
            "reference in the flood config was tuned on the proxy and needs "
            "revalidating",
            int(routed.notna().sum()), float(routed.median()),
            float(flood_sup["flow_accumulation_proxy"].median()),
        )
    else:
        flood_sup["flow_accumulation"] = flood_sup["flow_accumulation_proxy"]
        if routed is not None and routed.notna().any():
            logger.info(
                "  flood: proxy flow accumulation retained (median %.0f); the "
                "routed DEM value is available as flow_accumulation_dem "
                "(median %.0f) - pass use_routed_flow=True to switch",
                float(flood_sup["flow_accumulation_proxy"].median()),
                float(routed.median()),
            )

    # Frost heave support — soil texture drives ice lensing, terrain drives
    # the water supply to the freezing front.
    frost_sup = sup.copy()
    # Silt is the dominant frost-susceptibility term (Casagrande): fine
    # enough for cryosuction, permeable enough to actually feed a lens.
    frost_sup["silt_fraction"] = (sup["silt_pct"] / 100.0).clip(0.0, 0.9)
    frost_sup["clay_fraction"] = (sup["clay_pct"] / 100.0).clip(0.0, 0.6)
    frost_sup["awc_mm"] = flood_sup["awc_mm"]
    frost_sup["flow_accumulation"] = flood_sup["flow_accumulation"]
    frost_sup["z0_m"] = wind["z0_m"]
    frost_sup["land_cover_modifier"] = 0.0
    # Drainage limitation stands in for the soil-state engine output until
    # that table is wired: clayey, flat cells shed meltwater worst, which
    # is what drives spring thaw weakening.
    frost_sup["drainage_limitation"] = (
        0.3 * (sup["clay_pct"] / 100.0).clip(0.0, 1.0)
        + 0.7 * (1.0 - (sup["slope_deg"] / 15.0).clip(0.0, 1.0))
    ).clip(0.0, 1.0)
    frost_sup["ra_mj_m2_day"] = 20.0

    # Wet-dry cycling support — clay drives expansiveness, AWC buffers the
    # swing, canopy moderates the surface drying half.
    wet_dry_sup = sup.copy()
    wet_dry_sup["clay_fraction"] = (sup["clay_pct"] / 100.0).clip(0.0, 0.7)
    wet_dry_sup["awc_mm"] = flood_sup["awc_mm"]
    # Measured NLCD tree-canopy cover where the layer reached this cell,
    # falling back to the per-class proxy where it did not. Forested classes
    # retain surface moisture and damp the drying half of a cycle.
    canopy_proxy = wet_dry_sup["nlcd_class"].map(NLCD_CANOPY_FRACTION).fillna(0.2)
    if "nlcd_canopy_cover_pct" in wet_dry_sup.columns:
        wet_dry_sup["canopy_fraction"] = (
            (wet_dry_sup["nlcd_canopy_cover_pct"] / 100.0)
            .clip(0.0, 1.0).fillna(canopy_proxy)
        )
    else:
        wet_dry_sup["canopy_fraction"] = canopy_proxy
    wet_dry_sup["ra_mj_m2_day"] = 22.0

    # Salt spray support — the onshore gate needs a coastline BEARING, not
    # just a distance, and the bearing is the more consequential of the two.
    salt_sup = sup.copy()
    salt_sup["distance_to_coast_km"] = sup["distance_to_coast_km"].clip(lower=0.0)
    # Bearing proxy: no coastline geometry is wired yet, so this points at
    # the domain's seaward side (the mean bearing from each cell toward the
    # lowest-elevation, nearest-coast quadrant). Replace once
    # foundation.spatial emits a real nearest-coast bearing — a wrong
    # bearing is worse than a wrong distance here, because it gates
    # everything rather than scaling it.
    salt_sup["coast_bearing_deg"] = _coast_bearing_proxy(sup)
    salt_sup["fetch_km"] = 50.0
    # The modal class can only ever say water or not-water. The measured
    # class mix gives the actual within-cell fraction, which is what the
    # marine-exposure term wants.
    water_proxy = _terrain_kernels.open_water_fraction_from_nlcd(
        sup["nlcd_class"].to_numpy(),
    )
    if "nlcd_water_fraction" in sup.columns:
        salt_sup["open_water_fraction"] = (
            sup["nlcd_water_fraction"].fillna(pd.Series(water_proxy, index=sup.index))
        )
    else:
        salt_sup["open_water_fraction"] = water_proxy
    salt_sup["wind_exposure"] = wind["marine_exposure"]
    salt_sup["canopy_fraction"] = wet_dry_sup["canopy_fraction"]

    # Wind fatigue support — roughness is the key term, and it works the
    # OPPOSITE way from the Wind Loading model: high z0 raises turbulence,
    # which breaks up coherent vortex shedding and protects the conductor.
    wind_fatigue_sup = sup.copy()
    wind_fatigue_sup["z0_m"] = wind["z0_m"]
    # Conductor properties are asset attributes, not terrain. Until an asset
    # registry is wired these are fleet-typical constants, so the spatial
    # pattern in this hazard comes entirely from roughness and wind.
    wind_fatigue_sup["conductor_diameter_m"] = 0.028
    wind_fatigue_sup["damping_index"] = 0.3

    # Thermal sag support — this hazard is driven almost entirely by ASSET
    # attributes (span, attachment height, design clearance, loading) rather
    # than by terrain, and no asset registry is wired yet. The values below
    # are fleet-typical constants, so the spatial pattern here comes only
    # from weather. That makes span/height/current the DOMINANT uncertainty
    # for this hazard, more than any met input: geometry decides whether a
    # given conductor temperature is harmless or a clearance violation.
    #
    # Span and attachment height must be set as a coherent PAIR - a long
    # span on a low structure is not a buildable configuration and would
    # report every cell as already violating before any heating.
    thermal_sag_sup = sup.copy()
    thermal_sag_sup["span_m"] = 250.0
    thermal_sag_sup["attachment_height_m"] = 18.0
    thermal_sag_sup["design_clearance_m"] = 7.0
    thermal_sag_sup["conductor_diameter_m"] = 0.028
    thermal_sag_sup["current_a"] = 500.0
    # Line bearing proxy: no circuit geometry is ingested, so assume
    # east-west. Orientation matters because a crosswind cools far better
    # than a parallel one, and two identical circuits can run tens of
    # degrees apart on this alone.
    thermal_sag_sup["line_bearing_deg"] = 90.0

    # Galloping support — the only hazard needing BOTH conductor geometry
    # and line orientation, because amplitude scales with span while the
    # phase spacing it has to close does not, and only the crosswind
    # component excites the motion. Asset attributes again, so constants
    # until a registry exists; span/sag/spacing are set as a coherent set
    # for a typical distribution line.
    galloping_sup = sup.copy()
    galloping_sup["span_m"] = 250.0
    galloping_sup["sag_fraction"] = 0.025
    galloping_sup["phase_spacing_m"] = 4.0
    galloping_sup["line_bearing_deg"] = 90.0
    # Shelter comes from the FOUNDATION exposure kernel with the terrain
    # engine's own config, rather than a hand-rolled roughness proxy, so
    # galloping shelter and the terrain gold agree by construction.
    _terr_cfg = TerrainFoundationConfig()
    galloping_sup["wind_exposure"] = _terrain_kernels.wind_exposure(
        sup["slope_deg"].to_numpy(dtype=float),
        sup["aspect_deg"].to_numpy(dtype=float),
        sup["nlcd_class"].to_numpy(),
        _terrain_kernels.coastal_exposure(
            sup["distance_to_coast_km"].to_numpy(dtype=float),
            _terr_cfg.coastal_decay_lambda_km_inv,
        ),
        nlcd_cover_exposure=_terr_cfg.wind_exposure_by_nlcd,
        default_cover_exposure=_terr_cfg.wind_exposure_default,
        prevailing_wind_direction_deg=_terr_cfg.prevailing_wind_direction_deg,
        w_slope=_terr_cfg.wind_exposure_weight_slope,
        w_aspect=_terr_cfg.wind_exposure_weight_aspect,
        w_cover=_terr_cfg.wind_exposure_weight_cover,
        w_coastal=_terr_cfg.wind_exposure_weight_coastal,
    )

    return {
        "wind": wind,
        "drought": drought,
        "soil": soil_sup,
        "corrosion": corrosion_sup,
        "flood": flood_sup,
        "frost_heave": frost_sup,
        "wet_dry": wet_dry_sup,
        "salt_spray": salt_sup,
        "wind_fatigue": wind_fatigue_sup,
        "thermal_sag": thermal_sag_sup,
        "galloping": galloping_sup,
        "plain": hex_grid,  # ice / snow / thermal expect the bare grid
    }


def _coast_bearing_proxy(sup: pd.DataFrame) -> pd.Series:
    """Bearing from each cell toward the nearest coast, in degrees.

    Placeholder geometry: points each cell at the centroid of the domain's
    most coastal decile (nearest to the sea by the ingested
    distance-to-coast field). That is a crude single-direction assumption
    and is the dominant uncertainty in the salt-spray onshore gate — a real
    nearest-coast bearing from foundation.spatial should replace it.
    """
    coastal = sup.nsmallest(max(len(sup) // 10, 1), "distance_to_coast_km")
    target_lat = float(coastal["centroid_lat"].mean())
    target_lon = float(coastal["centroid_lon"].mean())
    d_lat = target_lat - sup["centroid_lat"]
    # Longitude degrees shrink with latitude; use the mean for the proxy.
    d_lon = (target_lon - sup["centroid_lon"]) * np.cos(
        np.deg2rad(float(sup["centroid_lat"].mean())),
    )
    bearing = np.degrees(np.arctan2(d_lon, d_lat)) % 360.0
    return bearing


#: Deposition year for the NADP surfaces. Annual grids, so this is the
#: reference year rather than a per-day value; 2019 is the last year before
#: the pandemic-era emissions dip.
NADP_DEPOSITION_YEAR = 2019


def _sample_deposition(
    lats: np.ndarray, lons: np.ndarray, root: Path,
) -> tuple[np.ndarray | None, np.ndarray | None, str]:
    """Chloride and SO2-equivalent deposition, from the best source reachable.

    Returns ``(chloride, so2_equivalent, source_name)`` in mg/(m^2 day), or
    ``(None, None, ...)`` when nothing is reachable. Tiers are tried in order
    and the one used is returned so the caller can name it: a run that quietly
    fell back to wet-only would report ISO 9223 categories that are a floor
    while looking identical to one that did not.
    """
    try:
        chloride = _tdep.fetch_tdep_grid(
            _tdep.CHLORIDE_TOTAL, NADP_DEPOSITION_YEAR,
            cache_dir=root / "tdep",
        )
        sulfur = _tdep.fetch_tdep_grid(
            _tdep.SULFUR_TOTAL, NADP_DEPOSITION_YEAR, cache_dir=root / "tdep",
        )
    except Exception as exc:
        logger.warning(
            "TDep total deposition unavailable (%s: %s); falling back to NTN "
            "wet deposition, which understates total most on the coast",
            type(exc).__name__, exc,
        )
    else:
        return (
            _tdep.mg_m2_day(chloride.sample_points(lats, lons)),
            # NOT the NTN stoichiometry: TDep's total is elemental sulfur
            # while NTN measures the sulfate ion.
            _tdep.sulfur_dioxide_mg_m2_day(sulfur.sample_points(lats, lons)),
            "NADP TDep total",
        )

    try:
        chloride = _nadp.fetch_deposition_grid(
            _nadp.CHLORIDE, NADP_DEPOSITION_YEAR, cache_dir=root / "nadp",
        )
        sulfate = _nadp.fetch_deposition_grid(
            _nadp.SULFATE, NADP_DEPOSITION_YEAR, cache_dir=root / "nadp",
        )
    except Exception as exc:  # never fatal, as with every other real layer
        logger.warning(
            "NADP deposition unavailable (%s: %s); corrosion falls back to "
            "constant chemistry", type(exc).__name__, exc,
        )
        return None, None, "constant"
    return (
        _nadp.chloride_mg_m2_day(chloride.sample_points(lats, lons)),
        _nadp.sulfur_dioxide_mg_m2_day(sulfate.sample_points(lats, lons)),
        "NADP NTN wet",
    )


def _chem_frame_from_met(
    met: pd.DataFrame, *, cache: SourceCache | None = None,
) -> pd.DataFrame:
    """Deposition chemistry, measured where NADP reaches and constant elsewhere.

    The constants below were the ONLY chemistry this platform had, and they made
    the exposed ISO 9223 corrosion rate nearly degenerate: with sulfur and
    chloride pinned, the rate moved only with humidity and temperature and could
    express 3.5 % of the real corrosivity span, with no marine, industrial or
    urban gradient. They remain as the offline fallback.

    Three tiers, best first, each one logged so a run says which it used:

    1.  **NADP TDep total deposition** (``cl_tw``, ``s_tw``), which is what
        ISO 9223 actually asks for - wet plus dry. Note ``s_tw`` is elemental
        sulfur, not sulfate: there IS no ``so4_tw``, and applying NTN's
        sulfate stoichiometry to it would understate sulfur threefold.
    2.  **NTN wet deposition**, if TDep is unreachable. This is a direct
        measurement but of only one arm, so wet-only understates total
        deposition - by a measured 8.4 % of total chloride across CONUS,
        rising to 20.0 % within 25 km of the coast, and 27.6 % for sulfur.
        The omission grows toward the coast, which is where corrosivity is
        highest. Categories built on this tier are a floor.
    3.  **Constants**, offline.

    TDep is a measurement-model fusion rather than a measurement - its dry arm
    is CMAQ bias-adjusted toward CASTNET - so tier 1 trades a weaker
    provenance for the right quantity. That is the correct trade here, because
    ISO 9223's dose-response was fitted against total deposition, and feeding
    it wet-only is a units error dressed as conservatism. The fusion is
    anchored: TDep's own wet arm agrees with NTN's to log-log r = 0.983 and a
    median ratio of 0.994 over 74 CASTNET sites.

    Still annual either way, so every day of a run gets that year's value;
    there is no seasonal cycle in deposition here.

    The measured fields are written to their own ``iso_*`` columns rather than
    overwriting the loading inputs, because the loading blend mixes deposition
    with a concentration under weights chosen for ranking, and the dose-response
    was not fitted on that.
    """
    out = met[["h3_index_res9", "date"]].copy()
    out["chloride_dry_mg_m2_day"] = 2.0
    out["chloride_wet_mg_m2_day"] = 1.0
    out["chloride_total_mg_m2_day"] = 3.0
    out["chloride_concentration_mg_l"] = 5.0
    out["sulfur_dry_mg_m2_day"] = 0.5
    out["sulfur_nitrogen_wet_mg_m2_day"] = 0.3

    if {"centroid_lat", "centroid_lon"} - set(met.columns):
        logger.warning(
            "met frame carries no centroids; NADP deposition cannot be sampled "
            "and the corrosion rate falls back to constant chemistry",
        )
        return out
    # The hazard-runner lambdas carry no cache, so fall back to the
    # configured cache root rather than refetching 2 MB grids per run.
    root = cache.root if cache is not None else default_cache_dir()
    cells = met[["h3_index_res9", "centroid_lat", "centroid_lon"]].drop_duplicates(
        "h3_index_res9",
    )
    lats = cells["centroid_lat"].to_numpy(dtype=float)
    lons = cells["centroid_lon"].to_numpy(dtype=float)

    cl_mg, s_mg, source = _sample_deposition(lats, lons, root)
    if cl_mg is None:
        return out
    by_cell_cl = dict(zip(cells["h3_index_res9"], cl_mg, strict=True))
    by_cell_s = dict(zip(cells["h3_index_res9"], s_mg, strict=True))
    out["iso_chloride_deposition_mg_m2_day"] = out["h3_index_res9"].map(by_cell_cl)
    out["iso_sulfur_dioxide_deposition_mg_m2_day"] = out["h3_index_res9"].map(
        by_cell_s,
    )
    measured = int(out["iso_chloride_deposition_mg_m2_day"].notna().sum())
    logger.info(
        "%s %d deposition: %d of %d rows measured; chloride %.3f-%.3f, "
        "SO2-equivalent %.3f-%.3f mg/m2/day",
        source, NADP_DEPOSITION_YEAR, measured, len(out),
        float(np.nanmin(cl_mg)) if measured else float("nan"),
        float(np.nanmax(cl_mg)) if measured else float("nan"),
        float(np.nanmin(s_mg)) if measured else float("nan"),
        float(np.nanmax(s_mg)) if measured else float("nan"),
    )
    return out


# ---------------------------------------------------------------------------
# Hazard runners
# ---------------------------------------------------------------------------
HAZARD_PIPELINES: list[tuple[str, str]] = [
    ("wind", "hazard_index"),
    ("drought", "drought_hazard_index"),
    ("ice", "ice_hazard_index"),
    ("snow", "snow_hazard_index"),
    ("soil", "hazard_index"),
    ("thermal", "thermal_hazard_index"),
    ("corrosion", "corrosion_hazard_index"),
    ("flood", "flood_hazard_index"),
    ("frost_heave", "frost_heave_hazard_index"),
    ("wet_dry", "wet_dry_hazard_index"),
    ("salt_spray", "salt_spray_hazard_index"),
    ("wind_fatigue", "wind_fatigue_hazard_index"),
    ("thermal_sag", "thermal_sag_hazard_index"),
    ("galloping", "galloping_hazard_index"),
]


#: The hazard sequence, as (name, runner). ONE source of truth, driven by both
#: :func:`_iter_hazards` (streaming) and :func:`_run_hazards` (dict). Each
#: runner takes the met frame, the support frames, and the parent golds already
#: computed - so the order matters: wind and ice must precede their dependents.
_HAZARD_SEQUENCE: tuple[tuple[str, Callable[..., pd.DataFrame]], ...] = (
    ("wind", lambda met, sup, _p: WindHazardPipeline().run(met, sup["wind"])),
    ("drought", lambda met, sup, _p: DroughtHazardPipeline().run(met, sup["drought"])),
    ("ice", lambda met, sup, _p: IceHazardPipeline().run(met, sup["plain"])),
    ("snow", lambda met, sup, _p: SnowHazardPipeline().run(met, sup["plain"])),
    ("soil", lambda met, sup, _p: SoilHazardPipeline().run(met, sup["soil"])),
    ("thermal", lambda met, sup, _p: ThermalHazardPipeline().run(met, sup["plain"])),
    ("corrosion", lambda met, sup, _p: CorrosionHazardPipeline().run(
        met, _chem_frame_from_met(met), sup["corrosion"],
    )),
    ("flood", lambda met, sup, _p: FloodHazardPipeline().run(met, sup["flood"])),
    ("frost_heave", lambda met, sup, _p: FrostHeaveHazardPipeline().run(
        met, sup["frost_heave"],
    )),
    ("wet_dry", lambda met, sup, _p: WetDryHazardPipeline().run(met, sup["wet_dry"])),
    # Salt spray consumes the wind gold: generation goes as ~U^3.41, so it
    # wants the site-adjusted SUSTAINED speed rather than raw met wind.
    ("salt_spray", lambda met, sup, p: SaltSprayHazardPipeline().run(
        met, sup["salt_spray"], wind_gold_df=p["wind"],
    )),
    # Wind fatigue also consumes the wind gold, and also wants the sustained
    # speed: its excitation window is a narrow 1-7 m/s band, so a gust
    # multiplier would push cells out of the band entirely.
    ("wind_fatigue", lambda met, sup, p: WindFatigueHazardPipeline().run(
        met, sup["wind_fatigue"], wind_gold_df=p["wind"],
    )),
    # Thermal sag wants the sustained speed for a third reason: wind is
    # PROTECTIVE here, so a gust would UNDER-predict the hazard.
    ("thermal_sag", lambda met, sup, p: ThermalSagHazardPipeline().run(
        met, sup["thermal_sag"], wind_gold_df=p["wind"],
    )),
    # Galloping is the only hazard consuming TWO parent golds, because it is a
    # coincidence hazard: the wind gold for sustained speed, the ice gold for
    # the deposit that makes the section aerodynamically unstable. With no ice
    # there is no galloping however hard the wind blows, so it runs after both.
    ("galloping", lambda met, sup, p: GallopingHazardPipeline().run(
        met, sup["galloping"], wind_gold_df=p["wind"], ice_gold_df=p["ice"],
    )),
)


def _iter_hazards(
    met: pd.DataFrame, support: dict[str, pd.DataFrame],
) -> Iterator[tuple[str, pd.DataFrame]]:
    """Yield ``(hazard, gold)`` one at a time, retaining only the parent golds.

    This is what makes a state-year fit in memory. Holding all sixteen golds at
    once does not: measured on Rhode Island at res 8 over 365 days - 3.28 M rows
    per hazard - the dict path peaked at 25 GB RSS with 1 GB of system memory
    left, and because writing came last it had produced ZERO output when it
    died at fourteen hazards.

    Streaming keeps three frames alive rather than sixteen: the one being
    yielded, plus the wind and ice golds their dependents need. The consumer
    writes and releases each gold as it arrives, so peak memory stops growing
    with the hazard count.
    """
    parents: dict[str, pd.DataFrame] = {}
    for name, run in _HAZARD_SEQUENCE:
        logger.info("hazard: %s", name)
        gold = run(met, support, parents)
        if name in PARENT_GOLDS:
            parents[name] = gold
        yield name, gold
    parents.clear()


def _run_hazards(
    met: pd.DataFrame, support: dict[str, pd.DataFrame],
) -> dict[str, pd.DataFrame]:
    """Run every hazard and return all golds in one dict.

    Convenience over :func:`_iter_hazards` for callers that genuinely want
    every frame at once. Do NOT use it at state-year scale - see the memory
    note on the iterator.
    """
    return dict(_iter_hazards(met, support))


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------
#: Hazards whose gold another hazard consumes, so they must stay in memory until
#: their dependents have run. Everything else can be written and released as
#: soon as it is finished.
PARENT_GOLDS: tuple[str, ...] = ("wind", "ice")


def _decorate_and_write(
    golds: dict[str, pd.DataFrame],
    out_dir: Path,
    *,
    add_cumulative: bool,
    keep: tuple[str, ...] = (),
) -> list[str]:
    """Decorate, write and RELEASE each gold in turn. Returns what was written.

    Destructive by design: it pops each frame out of ``golds`` so the caller's
    reference dies with the loop iteration.

    This replaces a compute-all / decorate-all-into-a-second-dict / write-all
    sequence that could not survive a state-year. Measured on Rhode Island at
    res 8 over 365 days - 3.28 M rows per hazard, sixteen hazards - the old
    path reached **25 GB RSS with 1 GB of system memory left** and had to be
    killed during the cumulative decoration. It had written NOTHING at that
    point, because writing came last, so a run that died at 90 % produced zero
    output. Now each gold lands on disk as soon as it is ready, and the second
    dict is gone.

    ``keep`` names golds a later hazard still needs; those are written but not
    released.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[str] = []
    for hazard in list(golds):
        gold = golds[hazard] if hazard in keep else golds.pop(hazard)
        _decorate_and_write_one(
            hazard, gold, out_dir, add_cumulative=add_cumulative,
        )
        written.append(hazard)
        del gold
    return written


def _decorate_and_write_one(
    hazard: str,
    gold: pd.DataFrame,
    out_dir: Path,
    *,
    add_cumulative: bool,
) -> pd.DataFrame:
    """Decorate one gold and write it. Returns the decorated frame.

    The shared step between the streaming path in :func:`run_one_state` and the
    dict path in :func:`_decorate_and_write`, so the cumulative layer and the
    parquet naming cannot drift between them.
    """
    import hazard_platform.cumulative as cum

    # Idempotent, and done here rather than only in the dict wrapper: the
    # streaming caller has no other place to create it, and a helper that
    # cannot write where it is told is a trap for the next caller.
    out_dir.mkdir(parents=True, exist_ok=True)
    hazard_col = dict(HAZARD_PIPELINES).get(hazard)
    if add_cumulative and hazard_col and hazard_col in gold.columns:
        logger.info("cumulative: %s on %s", hazard, hazard_col)
        gold = cum.apply(gold, hazard_col=hazard_col, hazard_key=hazard)
    path = out_dir / f"{hazard}.parquet"
    gold.to_parquet(path, index=False)
    logger.info(
        "wrote %s (%d rows, %d cols)", path, len(gold), len(gold.columns),
    )
    return gold


def _decorate_with_cumulative(golds: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Append the unified cumulative-hazard layer to every gold table.

    Retained for callers that genuinely want every decorated frame in memory
    at once. A state-scale run should use :func:`_decorate_and_write`, which
    streams instead - see the memory note there.
    """
    import hazard_platform.cumulative as cum
    out: dict[str, pd.DataFrame] = {}
    col_map = dict(HAZARD_PIPELINES)
    for hazard, gold in golds.items():
        hazard_col = col_map.get(hazard)
        if hazard_col is None or hazard_col not in gold.columns:
            out[hazard] = gold
            continue
        logger.info("cumulative: %s on %s", hazard, hazard_col)
        out[hazard] = cum.apply(
            gold, hazard_col=hazard_col, hazard_key=hazard,
        )
    return out


def _write_parquets(golds: dict[str, pd.DataFrame], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for hazard, gold in golds.items():
        path = out_dir / f"{hazard}.parquet"
        gold.to_parquet(path, index=False)
        logger.info("wrote %s (%d rows, %d cols)", path, len(gold), len(gold.columns))


def _maybe_render_viz(
    golds: dict[str, pd.DataFrame], out_dir: Path,
) -> None:
    """Reuse the all-hazards viz generator's rendering pieces."""
    from hazard_platform.viz import interactive as viz

    html_dir = out_dir / "viz"
    html_dir.mkdir(parents=True, exist_ok=True)
    label_for_col = {h: c for h, c in HAZARD_PIPELINES}

    for hazard, gold in golds.items():
        col = label_for_col.get(hazard)
        if col is None or col not in gold.columns:
            continue
        fig = viz.choropleth(
            gold, value_col=col, aggregate="mean",
            title=f"{hazard.title()} hazard (mean)",
        )
        fig.write_html(html_dir / f"{hazard}_choropleth.html", include_plotlyjs="cdn")
        ts = viz.time_series(
            gold, value_cols=[col],
            confidence_col="confidence_score" if "confidence_score" in gold.columns else None,
            title=f"{hazard.title()} time series",
        )
        ts.write_html(html_dir / f"{hazard}_time_series.html", include_plotlyjs="cdn")

    # Multi-hazard compare
    compare_dfs = {h: g for h, g in golds.items() if label_for_col.get(h) in g.columns}
    compare = viz.multi_hazard_compare(
        compare_dfs,
        value_col_by_hazard={h: label_for_col[h] for h in compare_dfs},
        title="All hazards — daily mean",
    )
    compare.write_html(html_dir / "multi_hazard_compare.html", include_plotlyjs="cdn")
    logger.info("viz: wrote %d HTML files to %s", len(list(html_dir.glob("*.html"))), html_dir)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--state", "--states", dest="states", default="RI",
        help="State code(s), e.g. RI, or PA,KY,RI,VA",
    )
    p.add_argument("--days", type=int, default=365)
    p.add_argument(
        "--end-date", type=datetime.date.fromisoformat,
        default=datetime.date(2020, 12, 31),
        help="Inclusive end date of the run; ``--days`` of history are pulled.",
    )
    p.add_argument(
        "--h3-resolution", type=int, default=None,
        help="Override the auto-picked H3 resolution; 10 = 70 m hex.",
    )
    p.add_argument(
        "--max-cells", type=int, default=None,
        help="Cap the canonical grid to the first N cells (for fast smoke tests).",
    )
    p.add_argument(
        "--cache-dir", type=Path, default=None,
        help="Override cache directory (default: $HZRD_CACHE_DIR).",
    )
    p.add_argument(
        "--output-dir", type=Path,
        default=Path(os.environ.get("HZRD_OUT_DIR", "out")),
    )
    p.add_argument("--no-viz", action="store_true")
    p.add_argument(
        "--no-cumulative", action="store_true",
        help="Skip the cumulative-hazard decoration of each gold table.",
    )
    return p.parse_args(argv)


def run_one_state(
    state: StateBBox,
    *,
    start: datetime.date,
    end: datetime.date,
    h3_resolution: int,
    cache: SourceCache,
    output_dir: Path,
    max_cells: int | None,
    render_viz: bool,
    add_cumulative: bool = True,
) -> None:
    """Run the full pipeline chain for one state."""
    logger.info(
        "STATE %s: %s..%s, h3 res-%d", state.code, start, end, h3_resolution,
    )
    domain = _domain_from_state(state, h3_resolution)
    hex_grid = _build_canonical_grid(domain, h3_resolution)
    if max_cells is not None:
        hex_grid = hex_grid.head(max_cells).reset_index(drop=True)
    logger.info("canonical grid: %d cells", len(hex_grid))

    request = ReadRequest(state=state, start=start, end=end)
    met = GridMETReader(cache=cache).read(request)
    logger.info("gridMET: %d rows (cells x days)", len(met))

    joined = _join_met_to_hex(met, hex_grid)
    logger.info("joined hex+met: %d rows", len(joined))

    terrain = _terrain_layer(state, h3_resolution, cache)
    soils = _soils_layer(state, hex_grid, cache)
    landcover = _landcover_layer(state, h3_resolution, cache)
    support = _mock_support_frames(
        domain, hex_grid, measured_terrain=terrain, measured_soils=soils,
        measured_landcover=landcover,
    )
    conductor = _conductor_layer(state, h3_resolution, cache)
    support = _apply_conductor_attributes(support, conductor)
    state_out = output_dir / state.code
    # Stream: compute, decorate, write and RELEASE one hazard at a time, so
    # peak memory stops growing with the hazard count. Rendering is the one
    # step that genuinely needs every frame at once, so it - and only it -
    # accumulates them; that is why --no-viz is what makes a state-year fit.
    rendered: dict[str, pd.DataFrame] = {}
    for hazard, gold in _iter_hazards(joined, support):
        decorated = _decorate_and_write_one(
            hazard, gold, state_out, add_cumulative=add_cumulative,
        )
        if render_viz:
            rendered[hazard] = decorated
    if render_viz:
        _maybe_render_viz(rendered, state_out)


def main(argv: list[str] | None = None) -> int:
    """Entrypoint for the container / CLI."""
    args = _parse_args(argv)
    states = [bbox_for_state(s.strip()) for s in args.states.split(",") if s.strip()]
    cache = SourceCache(args.cache_dir) if args.cache_dir else SourceCache(default_cache_dir())
    end = args.end_date
    start = end - datetime.timedelta(days=args.days - 1)

    for state in states:
        h3_res = args.h3_resolution or recommend_h3_resolution(state)
        run_one_state(
            state,
            start=start, end=end,
            h3_resolution=h3_res,
            cache=cache,
            output_dir=args.output_dir,
            max_cells=args.max_cells,
            render_viz=not args.no_viz,
            add_cumulative=not args.no_cumulative,
        )

    logger.info("done. outputs at %s", args.output_dir.resolve())
    return 0


if __name__ == "__main__":
    sys.exit(main())
