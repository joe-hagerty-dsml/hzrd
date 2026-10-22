"""Measured terrain for a validation footprint, instead of a linspace sweep.

Why this exists
---------------

``examples/validate_wind_asos.py`` said it plainly in its own docstring:
"Terrain is left at the pipeline's defaults". So every county in that
footprint had ``slope_deg = 0``, ``z0_m = 0.1`` and sat a default 50 km
from the coast. ``examples/generate_all_hazards.py`` swept
``slope_deg = linspace(0.5, 4.5)`` and a ``distance_to_coast_km`` derived
from a formula fitted to Rhode Island's longitude - which is meaningless
in Colorado, where it returns a distance of 1 km for a county 1,129 km
from the ocean.

That made two of the wind hazard's exposure terms unmeasurable:

- the roughness correction needs ``z0_m`` to VARY between cells, or it is
  a global rescale and AUC cannot see it;
- the coastal amplification's direction gate needs a real
  ``nearest_coast_bearing_deg``, and on a swept footprint there is none,
  so it falls back to treating every wind as onshore.

``real_support.load`` already fetches measured layers, but its
``state_code`` defaults to ``"RI"`` and ``generate_all_hazards`` never
passes anything else - so a ten-state footprint silently kept its swept
values, because ``overlay`` leaves cells the readers did not reach alone.

What is measured here, and what is not
--------------------------------------

Being specific matters more than the total, because the two halves have
very different resolution:

``distance_to_coast_km``, ``nearest_coast_bearing_deg``
    MEASURED PER CELL, from the cached Natural Earth ocean coastline via
    :mod:`hazard_platform.sources.coastline`. Ocean-only - the Great
    Lakes are deliberately excluded, so a Michigan cell reports no marine
    exposure rather than inventing a sea-salt source.
``slope_deg``, ``tpi_500m``, ``roughness_m``
    MEASURED BUT COUNTY-AGGREGATED, from the 3DEP county terrain already
    computed for the terrain-v2 work. Every cell in a county gets that
    county's value.
``z0_m``
    MEASURED PER CELL from NLCD land cover, as the modal class over a
    0.04-degree box (about one gridMET cell) mapped through
    ``state_runner.NLCD_Z0_M`` - the platform's single definition of z0.
    This is the input the roughness correction needs to VARY: while it was
    uniform, correcting that factor was a global rescale and no
    rank-based metric could see it. Cached to disk, so it is 95 small WMS
    requests on a cold run and none on a warm one; where a fetch fails the
    column keeps its swept value and the run says so.

ONE OVERLAP THIS LEAVES OPEN. Measured over the footprint, 10 of the
first 49 cells come back as open water at z0 = 0.001 - the smoothest
value in the table, carrying the largest roughness amplification. All ten
sit within 1.8 km of the ocean (median 0.5 km) and none is inland, so
they are genuinely coastal cells whose 4.4 km box is mostly sea rather
than inland lakes misread as ocean. An open-water surface really is that
smooth, so the value is right.

What is not settled is whether it should then ALSO receive the coastal
amplification. ``f_r`` says the local surface is water; ``f_c`` says the
upwind fetch is marine. For a cell that IS water both are true and the
combined 1.13 x 1.3 = 1.47 on an onshore wind is plausible for an exposed
shoreline - but the two terms are describing overlapping physics, and
nothing here has measured whether the product is right or double-counted.

THE COUNTY AGGREGATION DESTROYS TPI AND THAT IS NOT A BUG IN THE DATA.
TPI is signed - positive on ridges, negative in hollows - so averaging it
over a county cancels the two against each other. Measured: the 95th
percentile of ``|tpi_500m|`` is 20.86 m over 333 individual cells and
0.61 m over 118 county means, a factor of 34. Unsigned ``slope_deg``
survives the same averaging almost untouched (median 4.13 vs 3.71).

So the topographic-position gate in
:class:`hazards.wind.config.TerrainAdjustmentConfig` CANNOT be scored on
a county footprint: position comes out near zero everywhere, which drives
the slope speed-up to 1.0. That is arguably the correct county-average
answer - crests and hollows really do cancel over a whole county - but it
means the gate needs a cell-scale label to be validated at all, and this
footprint does not have one. The coastal direction gate has no such
problem, because a county has one coastline bearing rather than a
distribution of them.

What it was worth, measured
---------------------------

Wind index on the 312,360-county-day storm-events footprint (637 wind
event-days, footprint identical before and after)::

    metric               swept   measured      delta
    auc_pooled          0.9163     0.9261    +0.0098
    ap_pooled           0.0683     0.0653    -0.0029
    auc_by_year_mean    0.9137     0.9236    +0.0098
    auc_by_state_mean   0.9191     0.9186    -0.0005

MIXED, AND THE FOLD STRUCTURE SAYS WHY. Pooled AUC and the by-YEAR fold
both rise by the same +0.0098, while the by-STATE fold - which scores
within each state and then averages - does not move at all. So the entire
gain is in CROSS-STATE ordering: measured terrain lets the model rank
California against Kansas, which a ``linspace`` over row order carried no
information to do. Within a state it adds nothing.

That is not a disappointment, it is the expected arithmetic: this terrain
is STATIC per cell, and a static term cannot reorder days within a cell at
all. The same conclusion was reached independently by
``examples/fit_terrain_v2.py``, which rejected terrain for six hazards
and recorded that county aggregation destroys terrain information rather
than the terrain being uninformative.

TWO HONEST CAVEATS. Average precision FELL by 0.0029, so the top of the
ranking - which is what a 0.2 % base rate makes decision-relevant - got
marginally worse even as the bulk ordering improved. And a pooled gain
that vanishes under a geography-controlled fold is partly the model
learning "California is windier than Kansas", which is true and useful
but is cross-sectional climatology rather than anything about a
particular day.

WHAT IS UNAMBIGUOUS is that the coastal direction gate is now live on
real data rather than falling back. Newport County, Rhode Island - coast
bearing 357.3 degrees, 1.50 km from the ocean, marine exposure 0.861 -
over 5,840 real gridMET county-days: ``coastal_factor`` spans 1.0000 to
1.2989 across 1,186 distinct values, and 45 % of days receive NO marine
bonus because the flow is offshore. Before this, all 5,840 of them took
the full amplification. Note 45 % is about half the wind rose, which is
what the geometry should give, and those days keep their wind - they
simply stop being amplified.

THE SCORE DELTA IS NOT ATTRIBUTABLE TO ONE INPUT. Three changed together -
coast distance and bearing, slope values, and the position weight that
the new TPI column activates - so +0.0098 belongs to the set, not to any
member of it. Separating them needs one run per input and is not done
here.
"""

from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

HERE = Path(__file__).parent
COAST_CACHE = HERE / "demo_outputs" / "cache" / "sources" / "coastline"
COUNTY_TERRAIN = HERE / "demo_outputs" / "terrain_v2" / "county_terrain_10m.parquet"

#: Columns taken from the county terrain artefact. ``tpi_500m`` is carried
#: even though county aggregation flattens it, because a term that cannot
#: act should be visible as a measured near-zero rather than as an absent
#: column taking the pipeline's warn-and-assume-a-crest path.
COUNTY_COLUMNS = ("slope_deg", "tpi_500m", "roughness_m")


@lru_cache(maxsize=1)
def _coastline() -> object | None:
    """The cached Natural Earth ocean coastline, or None if unavailable."""
    from hazard_platform.sources import coastline as CL

    try:
        return CL.fetch_coastline(cache_dir=COAST_CACHE)
    except Exception as error:  # offline is a normal state here
        logger.warning(
            "footprint_terrain: no coastline available (%s); coastal "
            "columns stay swept and the wind hazard will warn that it is "
            "treating every wind as onshore", error,
        )
        return None


@lru_cache(maxsize=1)
def _county_terrain() -> pd.DataFrame | None:
    """Measured 3DEP county terrain, or None if the artefact is absent."""
    if not COUNTY_TERRAIN.exists():
        logger.warning(
            "footprint_terrain: %s is missing; slope and TPI stay swept",
            COUNTY_TERRAIN.name,
        )
        return None
    frame = pd.read_parquet(COUNTY_TERRAIN)
    frame["fips"] = frame["fips"].astype(str).str.zfill(5)
    keep = ["fips", *[c for c in COUNTY_COLUMNS if c in frame.columns]]
    return frame[keep]


GAZETTEER = HERE / "demo_outputs" / "cache" / "validation" / "gaz_counties_2023.csv"


@lru_cache(maxsize=1)
def county_centroids() -> pd.DataFrame | None:
    """Cached Census county centroids, or None if not downloaded.

    Read straight from the cache rather than imported from
    ``validate_drought_usdm``, so this module stays usable from the
    dashboard scripts without pulling a validation harness in behind it.
    """
    if not GAZETTEER.exists():
        logger.warning(
            "footprint_terrain: %s is missing; county-aggregated layers "
            "are skipped and only the per-cell coast geometry applies",
            GAZETTEER.name,
        )
        return None
    frame = pd.read_csv(GAZETTEER, dtype={"fips": str})
    frame["fips"] = frame["fips"].astype(str).str.zfill(5)
    return frame[["fips", "lat", "lon"]]


def available() -> bool:
    """True when at least one measured layer can be supplied."""
    return _coastline() is not None or _county_terrain() is not None


def coast_geometry(
    latitudes: np.ndarray, longitudes: np.ndarray,
) -> pd.DataFrame:
    """Per-cell distance and bearing to the nearest OCEAN coast.

    Returns a frame of ``distance_to_coast_km`` and
    ``nearest_coast_bearing_deg``, all-NaN when no coastline is available
    so the caller can tell "far from the sea" from "not measured".
    """
    lat = np.asarray(latitudes, dtype=np.float64)
    lon = np.asarray(longitudes, dtype=np.float64)
    coast = _coastline()
    if coast is None:
        return pd.DataFrame({
            "distance_to_coast_km": np.full(len(lat), np.nan),
            "nearest_coast_bearing_deg": np.full(len(lat), np.nan),
        })
    return pd.DataFrame({
        "distance_to_coast_km": coast.distance_km(lat, lon),
        "nearest_coast_bearing_deg": coast.bearing_deg(lat, lon),
    })


#: Side of the NLCD box fetched around each point, degrees. ~4.4 km, which
#: is about one gridMET cell - the footprint whose roughness the wind at
#: that cell actually feels. A county-wide box would average a city and a
#: forest into one number.
Z0_BOX_DEG = 0.04

#: Pixels per degree for the fetched raster. 1,100 gives about 100 m,
#: close to NLCD's native 30 m after the server's own resampling and fine
#: enough that a ``Z0_BOX_DEG`` window holds a few hundred pixels. The
#: request is clamped to the WMS image cap, so a very wide footprint comes
#: back coarser rather than failing.
Z0_PX_PER_DEG = 1100.0

#: Points are bucketed onto a grid of this size before fetching, so the
#: pixel size stays pinned to ``Z0_PX_PER_DEG`` however far apart the
#: footprint's cells are. 1 degree keeps a bucket's raster near 1,100 px
#: and well inside the WMS cap.
Z0_BUCKET_DEG = 1.0

Z0_CACHE = HERE / "demo_outputs" / "cache" / "sources" / "landcover_z0.json"


def _z0_cache() -> dict[str, float]:
    import json

    if not Z0_CACHE.exists():
        return {}
    try:
        return json.loads(Z0_CACHE.read_text())
    except (OSError, ValueError):
        return {}


def _z0_cache_write(cache: dict[str, float]) -> None:
    import json

    Z0_CACHE.parent.mkdir(parents=True, exist_ok=True)
    Z0_CACHE.write_text(json.dumps(cache, sort_keys=True))


def _modal_z0(codes: np.ndarray, table: dict[int, float]) -> float:
    """Modal NLCD class of ``codes``, mapped to z0, or NaN.

    Ties break toward the LOWER class code, matching
    ``landcover.cell_landcover`` - disagreeing would give two different
    modal classes for the same pixels depending on which function asked.
    """
    codes = np.asarray(codes)
    codes = codes[np.isfinite(codes)] if codes.dtype.kind == "f" else codes
    codes = codes[codes > 0]
    if not codes.size:
        return float("nan")
    values, counts = np.unique(codes.astype(int), return_counts=True)
    best = int(values[np.lexsort((values, -counts))[0]])
    z0 = table.get(best)
    return float("nan") if z0 is None else float(z0)


def landcover_z0(
    latitudes: np.ndarray,
    longitudes: np.ndarray,
    *,
    box_deg: float = Z0_BOX_DEG,
    px_per_deg: float = Z0_PX_PER_DEG,
) -> np.ndarray:
    """Aerodynamic roughness length per point, from NLCD land cover.

    Returns metres, NaN where land cover could not be read, so a caller
    can tell an unmeasured cell from a smooth one.

    THE MODAL CLASS, MAPPED THROUGH ``state_runner.NLCD_Z0_M``. That table
    is the platform's single definition of z0 and this deliberately does
    not add a second one. A blended roughness would be more physical for a
    patchy cell - drag depends on ``ln(z/z0)``, so the area-weighted
    GEOMETRIC mean is the usual approximation, and over Marin County the
    modal evergreen forest at 1.1 m sits beside a fifth of the box in
    shrub and grass at 0.05-0.1 m. Using it anyway would mean two
    definitions of z0 in one codebase that could drift apart, which
    ``real_support`` and ``sources.landcover`` both warn about in their own
    comments. The modal class is the CONSISTENT choice, not the best one,
    and that is worth knowing when reading a z0 over mixed cover.

    ONE RASTER PER CALL, NOT ONE PER POINT. The validation harnesses hand
    this a whole county at a time - about a dozen gridMET cells inside a
    0.1-degree box - so per-point fetching meant roughly 1,140 WMS
    requests for a 95-county footprint, over boxes that overlap almost
    completely. A single raster covering all the points, sampled in a
    ``box_deg`` window around each, is one request instead of twelve for
    the same answer.

    Results are cached to disk by rounded coordinate, so a cold run pays
    for the fetch once and every later run pays nothing.
    """
    lat = np.asarray(latitudes, dtype=np.float64)
    lon = np.asarray(longitudes, dtype=np.float64)
    out = np.full(len(lat), np.nan)
    if not len(lat):
        return out

    cache = _z0_cache()
    keys = [
        f"{a:.4f},{o:.4f},{box_deg:g}" for a, o in zip(lat, lon, strict=True)
    ]
    todo = [i for i, k in enumerate(keys) if k not in cache]
    for i, k in enumerate(keys):
        if k in cache:
            out[i] = cache[k]
    if not todo:
        return out

    # Bucket onto a coarse grid before fetching. One raster for ALL points
    # would be clamped to the WMS image cap, and a footprint spanning the
    # continent then comes back at ~80 km pixels - at which point a
    # box_deg window is a single pixel and the modal class is whatever
    # that pixel happens to be. Verified: six points from California to
    # Massachusetts returned the right z0 anyway, which was luck, not
    # correctness. Bucketing keeps the pixel size pinned to px_per_deg
    # whatever the footprint's extent.
    dirty = False
    buckets: dict[tuple[int, int], list[int]] = {}
    for i in todo:
        key = (
            int(np.floor(lat[i] / Z0_BUCKET_DEG)),
            int(np.floor(lon[i] / Z0_BUCKET_DEG)),
        )
        buckets.setdefault(key, []).append(i)
    logger.info(
        "footprint_terrain: land cover for %d cell(s) in %d fetch(es)",
        len(todo), len(buckets),
    )
    for members in buckets.values():
        dirty |= _fill_bucket(
            members, lat, lon, cache, keys, out,
            box_deg=box_deg, px_per_deg=px_per_deg,
        )

    if dirty:
        _z0_cache_write(cache)
    return out


def _fill_bucket(
    todo: list[int],
    lat: np.ndarray,
    lon: np.ndarray,
    cache: dict[str, float],
    keys: list[str],
    out: np.ndarray,
    *,
    box_deg: float,
    px_per_deg: float,
) -> bool:
    """Fetch one raster covering ``todo`` and fill their z0. True if changed."""
    from hazard_platform.orchestration.state_runner import NLCD_Z0_M
    from hazard_platform.sources import landcover as LC

    half = box_deg / 2.0
    west = float(lon[todo].min()) - half
    east = float(lon[todo].max()) + half
    south = float(lat[todo].min()) - half
    north = float(lat[todo].max()) + half
    cols = int(np.clip(round((east - west) * px_per_deg), 16, LC.MAX_IMAGE_PX))
    rows = int(np.clip(round((north - south) * px_per_deg), 16, LC.MAX_IMAGE_PX))
    # If the cap still bites, the window around each point is too few
    # pixels to hold a meaningful mode - say so rather than returning a
    # plausible single-pixel answer.
    px_deg = max((east - west) / cols, (north - south) / rows)
    if px_deg > box_deg / 4.0:
        logger.warning(
            "footprint_terrain: land cover pixels are %.3f deg across for a "
            "%.3f deg sampling window, so each z0 rests on too few pixels "
            "to have a mode; z0 stays swept for %d cell(s)",
            px_deg, box_deg, len(todo),
        )
        return False

    try:
        window, palette = LC.fetch_nlcd_raster(
            west, south, east, north, size=(cols, rows),
        )
        classes = np.asarray(LC.decode_landcover(window, palette))
    except Exception as error:  # a cold cache with no network is normal
        logger.warning(
            "footprint_terrain: no land cover over %.2f..%.2f, %.2f..%.2f "
            "(%s); z0 stays swept for %d cell(s)",
            west, east, south, north, error, len(todo),
        )
        return False

    n_rows, n_cols = classes.shape
    dirty = False
    for i in todo:
        # Rows run north to south in the fetched image, columns west to
        # east. Getting that inverted would sample the wrong latitude and
        # still return a perfectly plausible land cover class.
        r0 = (north - (lat[i] + half)) / (north - south) * n_rows
        r1 = (north - (lat[i] - half)) / (north - south) * n_rows
        c0 = ((lon[i] - half) - west) / (east - west) * n_cols
        c1 = ((lon[i] + half) - west) / (east - west) * n_cols
        rs = slice(max(0, int(np.floor(r0))), min(n_rows, max(1, int(np.ceil(r1)))))
        cs = slice(max(0, int(np.floor(c0))), min(n_cols, max(1, int(np.ceil(c1)))))
        z0 = _modal_z0(classes[rs, cs], NLCD_Z0_M)
        if not np.isfinite(z0):
            continue
        out[i] = cache[keys[i]] = z0
        dirty = True
    return dirty


def nearest_county(
    latitudes: np.ndarray, longitudes: np.ndarray, centroids: pd.DataFrame,
) -> np.ndarray:
    """FIPS of the nearest county centroid to each point.

    The validation grids are gridMET cell centres inside a county's
    bounding box, not the county centroid itself, so the terrain join
    needs a spatial match rather than a key. Nearest-centroid is adequate
    because the quantity being attached is already a county aggregate -
    refining the match would not refine the value.
    """
    lat = np.asarray(latitudes, dtype=np.float64)[:, None]
    lon = np.asarray(longitudes, dtype=np.float64)[:, None]
    clat = centroids["lat"].to_numpy(dtype=np.float64)[None, :]
    clon = centroids["lon"].to_numpy(dtype=np.float64)[None, :]
    # Equirectangular is ample for picking the nearest of ~3,000 counties.
    scale = np.cos(np.radians((lat + clat) / 2.0))
    d2 = (lat - clat) ** 2 + ((lon - clon) * scale) ** 2
    return centroids["fips"].to_numpy()[np.argmin(d2, axis=1)]


def overlay(
    support: pd.DataFrame,
    centroids: pd.DataFrame | None = None,
    *,
    lambda_decay: float = 0.1,
    with_z0: bool = True,
) -> pd.DataFrame:
    """Replace swept terrain with measured values where they exist.

    ``support`` needs ``centroid_lat`` and ``centroid_lon``. ``centroids``
    is a county table with ``fips``, ``lat`` and ``lon``; omitted, it
    comes from :func:`county_centroids`.

    Columns are ADDED when absent rather than only replaced when present.
    ``real_support.overlay`` deliberately touches a column only if the
    frame already defines it - which is right for a dashboard, but here it
    is the failure mode: ``_wind_support`` never declared ``tpi_500m`` or
    a coast bearing, so no overlay could ever have populated them and the
    gates that read them would have stayed inert forever.
    """
    required = {"centroid_lat", "centroid_lon"}
    missing = required - set(support.columns)
    if missing:
        raise ValueError(
            f"footprint_terrain.overlay needs {sorted(required)}; "
            f"missing {sorted(missing)}"
        )
    out = support.copy()
    lat = out["centroid_lat"].to_numpy(dtype=np.float64)
    lon = out["centroid_lon"].to_numpy(dtype=np.float64)

    coast = coast_geometry(lat, lon)
    applied: list[str] = []
    if coast["distance_to_coast_km"].notna().any():
        out["distance_to_coast_km"] = coast["distance_to_coast_km"].to_numpy()
        out["nearest_coast_bearing_deg"] = (
            coast["nearest_coast_bearing_deg"].to_numpy()
        )
        # Keep the derived exposure consistent with the measured distance.
        # Leaving a swept marine_exposure beside a measured distance is how
        # a frame ends up internally contradictory: the pipeline prefers
        # the exposure column, so the measured distance would be ignored.
        out["marine_exposure"] = np.exp(
            -lambda_decay * np.maximum(out["distance_to_coast_km"], 0.0),
        )
        applied += [
            "distance_to_coast_km", "nearest_coast_bearing_deg",
            "marine_exposure",
        ]

    if with_z0 and "z0_m" in out.columns:
        z0 = landcover_z0(lat, lon)
        if np.isfinite(z0).any():
            swept = out["z0_m"].to_numpy(dtype=np.float64)
            out["z0_m"] = np.where(np.isfinite(z0), z0, swept)
            applied.append("z0_m")

    terrain = _county_terrain()
    if centroids is None:
        centroids = county_centroids()
    if terrain is not None and centroids is not None and len(centroids):
        fips = nearest_county(lat, lon, centroids)
        joined = pd.DataFrame({"fips": fips}).merge(
            terrain, on="fips", how="left",
        )
        for column in COUNTY_COLUMNS:
            if column not in joined.columns:
                continue
            values = joined[column].to_numpy(dtype=np.float64)
            if not np.isfinite(values).any():
                continue
            if column in out.columns:
                # Cells the artefact does not cover keep their swept value,
                # so a partial artefact degrades rather than punching holes.
                swept = out[column].to_numpy(dtype=np.float64)
                out[column] = np.where(np.isfinite(values), values, swept)
            else:
                out[column] = values
            applied.append(column)

    unmeasured = [c for c in ("z0_m", "slope_deg", "tpi_500m") if c not in applied]
    logger.info(
        "footprint_terrain: measured %s over %d cell(s)%s",
        ", ".join(applied) if applied else "nothing", len(out),
        f"; still swept or absent: {', '.join(unmeasured)}" if unmeasured else "",
    )
    return out
