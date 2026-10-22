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
    NOT MEASURED HERE. It needs land cover, which this module does not
    read; it keeps whatever the caller swept. Said explicitly because a
    silently unmeasured column is the thing that makes a support frame
    look more real than it is.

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

    logger.info(
        "footprint_terrain: measured %s over %d cell(s); z0_m is NOT "
        "measured here and keeps its swept value",
        ", ".join(applied) if applied else "nothing", len(out),
    )
    return out
