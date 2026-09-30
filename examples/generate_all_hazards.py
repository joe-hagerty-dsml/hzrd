"""Generate interactive visualizations for all 16 hazard models.

Runs every hazard pipeline end-to-end on a small H3 grid centered in Rhode
Island with synthetic winter met forcing, then renders a per-hazard
visualization suite (choropleth + time series + distribution + dashboard) plus
a cross-hazard comparison, writing self-contained Plotly ``.html`` files to
``examples/demo_outputs/all_hazards/``.

The 16 models:

    Wind, Drought, Ice, Wet Snow, Soil Saturation, Thermal, Corrosion,
    Snow Shedding, Line Slap, Flood Support, Frost Heave Support,
    Wet-Dry Cycling, Salt Spray, Wind-Induced Fatigue, Thermal Sag,
    Galloping Support.

The first seven consume a shared synthetic met frame (Corrosion also a
chemistry frame). Snow Shedding and Line Slap are "support" models driven via
their precursor builder pipelines, which synthesize their own precursors over
the same date range from the grid. Salt Spray, Wind-Induced Fatigue and
Thermal Sag each consume the Wind hazard's gold; Galloping consumes both the
Wind and the Ice golds.

Usage::

    .venv/bin/python examples/generate_all_hazards.py [--n-cells 60] [--n-days 60]
"""

from __future__ import annotations

import argparse
import datetime
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import h3
import numpy as np
import pandas as pd

# examples/ must be importable whether this module is run directly or
# imported by one of the render_* scripts.
sys.path.insert(0, str(Path(__file__).parent))
import real_support

from hazard_platform.config.loader import load_domain_config

# --- pipelines -------------------------------------------------------------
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
from hazard_platform.viz import interactive as viz

START_DATE = datetime.date(2020, 1, 1)
DOMAIN_CONFIG = Path("configs/domain/rhode_island.yaml")


# ---------------------------------------------------------------------------
# Measured support
# ---------------------------------------------------------------------------
# Loaded once per distinct grid, not once per hazard: sixteen hazards share one
# grid, and each reader would otherwise refetch its raster sixteen times.
_REAL_CACHE: dict[tuple[int, str], real_support.RealLayers] = {}


def _with_real(s: pd.DataFrame) -> pd.DataFrame:
    """Overlay measured terrain, soils, land cover and conductor onto a sweep.

    Every support builder ends with this, so a dashboard reflects what Rhode
    Island measurably is wherever a reader reaches. With no network and no
    cache the readers return empty and the sweep survives untouched, which is
    what keeps these scripts runnable offline. See ``examples/real_support.py``
    for which columns are measured and which stay swept by design.
    """
    if not real_support.enabled() or "h3_index_res9" not in s.columns:
        return s
    key = (len(s), str(s["h3_index_res9"].iloc[0]))
    layers = _REAL_CACHE.get(key)
    if layers is None:
        layers = real_support.load(s)
        _REAL_CACHE[key] = layers
    return real_support.overlay(s, layers)


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------
def build_h3_grid(
    n_cells: int, *, center_lat: float = 41.70, center_lon: float = -71.45
) -> pd.DataFrame:
    """Build an H3 res-9 grid by k-ring expansion around a center."""
    center = h3.latlng_to_cell(center_lat, center_lon, 9)
    k = 1
    while True:
        cells = list(h3.grid_disk(center, k))
        if len(cells) >= n_cells:
            cells = cells[:n_cells]
            break
        k += 1
    lats, lons = zip(*[h3.cell_to_latlng(c) for c in cells], strict=True)
    return pd.DataFrame(
        {
            "h3_index_res9": cells,
            "grid_cell_id": [f"g4k_{i}" for i in range(len(cells))],
            "h3_res7": [h3.cell_to_parent(c, 7) for c in cells],
            "h3_res8": [h3.cell_to_parent(c, 8) for c in cells],
            "centroid_lat": list(lats),
            "centroid_lon": list(lons),
        }
    )


def synthesize_met(grid: pd.DataFrame, n_days: int) -> pd.DataFrame:
    """Per-cell daily winter met with the full column superset all hazards read."""
    rng = np.random.default_rng(42)
    dates = pd.date_range(START_DATE, periods=n_days, freq="D")
    records = []
    for _, row in grid.iterrows():
        wind_bias = (row["centroid_lat"] - 41.5) * 6.0
        for d in dates:
            doy = d.timetuple().tm_yday
            # Cold winter baseline so the freezing/snow hazards see signal.
            seasonal_t = 0.5 + 8 * np.cos(2 * np.pi * (doy - 15) / 365)
            diurnal = rng.uniform(4, 9)
            tmin = seasonal_t - diurnal / 2 + rng.normal(0, 2)
            tmax = seasonal_t + diurnal / 2 + rng.normal(0, 2)
            wet = rng.random() < 0.4
            records.append(
                {
                    "h3_index_res9": row["h3_index_res9"],
                    "date": d.date(),
                    "timestamp": d,
                    "temperature_min_c": round(tmin, 1),
                    "temperature_max_c": round(tmax, 1),
                    "temperature_mean_c": round((tmin + tmax) / 2, 1),
                    "precipitation_mm": round(max(0.0, rng.exponential(4.0)) if wet else 0.0, 2),
                    "relative_humidity_mean_pct": rng.uniform(60, 95),
                    "relative_humidity_max_pct": rng.uniform(92, 100),
                    "wind_speed_mps": max(0.5, rng.normal(6 + wind_bias, 2.5)),
                    "wind_direction_deg": rng.uniform(0, 360),
                    "gust_speed_mps": max(1.0, rng.normal(10 + wind_bias, 4)),
                    "radiation_wm2": max(20.0, rng.normal(120, 50)),
                    "vpd_kpa": max(0.0, rng.normal(0.5, 0.3)),
                }
            )
    return pd.DataFrame(records)


def _chem_frame(met: pd.DataFrame) -> pd.DataFrame:
    """Deposition chemistry, measured from NADP where it reaches.

    Delegates to ``state_runner``'s builder so the dashboards and a real state
    run agree on where chemistry comes from. The constants it falls back to are
    what made the exposed ISO 9223 corrosion rate nearly degenerate; see
    ``examples/validate_corrosion_iso9223.py``.
    """
    from hazard_platform.orchestration.state_runner import _chem_frame_from_met

    frame = met
    if {"centroid_lat", "centroid_lon"} - set(met.columns):
        # The synthetic met frame carries no centroids, but the H3 index IS a
        # location, so there is no need to thread the grid through just for
        # this.
        cells = pd.DataFrame({"h3_index_res9": met["h3_index_res9"].unique()})
        latlng = [h3.cell_to_latlng(c) for c in cells["h3_index_res9"]]
        cells["centroid_lat"] = [p[0] for p in latlng]
        cells["centroid_lon"] = [p[1] for p in latlng]
        frame = met.merge(cells, on="h3_index_res9", how="left")
    return _chem_frame_from_met(frame)


def _wind_support(grid: pd.DataFrame) -> pd.DataFrame:
    s = grid.copy()
    s["elevation_m"] = np.linspace(20.0, 95.0, len(s))
    s["slope_deg"] = np.linspace(0.5, 4.5, len(s))
    s["z0_m"] = 0.5
    s["distance_to_coast_km"] = (30.0 - (s["centroid_lon"] + 71.5) * 40.0).clip(lower=1.0)
    s["marine_exposure"] = (30.0 / s["distance_to_coast_km"]).clip(upper=1.0)
    s["gust_factor"] = 1.7
    return _with_real(s)


def _drought_support(grid: pd.DataFrame) -> pd.DataFrame:
    s = grid.copy()
    s["clay_fraction"] = np.linspace(0.08, 0.45, len(s))
    s["ra_mj_m2_day"] = 25.0
    return _with_real(s)


def _flood_support(grid: pd.DataFrame) -> pd.DataFrame:
    """Terrain gradient from flat valley bottoms to steep sandy ridges."""
    s = grid.copy()
    n = len(s)
    s["elevation_m"] = np.linspace(5.0, 180.0, n)
    s["reference_elevation_m"] = 90.0
    s["slope_deg"] = np.linspace(0.4, 22.0, n)
    s["flow_accumulation"] = np.linspace(180.0, 4.0, n)
    s["hsg"] = np.select(
        [np.arange(n) < n / 4, np.arange(n) < n / 2, np.arange(n) < 3 * n / 4],
        ["D", "C", "B"], default="A",
    )
    s["awc_mm"] = np.linspace(200.0, 60.0, n)
    return _with_real(s)


def _frost_heave_support(grid: pd.DataFrame) -> pd.DataFrame:
    """Texture gradient from sandy (frost-immune) to silty (lensing)."""
    s = grid.copy()
    n = len(s)
    # Silt is the dominant frost-susceptibility term, so sweeping it across
    # the grid makes the hazard gradient visible in the choropleth.
    s["silt_fraction"] = np.linspace(0.05, 0.75, n)
    s["clay_fraction"] = np.linspace(0.05, 0.40, n)
    s["awc_mm"] = np.linspace(80.0, 220.0, n)
    s["slope_deg"] = np.linspace(0.5, 18.0, n)
    s["flow_accumulation"] = np.linspace(200.0, 5.0, n)
    s["z0_m"] = 0.1
    s["land_cover_modifier"] = 0.0
    s["drainage_limitation"] = np.linspace(0.8, 0.1, n)
    s["ra_mj_m2_day"] = 20.0
    return _with_real(s)


def _wet_dry_support(grid: pd.DataFrame) -> pd.DataFrame:
    """Clay gradient from non-expansive sand to a strongly swelling clay."""
    s = grid.copy()
    n = len(s)
    # Sweeping clay across the grid puts the susceptibility threshold
    # (~0.20) inside the domain, so the choropleth shows cells that cycle
    # harmlessly next to cells that do not.
    s["clay_fraction"] = np.linspace(0.05, 0.60, n)
    s["awc_mm"] = np.linspace(90.0, 210.0, n)
    s["canopy_fraction"] = np.linspace(0.0, 0.8, n)
    s["ra_mj_m2_day"] = 22.0
    return _with_real(s)


def _salt_spray_support(grid: pd.DataFrame) -> pd.DataFrame:
    """Coast-normal transect: shoreline to 30 km inland, coast to the SSW."""
    s = grid.copy()
    n = len(s)
    s["distance_to_coast_km"] = np.linspace(0.2, 30.0, n)
    # A single coast bearing across the demo grid, so the onshore gate is
    # driven by the wind direction rather than by geometry.
    s["coast_bearing_deg"] = 200.0
    s["fetch_km"] = 80.0
    s["open_water_fraction"] = 0.7
    s["wind_exposure"] = np.linspace(0.8, 0.3, n)
    s["canopy_fraction"] = 0.2
    return _with_real(s)


def _wind_fatigue_support(grid: pd.DataFrame) -> pd.DataFrame:
    """Roughness transect from open water to forest.

    Sweeping z0 is what makes this hazard's choropleth interesting: high
    roughness *protects* here, so the map runs opposite to Wind Loading's.
    """
    s = grid.copy()
    n = len(s)
    s["z0_m"] = np.geomspace(0.0002, 1.5, n)
    s["conductor_diameter_m"] = 0.028
    s["damping_index"] = np.linspace(0.05, 0.6, n)
    return _with_real(s)


def _thermal_sag_support(grid: pd.DataFrame) -> pd.DataFrame:
    """Span transect from short/high to long/low, kept buildable.

    Attachment height rises with span - a long span on a low structure is
    not a real configuration and would read as violating before any
    heating. The sweep still crosses the clearance threshold, because
    clearance margin shrinks even as both grow.
    """
    s = grid.copy()
    n = len(s)
    s["span_m"] = np.linspace(120.0, 400.0, n)
    # Height grows with span but slightly slower, so margin tightens along
    # the transect rather than staying flat.
    s["attachment_height_m"] = 11.0 + 0.030 * s["span_m"]
    s["design_clearance_m"] = 7.0
    s["conductor_diameter_m"] = 0.028
    s["line_bearing_deg"] = 90.0
    s["current_a"] = 600.0
    return _with_real(s)


def _soil_support(grid: pd.DataFrame) -> pd.DataFrame:
    s = grid.copy()
    s["runoff_coefficient"] = np.linspace(0.2, 0.6, len(s))
    s["infiltration_capacity_mm_hr"] = 10.0
    s["drainage_factor"] = 0.5
    s["storage_capacity_mm"] = 120.0
    s["surface_wetness_index"] = 0.4
    s["lateral_redistribution_factor"] = 0.2
    return _with_real(s)


def _corrosion_support(grid: pd.DataFrame) -> pd.DataFrame:
    s = grid.copy()
    coast_km = (30.0 - (s["centroid_lon"] + 71.5) * 40.0).clip(lower=1.0)
    s["marine_exposure_index"] = (30.0 / coast_km).clip(upper=1.0)
    return _with_real(s)


# ---------------------------------------------------------------------------
# Per-hazard runners — each returns the gold DataFrame
# ---------------------------------------------------------------------------
@dataclass
class RunContext:
    """Shared inputs handed to every hazard runner."""

    grid: pd.DataFrame
    met: pd.DataFrame
    domain: object
    start: datetime.date
    end: datetime.date


def _ensure_centroids(gold: pd.DataFrame, grid: pd.DataFrame) -> pd.DataFrame:
    if "centroid_lat" in gold.columns and gold["centroid_lat"].notna().any():
        return gold
    return gold.merge(
        grid[["h3_index_res9", "centroid_lat", "centroid_lon"]], on="h3_index_res9", how="left",
    )


def run_wind(ctx: RunContext) -> pd.DataFrame:
    return WindHazardPipeline().run(ctx.met, _wind_support(ctx.grid))


def run_drought(ctx: RunContext) -> pd.DataFrame:
    return DroughtHazardPipeline().run(ctx.met, _drought_support(ctx.grid))


def run_flood(ctx: RunContext) -> pd.DataFrame:
    return FloodHazardPipeline().run(ctx.met, _flood_support(ctx.grid))


def run_frost_heave(ctx: RunContext) -> pd.DataFrame:
    """Frost Heave Support over the shared met frame."""
    return FrostHeaveHazardPipeline().run(ctx.met, _frost_heave_support(ctx.grid))


def run_wet_dry(ctx: RunContext) -> pd.DataFrame:
    """Wet-Dry Cycling over the shared met frame."""
    return WetDryHazardPipeline().run(ctx.met, _wet_dry_support(ctx.grid))


def run_salt_spray(ctx: RunContext) -> pd.DataFrame:
    """Salt Spray, driven by the Wind hazard's own gold output."""
    wind_gold = WindHazardPipeline().run(ctx.met, _wind_support(ctx.grid))
    return SaltSprayHazardPipeline().run(
        ctx.met, _salt_spray_support(ctx.grid), wind_gold_df=wind_gold,
    )


def run_wind_fatigue(ctx: RunContext) -> pd.DataFrame:
    """Wind-Induced Fatigue, driven by the Wind hazard's own gold output."""
    wind_gold = WindHazardPipeline().run(ctx.met, _wind_support(ctx.grid))
    return WindFatigueHazardPipeline().run(
        ctx.met, _wind_fatigue_support(ctx.grid), wind_gold_df=wind_gold,
    )


def _galloping_support(grid: pd.DataFrame) -> pd.DataFrame:
    """Span/spacing transect from short-taut-wide to long-slack-tight.

    This sweep is the model's claim made visible: onset is nearly uniform
    along it because the weather is shared, yet contact risk runs from
    negligible to near-certain. Amplitude grows with span and sag while the
    phase spacing it has to close SHRINKS, so geometry alone moves the
    hazard across its whole range.

    Line bearing is also swept, so the crosswind component - and with it the
    excitation - varies independently of speed.
    """
    s = grid.copy()
    n = len(s)
    s["span_m"] = np.linspace(120.0, 450.0, n)
    s["sag_fraction"] = np.linspace(0.015, 0.045, n)
    s["phase_spacing_m"] = np.linspace(7.0, 2.5, n)
    s["line_bearing_deg"] = np.linspace(0.0, 180.0, n)
    s["wind_exposure"] = np.linspace(0.8, 0.3, n)
    return _with_real(s)


def run_galloping(ctx: RunContext) -> pd.DataFrame:
    """Galloping, the only hazard driven by TWO parent golds.

    It needs the Wind gold for site-adjusted sustained speed and the Ice
    gold for the deposit that makes the section unstable - with no ice there
    is no galloping however hard the wind blows.
    """
    wind_gold = WindHazardPipeline().run(ctx.met, _wind_support(ctx.grid))
    ice_gold = IceHazardPipeline().run(ctx.met, ctx.grid)
    return GallopingHazardPipeline().run(
        ctx.met, _galloping_support(ctx.grid),
        wind_gold_df=wind_gold, ice_gold_df=ice_gold,
    )


def run_thermal_sag(ctx: RunContext) -> pd.DataFrame:
    """Thermal Sag, driven by the Wind hazard's own gold output."""
    wind_gold = WindHazardPipeline().run(ctx.met, _wind_support(ctx.grid))
    return ThermalSagHazardPipeline().run(
        ctx.met, _thermal_sag_support(ctx.grid), wind_gold_df=wind_gold,
    )


def run_ice(ctx: RunContext) -> pd.DataFrame:
    return IceHazardPipeline().run(ctx.met, ctx.grid)


def run_snow(ctx: RunContext) -> pd.DataFrame:
    return SnowHazardPipeline().run(ctx.met, ctx.grid)


def run_soil(ctx: RunContext) -> pd.DataFrame:
    return SoilHazardPipeline().run(ctx.met, _soil_support(ctx.grid))


def run_thermal(ctx: RunContext) -> pd.DataFrame:
    return ThermalHazardPipeline().run(ctx.met, ctx.grid)


def run_corrosion(ctx: RunContext) -> pd.DataFrame:
    return CorrosionHazardPipeline().run(
        ctx.met, _chem_frame(ctx.met), _corrosion_support(ctx.grid),
    )


def run_snow_shedding(ctx: RunContext) -> pd.DataFrame:
    from hazard_platform.features.snow_shedding_support.config import SheddingSupportConfig
    from hazard_platform.features.snow_shedding_support.shedding_support_builder import (
        SheddingSupportPipeline,
    )
    from hazard_platform.hazards.snow_shedding.config import SnowSheddingModelConfig
    from hazard_platform.hazards.snow_shedding.shedding_pipeline import (
        SnowSheddingSupportPipeline,
    )

    precursors = SheddingSupportPipeline(ctx.domain, SheddingSupportConfig()).run(
        ctx.grid, ctx.start, ctx.end,
    )
    return SnowSheddingSupportPipeline(SnowSheddingModelConfig()).run(
        precursors, ctx.grid, source_forcing="historical",
    )


def run_line_slap(ctx: RunContext) -> pd.DataFrame:
    from hazard_platform.features.dynamic_release_support.config import (
        DynamicReleaseSupportConfig,
    )
    from hazard_platform.features.dynamic_release_support.dynamic_release_support_builder import (
        DynamicReleaseSupportPipeline,
    )
    from hazard_platform.hazards.line_slap_support.config import LineSlapModelConfig
    from hazard_platform.hazards.line_slap_support.line_slap_pipeline import (
        LineSlapSupportPipeline,
    )

    precursors = DynamicReleaseSupportPipeline(ctx.domain, DynamicReleaseSupportConfig()).run(
        ctx.grid, ctx.start, ctx.end,
    )
    return LineSlapSupportPipeline(LineSlapModelConfig()).run(
        precursors, ctx.grid, source_forcing="historical",
    )


@dataclass
class HazardSpec:
    """Registry entry: how to run and plot one hazard model."""

    key: str
    label: str
    runner: Callable[[RunContext], pd.DataFrame]
    index_col: str
    color_scale: str
    #: Absolute, run-invariant quantities to plot ALONGSIDE the index, with the
    #: unit to label them by. The index is a domain-relative min-max composite,
    #: so it ranks but does not measure; these do measure, and a reader deciding
    #: whether to act on a map needs them next to it. Empty where the model
    #: produces no absolute quantity, which is most of them.
    absolute_cols: tuple[tuple[str, str], ...] = ()
    #: How this hazard stands against observed outcomes. Shown on every page so
    #: a map cannot be read without its validation status.
    validation: str = "unvalidated"
    validation_note: str = "not yet tested against observed outcomes"


#: Validation status -> how it is shown. The wording is deliberately plain:
#: "unvalidated" is the honest label for thirteen of the sixteen models, and a
#: dashboard that omits it invites a reader to trust a pretty map.
def validation_banner() -> str:
    """The caveat every dashboard must carry, as one HTML block.

    Defined once so the wording cannot drift between pages. A reader who sees a
    hazard choropleth on any page needs the same three facts: the index is a
    ranking within one run, nothing is calibrated, and only a fraction of the
    models have been compared with reality.
    """
    validated = sum(1 for h in HAZARDS if h.validation.startswith("validated"))
    unvalidated = sum(1 for h in HAZARDS if h.validation == "unvalidated")
    return f"""<div style="background:#fdf3f2;border-left:4px solid #c0392b;
     padding:.8em 1.1em;margin:1.1em 0;font-size:.92em;line-height:1.5">
<strong>What these numbers are, and are not.</strong> Every hazard index here is
a <em>domain-relative min-max composite</em>: it ranks cells within this run,
and identical physical conditions give a different index value in a different
run. <strong>No index is calibrated, so none is a probability.</strong>
Of {len(HAZARDS)} models, <strong>{validated} have been compared against
observed outcomes</strong> (drought vs the US Drought Monitor, AUC 0.802 - though
it fails in California at 0.551; ice vs NOAA Storm Events, where a two-line
baseline beats the model 0.934 to 0.919), 1 conforms to a standard without being
tested against nature, and <strong>{unvalidated} are unvalidated</strong> - four
of those blocked because the asset attributes they rest on are still invented.
Quantities in physical units - ice load in kg/m, corrosion rate in um/yr,
climatic water deficit in mm - are the only figures here that mean anything on
their own.
<br><br>
<strong>What is real and what is not.</strong> Terrain (USGS 3DEP), soils
(SSURGO), land cover (NLCD), conductor geometry (HIFLD) and deposition chemistry
(NADP) are <em>measured</em>. <strong>The weather is SYNTHESIZED</strong> to
gridMET shape for a fast, deterministic demo - so no chart on these pages is a
hindcast of a real event, and none is validated against one.
<code>state_runner</code> consumes real gridMET. The equations rendered as LaTeX
are hand-written <em>surrogates</em> of the production kernels for every hazard
index; only the standards-based closed forms (Jones ice accretion, the ISO 9223
corrosion rate) are the production mathematics itself, and they are labelled
where they appear.
</div>"""


VALIDATION_BADGES: dict[str, dict[str, str]] = {
    "validated": {"text": "VALIDATED vs outcomes", "css": "v-ok"},
    "validated-with-caveats": {
        "text": "VALIDATED — beaten by a trivial baseline", "css": "v-caveat",
    },
    "conformance-only": {
        "text": "STANDARD CONFORMANCE ONLY", "css": "v-conf",
    },
    "unvalidated": {"text": "UNVALIDATED", "css": "v-none"},
}


HAZARDS: list[HazardSpec] = [
    HazardSpec("wind", "Wind", run_wind, "hazard_index", "Viridis"),
    HazardSpec(
        "drought", "Drought", run_drought, "drought_hazard_index", "YlOrBr",
        absolute_cols=(
            ("cwd_90d", "mm"), ("cwd_180d", "mm"), ("et0_mm", "mm/day"),
            ("component_spei_long_n", "0-1, climatology-referenced"),
        ),
        validation="validated",
        validation_note=(
            "vs US Drought Monitor D2+ onset, 50 counties / 10 states / "
            "2012-2020, 169 onsets: AUC 0.802 pooled, 0.781 by year and 0.836 "
            "by state. Weights FITTED to outcomes. Fails in California "
            "(0.551) and is weakest in the largest drought year, 2012 (0.644)."
        ),
    ),
    HazardSpec(
        "ice", "Ice", run_ice, "ice_hazard_index", "ice",
        absolute_cols=(
            ("radial_ice_mm", "mm/day"), ("standing_radial_ice_mm", "mm"),
            ("ice_load_kg_m", "kg/m"),
        ),
        validation="validated-with-caveats",
        validation_note=(
            "vs NOAA Storm Events ice storms, 120 counties case-control, 63 "
            "events: absolute load 0.832 beats the index 0.755, but a two-line "
            "baseline (precip x temperature-nearness) scores 0.934 and beats "
            "both. Magnitude runs 2-10x low - daily surface met cannot see the "
            "warm nose aloft that defines freezing rain. Ranking-quality, not "
            "design-quality."
        ),
    ),
    HazardSpec("snow", "Wet Snow", run_snow, "snow_hazard_index", "Blues"),
    HazardSpec("soil", "Soil Saturation", run_soil, "hazard_index", "GnBu"),
    HazardSpec("thermal", "Thermal", run_thermal, "thermal_hazard_index", "Inferno"),
    HazardSpec(
        "corrosion", "Corrosion", run_corrosion, "corrosion_hazard_index",
        "Turbid",
        absolute_cols=(
            ("corrosion_rate_um_yr", "um/yr, ISO 9223"),
            ("time_of_wetness", "fraction of day"),
        ),
        validation="conformance-only",
        validation_note=(
            "ISO 9223:2012 conformance passes - all five of the standard's "
            "described environments land in its own category. NOT validated "
            "against observed corrosion: public mass-loss data is not "
            "machine-readable at scale. NADP measured deposition took the "
            "expressible corrosivity span from 3.5 % to 8.1 %, but NTN is "
            "wet-only so every category is a FLOOR."
        ),
    ),
    HazardSpec("snow_shedding", "Snow Shedding", run_snow_shedding,
               "snow_shedding_support_index", "Tealgrn"),
    HazardSpec("line_slap", "Line Slap", run_line_slap,
               "line_slap_support_index", "Sunsetdark"),
    HazardSpec("flood", "Flood Support", run_flood, "flood_hazard_index", "PuBu"),
    HazardSpec("frost_heave", "Frost Heave Support", run_frost_heave,
               "frost_heave_hazard_index", "Ice"),
    HazardSpec("wet_dry", "Wet-Dry Cycling", run_wet_dry,
               "wet_dry_hazard_index", "BrBG"),
    HazardSpec("salt_spray", "Salt Spray", run_salt_spray,
               "salt_spray_hazard_index", "Teal"),
    HazardSpec("wind_fatigue", "Wind-Induced Fatigue", run_wind_fatigue,
               "wind_fatigue_hazard_index", "Magma"),
    HazardSpec("thermal_sag", "Thermal Sag", run_thermal_sag,
               "thermal_sag_hazard_index", "Hot"),
    HazardSpec("galloping", "Galloping Support", run_galloping,
               "galloping_hazard_index", "Purp"),
]


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------
def render_hazard(spec: HazardSpec, gold: pd.DataFrame, out_dir: Path) -> list[Path]:
    """Render the per-hazard figure suite; returns the written paths."""
    paths: list[Path] = []
    col = spec.index_col
    conf = "confidence_score" if "confidence_score" in gold.columns else None

    def _write(fig, suffix: str) -> None:
        p = out_dir / f"{spec.key}_{suffix}.html"
        fig.write_html(p, include_plotlyjs="cdn")
        paths.append(p)

    _write(
        viz.choropleth(gold, value_col=col, aggregate="mean", color_scale=spec.color_scale,
                       title=f"{spec.label} hazard (mean over period)"),
        "choropleth_mean",
    )
    _write(
        viz.time_series(gold, value_cols=[col], confidence_col=conf,
                        title=f"{spec.label} hazard index — all-cell mean ± uncertainty"),
        "time_series",
    )
    _write(
        viz.distribution(gold, value_col=col, kind="hist",
                         title=f"{spec.label} hazard distribution"),
        "distribution",
    )
    top_cell = gold.groupby("h3_index_res9")[col].mean().idxmax()
    _write(
        viz.hazard_dashboard(gold, value_col=col, cell=top_cell,
                             title=f"{spec.label} dashboard — focus cell {top_cell}",
                             color_scale=spec.color_scale),
        "dashboard",
    )

    # Absolute quantities, plotted alongside the index. The index above is a
    # domain-relative min-max composite: it ranks cells within this run and its
    # value means nothing across runs. These are in physical units and do mean
    # something on their own, which is why they get their own maps rather than
    # being buried in the gold table.
    for column, unit in spec.absolute_cols:
        if column not in gold.columns:
            continue
        values = pd.to_numeric(gold[column], errors="coerce")
        if not values.notna().any():
            continue
        _write(
            viz.choropleth(
                gold, value_col=column, aggregate="mean",
                color_scale=spec.color_scale,
                title=f"{spec.label} — {column} ({unit}), mean over period "
                      f"[ABSOLUTE, not a ranking]",
            ),
            f"absolute_{column}_choropleth",
        )
        _write(
            viz.time_series(
                gold, value_cols=[column],
                title=f"{spec.label} — {column} ({unit}), all-cell mean "
                      f"[ABSOLUTE]",
            ),
            f"absolute_{column}_series",
        )
    return paths


def build_index(out_dir: Path, by_hazard: dict[str, list[Path]], compare: Path) -> Path:
    """Write an index.html grouping links by hazard."""
    sections = []
    for spec in HAZARDS:
        def _label(p: Path, key: str = spec.key) -> str:
            return p.stem.replace(key + "_", "").replace("_", " ").title()

        items = "\n".join(
            f'<li><a href="{p.name}">{_label(p)}</a></li>'
            for p in by_hazard.get(spec.key, [])
        )
        badge = VALIDATION_BADGES[spec.validation]
        sections.append(
            f'<h2>{spec.label} '
            f'<span class="badge {badge["css"]}">{badge["text"]}</span></h2>\n'
            f'<p class="vnote">{spec.validation_note}</p>\n<ul>{items}</ul>'
        )
    body = "\n".join(sections)
    index_html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>hazard-platform — all hazards</title>
<style>
body {{ font-family: -apple-system, system-ui, sans-serif; max-width: 820px;
       margin: 3em auto; padding: 0 1em; color: #222; }}
h1 {{ border-bottom: 2px solid #444; padding-bottom: .25em; }}
h2 {{ margin-top: 1.4em; color: #2b5797; }}
li {{ margin: .25em 0; }}
a {{ color: #2b5797; text-decoration: none; }}
a:hover {{ text-decoration: underline; }}
.note {{ color: #666; font-size: .9em; margin-top: 1.5em; }}
.vnote {{ color: #555; font-size: .88em; margin: .2em 0 .5em 0; }}
.badge {{ font-size: .62em; font-weight: 600; padding: .18em .5em;
         border-radius: .8em; vertical-align: middle; margin-left: .4em; }}
.v-ok {{ background: #d7ecd9; color: #1d6b28; }}
.v-caveat {{ background: #fdf0d5; color: #8a5a00; }}
.v-conf {{ background: #e3e9f5; color: #29477d; }}
.v-none {{ background: #eee; color: #666; }}
.summary {{ background: #fafafa; border: 1px solid #e3e3e3; border-radius: 6px;
           padding: .8em 1.1em; margin: 1em 0 1.6em 0; font-size: .92em; }}
</style></head><body>
<h1>hazard-platform — all 16 hazard models</h1>
{validation_banner()}
<div class="summary">
<a href="../validation_dashboard/index.html"><strong>&#9656; Validation
dashboard</strong></a> &mdash; the measured skill of each model, the
baselines it has to beat, and where it fails.
</div>
<p><a href="{compare.name}"><strong>&#9656; Multi-hazard comparison (all indices)</strong></a></p>
{body}
<p class="note">Generated by <code>examples/generate_all_hazards.py</code>. Grid is
H3 res-9 around Rhode Island with synthetic winter met forcing; confidence
bands come from foundation.uncertainty. Each file is a self-contained Plotly
figure (plotly.js from CDN).</p>
</body></html>
"""
    p = out_dir / "index.html"
    p.write_text(index_html)
    return p


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-cells", type=int, default=60)
    ap.add_argument("--n-days", type=int, default=60)
    ap.add_argument(
        "--output-dir", type=Path, default=Path(__file__).parent / "demo_outputs" / "all_hazards",
    )
    args = ap.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Building H3 grid ({args.n_cells} cells) + {args.n_days}d winter met...")
    grid = build_h3_grid(args.n_cells)
    met = synthesize_met(grid, args.n_days)
    end = START_DATE + datetime.timedelta(days=args.n_days - 1)
    ctx = RunContext(grid=grid, met=met, domain=load_domain_config(DOMAIN_CONFIG),
                     start=START_DATE, end=end)
    print(f"  -> {len(grid)} cells, {len(met)} met rows")

    golds: dict[str, pd.DataFrame] = {}
    by_hazard: dict[str, list[Path]] = {}
    for spec in HAZARDS:
        print(f"Running {spec.label}...")
        try:
            gold = _ensure_centroids(spec.runner(ctx), grid)
        except Exception as exc:  # keep going so one failure doesn't sink the rest
            print(f"  !! {spec.label} failed: {exc}")
            continue
        golds[spec.key] = gold
        print(f"  -> {len(gold)} rows; rendering...")
        by_hazard[spec.key] = render_hazard(spec, gold, args.output_dir)

    # Cross-hazard comparison
    compare_fig = viz.multi_hazard_compare(
        {spec.label: golds[spec.key] for spec in HAZARDS if spec.key in golds},
        value_col_by_hazard={spec.label: spec.index_col for spec in HAZARDS if spec.key in golds},
        title="All hazards — daily index (all-cell mean)",
    )
    compare = args.output_dir / "multi_hazard_compare.html"
    compare_fig.write_html(compare, include_plotlyjs="cdn")

    index = build_index(args.output_dir, by_hazard, compare)
    n_figs = sum(len(v) for v in by_hazard.values()) + 1
    print(f"\nRendered {len(golds)}/{len(HAZARDS)} hazards, {n_figs} figures + index")
    print(f"Open: file://{index.resolve()}")
    return 0 if len(golds) == len(HAZARDS) else 1


if __name__ == "__main__":
    sys.exit(main())
