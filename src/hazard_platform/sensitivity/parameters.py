"""Per-hazard parameter manifests for the Key Drivers analysis.

Each :class:`ParameterSpec` records ONE driver:

- ``name``         — the column it lives on in the input frame
- ``source``       — which input layer it comes from (``met`` / ``support`` /
                     ``foundation.<engine>`` / ``chem``)
- ``baseline``     — nominal value used to anchor the central-difference
- ``low`` / ``high`` — physically-plausible range used by response curves and
                     the Monte-Carlo UQ harness
- ``units``        — for axis labels and reports
- ``description``  — what it represents physically

The manifests below are the bridge between the *foundation engine outputs*
(what the foundation actually computes — ET, soil saturation, time-of-
wetness, near-freezing efficiency, ...) and the *hazard pipelines* (what
turns those into a hazard index). They're how the dashboard tells the user
"a 5 % change in clay fraction nudges the drought hazard index by N %".
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ParameterSpec:
    """One driver to perturb in the sensitivity analysis."""

    name: str
    source: str
    baseline: float
    low: float
    high: float
    units: str
    description: str

    def perturbed(self, factor: float) -> float:
        """Return the baseline scaled by ``factor`` (e.g. 1.05 for +5 %)."""
        return self.baseline * factor


@dataclass(frozen=True)
class HazardParameterManifest:
    """All drivers tracked for one hazard."""

    hazard_key: str
    output_col: str
    parameters: tuple[ParameterSpec, ...] = field(default_factory=tuple)


# ---------------------------------------------------------------------------
# Manifests per hazard
# ---------------------------------------------------------------------------
def _met(name: str, base: float, lo: float, hi: float, units: str, desc: str) -> ParameterSpec:
    return ParameterSpec(name=name, source="met", baseline=base, low=lo, high=hi,
                         units=units, description=desc)


def _support(name: str, base: float, lo: float, hi: float, units: str, desc: str) -> ParameterSpec:
    return ParameterSpec(name=name, source="support", baseline=base, low=lo, high=hi,
                         units=units, description=desc)


def _chem(name: str, base: float, lo: float, hi: float, units: str, desc: str) -> ParameterSpec:
    return ParameterSpec(name=name, source="chem", baseline=base, low=lo, high=hi,
                         units=units, description=desc)


WIND = HazardParameterManifest(
    hazard_key="wind",
    output_col="hazard_index",
    parameters=(
        _met("wind_speed_mps", 7.0, 1.0, 25.0, "m/s",
             "Sustained 10 m wind speed (foundation.terrain.exposure feeds gust factor)"),
        # There is deliberately no met gust parameter. The pipeline DERIVES
        # gust speed from the support-side `gust_factor` below and never reads
        # a gust column, and gridMET supplies none - so a `gust_speed_mps`
        # parameter here was dead weight that could never move the model. It
        # was listed until the manifest guard in
        # tests/unit/test_met_column_contract.py caught it.
        _met("wind_direction_deg", 225.0, 0.0, 360.0, "deg",
             "Wind direction"),
        _support("z0_m", 0.5, 0.001, 1.5, "m",
                 "Surface roughness from NLCD class (foundation.terrain consumes this)"),
        _support("slope_deg", 2.0, 0.0, 12.0, "deg",
                 "Local slope from DEM (foundation.terrain consumes this)"),
        _support("marine_exposure", 0.4, 0.0, 1.0, "0-1",
                 "Marine exposure from distance-to-coast (foundation.terrain)"),
        _support("gust_factor", 1.7, 1.2, 2.5, "x",
                 "Gust factor multiplier"),
    ),
)

DROUGHT = HazardParameterManifest(
    hazard_key="drought",
    output_col="drought_hazard_index",
    # Drought is a *summer* phenomenon; baselines anchored on a warm, dry,
    # high-evaporative-demand day so the canonical formula PET > P and the
    # numerical pipeline lives in the active regime. Winter baselines drove
    # both the analytical H and the numerical sensitivity to near-zero and
    # produced nonsense elasticities (sign flips, exploding magnitudes).
    parameters=(
        _met("precipitation_mm", 1.0, 0.0, 25.0, "mm/day",
             "Daily precipitation (foundation.hydrology consumes this)"),
        _met("temperature_max_c", 28.0, -10.0, 38.0, "deg C",
             "Daily max temp (foundation.energy_balance, foundation.hydrology)"),
        _met("vpd_kpa", 1.8, 0.0, 4.0, "kPa",
             "Vapor pressure deficit (foundation.moisture)"),
        _support("clay_fraction", 0.20, 0.05, 0.50, "0-1",
                 "Clay fraction (foundation.soil_state.shrink_swell)"),
        _support("ra_mj_m2_day", 32.0, 5.0, 45.0, "MJ/m2/day",
                 "Extraterrestrial radiation (foundation.energy_balance.reference_et)"),
    ),
)

ICE = HazardParameterManifest(
    hazard_key="ice",
    output_col="ice_hazard_index",
    parameters=(
        _met("temperature_min_c", -3.0, -25.0, 5.0, "deg C",
             "Daily min temp (foundation.phase.near_freezing)"),
        _met("temperature_max_c", 4.0, -15.0, 15.0, "deg C",
             "Daily max temp"),
        _met("precipitation_mm", 4.0, 0.0, 30.0, "mm/day",
             "Daily precip (foundation.phase partitions to liquid/freezing)"),
        _met("wind_speed_mps", 6.0, 0.5, 25.0, "m/s",
             "Wind speed (foundation.moisture wetness retention)"),
        _met("relative_humidity_mean_pct", 85.0, 40.0, 100.0, "%",
             "RH (foundation.moisture)"),
    ),
)

SNOW = HazardParameterManifest(
    hazard_key="snow",
    output_col="snow_hazard_index",
    parameters=(
        _met("temperature_mean_c", 0.5, -15.0, 8.0, "deg C",
             "Daily mean temp (foundation.phase wet-snow regime)"),
        _met("precipitation_mm", 5.0, 0.0, 30.0, "mm/day",
             "Daily precip (foundation.phase partitions to snow vs rain)"),
        _met("relative_humidity_mean_pct", 87.0, 50.0, 100.0, "%",
             "RH (foundation.moisture)"),
        _met("wind_speed_mps", 5.0, 0.5, 20.0, "m/s",
             "Wind speed"),
    ),
)

SOIL = HazardParameterManifest(
    hazard_key="soil",
    output_col="hazard_index",
    parameters=(
        _met("precipitation_mm", 4.0, 0.0, 30.0, "mm/day",
             "Daily precip (foundation.hydrology daily soil water balance)"),
        _met("temperature_max_c", 8.0, -10.0, 30.0, "deg C",
             "Daily max temp (foundation.energy_balance.et)"),
        _met("radiation_wm2", 120.0, 30.0, 350.0, "W/m2",
             "Solar radiation (foundation.energy_balance)"),
        _support("runoff_coefficient", 0.35, 0.1, 0.7, "0-1",
                 "Runoff coefficient (foundation.soil_state from SSURGO)"),
        _support("infiltration_capacity_mm_hr", 10.0, 2.0, 25.0, "mm/hr",
                 "Infiltration capacity (foundation.soil_state)"),
        _support("storage_capacity_mm", 120.0, 30.0, 250.0, "mm",
                 "Soil water storage (foundation.soil_state, foundation.hydrology)"),
    ),
)

THERMAL = HazardParameterManifest(
    hazard_key="thermal",
    output_col="thermal_hazard_index",
    parameters=(
        _met("temperature_max_c", 8.0, -10.0, 40.0, "deg C",
             "Daily max temp (foundation.energy_balance.mean_temperature)"),
        _met("temperature_min_c", -2.0, -25.0, 25.0, "deg C",
             "Daily min temp (foundation.energy_balance.diurnal_range)"),
        _met("radiation_wm2", 120.0, 30.0, 400.0, "W/m2",
             "Radiation"),
        _met("vpd_kpa", 0.5, 0.0, 3.0, "kPa",
             "VPD (foundation.energy_balance, foundation.moisture)"),
    ),
)

CORROSION = HazardParameterManifest(
    hazard_key="corrosion",
    output_col="corrosion_hazard_index",
    parameters=(
        _met("relative_humidity_mean_pct", 85.0, 40.0, 100.0, "%",
             "Mean RH (foundation.moisture.time_of_wetness)"),
        _met("relative_humidity_max_pct", 95.0, 70.0, 100.0, "%",
             "Max RH"),
        _met("precipitation_mm", 4.0, 0.0, 30.0, "mm/day",
             "Precip (foundation.moisture wet-dry cycles)"),
        _met("temperature_mean_c", 6.0, -10.0, 30.0, "deg C",
             "Mean temp (foundation.energy_balance)"),
        _chem("chloride_total_mg_m2_day", 3.0, 0.1, 50.0, "mg/m2/day",
              "Chloride loading (NADP wet deposition)"),
        _chem("sulfur_dry_mg_m2_day", 0.5, 0.0, 10.0, "mg/m2/day",
              "Sulfur dry deposition"),
        _support("marine_exposure_index", 0.5, 0.0, 1.0, "0-1",
                 "Marine exposure (foundation.terrain)"),
    ),
)


# Snow Shedding and Line Slap are precursor-driven; the same input perturbation
# pattern doesn't apply cleanly because the precursor builders synthesize their
# own internal forcing. They're tracked here so the dashboard can still index
# them as part of the suite, with parameters set to their *precursor* tables.
SNOW_SHEDDING = HazardParameterManifest(
    hazard_key="snow_shedding",
    output_col="snow_shedding_support_index",
    parameters=(
        # Foundation forcings used by the shedding precursors.
        _met("temperature_mean_c", 0.5, -10.0, 5.0, "deg C",
             "Mean temp -> shedding_temperature_trigger_support"),
        _met("radiation_wm2", 100.0, 30.0, 300.0, "W/m2",
             "Radiation -> shedding_radiation_trigger_support"),
        _met("wind_speed_mps", 5.0, 0.5, 20.0, "m/s",
             "Wind -> shedding_wind_trigger_support"),
        _met("precipitation_mm", 4.0, 0.0, 25.0, "mm/day",
             "Precip -> antecedent_snow_load_support"),
    ),
)

LINE_SLAP = HazardParameterManifest(
    hazard_key="line_slap",
    output_col="line_slap_support_index",
    parameters=(
        _met("temperature_mean_c", 0.0, -10.0, 5.0, "deg C",
             "Mean temp -> release_transition_support + ice/snow precursors"),
        _met("wind_speed_mps", 5.0, 0.5, 20.0, "m/s",
             "Wind -> dynamic_excitation_support"),
        _met("precipitation_mm", 4.0, 0.0, 25.0, "mm/day",
             "Precip -> antecedent ice/snow load"),
    ),
)


FLOOD = HazardParameterManifest(
    hazard_key="flood",
    output_col="flood_hazard_index",
    # Baselines anchored on a wet, near-freezing early-spring day: that is
    # the regime where the model is actually active (storm forcing on an
    # already-wet catchment, with a pack available to melt). A dry summer
    # baseline drives runoff and burst intensity to zero and makes every
    # elasticity degenerate.
    parameters=(
        _met("precipitation_mm", 25.0, 0.0, 120.0, "mm/day",
             "Daily precip (foundation.phase partitions it; drives water input)"),
        _met("temperature_min_c", 0.0, -20.0, 15.0, "deg C",
             "Daily min temp (foundation.phase wet-bulb -> rain/snow split)"),
        _met("temperature_max_c", 8.0, -10.0, 30.0, "deg C",
             "Daily max temp (foundation.energy_balance.melt_support)"),
        _met("relative_humidity_mean_pct", 85.0, 30.0, 100.0, "%",
             "RH (foundation.phase.wet_bulb_proxy_stull)"),
        _support("slope_deg", 3.0, 0.0, 30.0, "deg",
                 "Local slope (foundation.terrain TWI + runoff coefficient)"),
        _support("flow_accumulation", 40.0, 1.0, 400.0, "cells",
                 "Upslope contributing area (foundation.terrain TWI, "
                 "foundation.hydrology.flow_concentration)"),
        _support("awc_mm", 150.0, 40.0, 250.0, "mm",
                 "Available water capacity (foundation.hydrology.storage_capacity)"),
    ),
)


FROST_HEAVE = HazardParameterManifest(
    hazard_key="frost_heave",
    output_col="frost_heave_hazard_index",
    # Baselines anchored on a cold, wet late-winter day on a silty soil:
    # the regime where the model is actually active. A summer baseline
    # drives the frozen-state gate to zero and makes every elasticity
    # degenerate, and a bone-dry one starves the freezing front no matter
    # how cold it gets.
    parameters=(
        _met("temperature_min_c", -8.0, -35.0, 10.0, "deg C",
             "Daily min temp (drives freezing degree-days and the front)"),
        _met("temperature_max_c", 0.0, -25.0, 20.0, "deg C",
             "Daily max temp (thawing degree-days, front retreat, thaw support)"),
        _met("precipitation_mm", 8.0, 0.0, 80.0, "mm/day",
             "Daily precip (foundation.phase splits it; snow insulates, "
             "rain feeds the water store)"),
        _support("silt_fraction", 0.45, 0.0, 0.9, "fraction",
                 "Silt content (foundation.soil_state.frost_susceptibility; "
                 "the dominant ice-lensing term)"),
        _support("clay_fraction", 0.20, 0.0, 0.6, "fraction",
                 "Clay content (foundation.soil_state.frost_susceptibility)"),
        _support("awc_mm", 150.0, 40.0, 250.0, "mm",
                 "Available water capacity (foundation.hydrology.storage_capacity)"),
        _support("drainage_limitation", 0.4, 0.0, 1.0, "index",
                 "Drainage limitation from the soil-state engine "
                 "(gates spring thaw weakening)"),
        _support("slope_deg", 3.0, 0.0, 30.0, "deg",
                 "Local slope (foundation.terrain TWI -> shallow groundwater)"),
    ),
)


WET_DRY = HazardParameterManifest(
    hazard_key="wet_dry",
    output_col="wet_dry_hazard_index",
    # Baselines anchored on a moderately expansive clay in a seasonal
    # climate - a soil that actually cycles. A baseline below the clay
    # threshold zeroes the susceptibility and makes every elasticity
    # degenerate, and a baseline where supply and demand happen to balance
    # sits at the bottom of the amplitude term.
    parameters=(
        _met("precipitation_mm", 4.0, 0.0, 80.0, "mm/day",
             "Daily precip (drives the wetting half of every cycle)"),
        _met("temperature_min_c", 8.0, -25.0, 30.0, "deg C",
             "Daily min temp (Hargreaves evaporative demand)"),
        _met("temperature_max_c", 24.0, -10.0, 50.0, "deg C",
             "Daily max temp (Hargreaves demand; drives the drying half)"),
        _met("relative_humidity_mean_pct", 65.0, 10.0, 100.0, "%",
             "RH (foundation.moisture surface wetness + retention)"),
        _support("clay_fraction", 0.35, 0.0, 0.7, "fraction",
                 "Clay content (foundation.soil_state."
                 "shrink_swell_susceptibility; below ~0.2 the soil "
                 "barely moves)"),
        _support("awc_mm", 150.0, 40.0, 250.0, "mm",
                 "Available water capacity (foundation.hydrology."
                 "storage_capacity; a deeper store buffers the swing)"),
        _support("canopy_fraction", 0.3, 0.0, 1.0, "fraction",
                 "Canopy cover (foundation.moisture.surface_retention)"),
    ),
)


SALT_SPRAY = HazardParameterManifest(
    hazard_key="salt_spray",
    output_col="salt_spray_hazard_index",
    # Baselines anchored on a near-shore cell during a moderate onshore
    # blow with light rain - the regime the model is about. An offshore
    # bearing zeroes the gate and makes every other elasticity degenerate,
    # and a calm baseline sits below the whitecap threshold entirely.
    parameters=(
        _met("wind_speed_mps", 12.0, 0.0, 40.0, "m/s",
             "Sustained site wind (whitecap source ~ U^3.41; NOT the gust)"),
        # Deliberately 15 deg off the coast bearing below: sitting exactly
        # on the cosine peak makes dH/dtheta_w identically zero and the
        # direction elasticity degenerate, which would read as "direction
        # does not matter" for the term that matters most.
        _met("wind_direction_deg", 165.0, 0.0, 360.0, "deg",
             "Wind bearing it blows FROM (onshore gate against coast bearing)"),
        _met("precipitation_mm", 1.0, 0.0, 80.0, "mm/day",
             "Daily precip (scavenges salt down AND washes it off - the "
             "response is non-monotonic)"),
        _met("relative_humidity_mean_pct", 85.0, 20.0, 100.0, "%",
             "RH (foundation.moisture surface wetness -> does the salt conduct)"),
        _support("distance_to_coast_km", 2.0, 0.0, 40.0, "km",
                 "Distance inland (foundation.terrain.coastal_exposure; "
                 "transport decay)"),
        _support("coast_bearing_deg", 180.0, 0.0, 360.0, "deg",
                 "Bearing from the cell TO the coast - the other half of "
                 "the onshore gate, and the most consequential support value"),
        _support("fetch_km", 50.0, 1.0, 200.0, "km",
                 "Open-water fetch upwind (limits how much the wind can raise)"),
        _support("wind_exposure", 0.5, 0.0, 1.0, "index",
                 "Terrain wind exposure (foundation.terrain.wind_shelter)"),
    ),
)


WIND_FATIGUE = HazardParameterManifest(
    hazard_key="wind_fatigue",
    output_col="wind_fatigue_hazard_index",
    # Baselines anchored on the regime that actually damages conductors: a
    # steady breeze over smooth terrain on a lightly damped span. A storm
    # baseline sits outside the excitation window and zeroes everything,
    # which is the whole point of the model but makes elasticities useless.
    parameters=(
        _met("wind_speed_mps", 5.0, 0.0, 40.0, "m/s",
             "Sustained site wind. The excitation window is ~1-7 m/s, so "
             "dH/dU CHANGES SIGN - gales are harmless"),
        _met("temperature_mean_c", 5.0, -30.0, 40.0, "deg C",
             "Conductor temperature (cooling raises tension and lowers "
             "self-damping - cold calm nights are worst)"),
        _support("z0_m", 0.03, 0.0002, 1.5, "m",
                 "Surface roughness. dH/dz_0 is NEGATIVE: rough terrain "
                 "raises turbulence, which breaks up coherent shedding"),
        _support("conductor_diameter_m", 0.028, 0.008, 0.05, "m",
                 "Conductor diameter (Strouhal frequency f = 0.185*U/d)"),
        _support("damping_index", 0.2, 0.0, 1.0, "index",
                 "Installed damping (dampers, armour rods) - the main "
                 "engineering control on this hazard"),
    ),
)


THERMAL_SAG = HazardParameterManifest(
    hazard_key="thermal_sag",
    output_col="thermal_sag_hazard_index",
    # Baselines anchored on a hot, sunny, near-calm afternoon on a long span
    # - the regime that actually produces clearance violations. A breezy
    # baseline cools the conductor back toward air temperature and flattens
    # every elasticity, which is itself the model's point.
    parameters=(
        _met("temperature_max_c", 34.0, -20.0, 50.0, "deg C",
             "Daily max air temp. The conductor sits 30-50 C above this "
             "under load on a calm day"),
        _met("wind_speed_mps", 1.0, 0.0, 30.0, "m/s",
             "Sustained site wind. PROTECTIVE here - dH/dU is negative, and "
             "steepest near calm because cooling goes as U^0.6"),
        _met("radiation_wm2", 900.0, 0.0, 1200.0, "W/m2",
             "Solar irradiance (absorbed heat gain)"),
        _support("current_a", 600.0, 0.0, 1200.0, "A",
                 "Circuit loading (Joule heating ~ I^2). A placeholder until "
                 "a per-circuit profile exists, and the most leveraged "
                 "uncalibrated input"),
        # Span and height are set TOGETHER to a buildable, near-critical
        # transmission configuration: 250 m between structures attached at
        # 16 m gives roughly +0.5 m of clearance margin once the conductor
        # is hot. Pairing a long span with a low attachment - which is not a
        # real configuration - puts the baseline deep in violation, saturates
        # the logistic and flattens every elasticity to ~1e-6.
        _support("span_m", 250.0, 80.0, 500.0, "m",
                 "Span length. Sag scales with it while the clearance budget "
                 "does not, so geometry rather than temperature decides "
                 "violations"),
        _support("attachment_height_m", 16.0, 8.0, 40.0, "m",
                 "Conductor attachment height above ground"),
        _support("conductor_diameter_m", 0.028, 0.008, 0.05, "m",
                 "Conductor diameter (projected solar area and convective "
                 "characteristic length)"),
        _support("design_clearance_m", 7.0, 4.0, 12.0, "m",
                 "Regulatory minimum ground clearance"),
    ),
)


GALLOPING = HazardParameterManifest(
    hazard_key="galloping",
    output_col="galloping_hazard_index",
    # Baselines anchored on the regime that actually produces galloping: a
    # wet-glaze event near -2 C, a MODERATE ice load, and a crosswind inside
    # the excitation band on a long slack span.
    #
    # Two baseline choices carry the model's claims and must not be
    # "improved" toward more extreme weather:
    #
    #   1. ice_load_index sits at 2.0, near the PEAK of the non-monotonic
    #      Den Hartog response. Raising it to a severe icing load moves the
    #      baseline DOWN the curve (a thick deposit tends back toward a
    #      symmetric, stable section), and the elasticity on ice load would
    #      then read negative - correct for the model, but it hides that the
    #      response is non-monotonic rather than protective.
    #   2. temperature_mean_c sits at -2 C, in the wet-growth band. A colder
    #      baseline rimes the deposit, drives eccentricity to ~0 and flattens
    #      every other elasticity to noise.
    parameters=(
        _met("temperature_mean_c", -2.0, -30.0, 5.0, "deg C",
             "Mean air temp. Sets deposit SHAPE, not amount: wet glaze near "
             "-1 C is eccentric and unstable, cold rime is symmetric and "
             "stable"),
        _met("wind_speed_mps", 10.0, 0.0, 40.0, "m/s",
             "Sustained site wind. NON-MONOTONIC - an excitation band, so a "
             "gale is safer than a moderate breeze"),
        _met("wind_direction_deg", 30.0, 0.0, 360.0, "deg",
             "Wind direction. Only the component NORMAL to the conductor "
             "changes the angle of attack, so orientation alone can remove "
             "the hazard"),
        _support("ice_load_index", 2.0, 0.0, 15.0, "index",
                 "Accumulated icing exposure from the Ice hazard gold. The "
                 "dominant input and the least certain: it is an index, not a "
                 "measured radial thickness, so a cell's POSITION on the "
                 "non-monotonic load curve is uncertain"),
        _support("span_m", 300.0, 80.0, 500.0, "m",
                 "Span length. Amplitude scales with it while phase spacing "
                 "does not, so geometry decides whether instability becomes "
                 "contact"),
        _support("sag_fraction", 0.03, 0.01, 0.06, "fraction",
                 "Static sag as a fraction of span. A slacker conductor is "
                 "freer to swing"),
        _support("phase_spacing_m", 4.0, 2.0, 10.0, "m",
                 "Phase-to-phase conductor spacing - the distance the "
                 "amplitude has to close for a flashover"),
        _support("line_bearing_deg", 90.0, 0.0, 180.0, "deg",
                 "Line orientation, which with wind direction sets the "
                 "crosswind component"),
        _support("wind_exposure", 0.7, 0.0, 1.0, "fraction",
                 "Terrain wind exposure; its complement shelters the span"),
    ),
)


ALL_MANIFESTS: dict[str, HazardParameterManifest] = {
    m.hazard_key: m for m in (
        WIND, DROUGHT, ICE, SNOW, SOIL, THERMAL, CORROSION,
        SNOW_SHEDDING, LINE_SLAP, FLOOD, FROST_HEAVE, WET_DRY,
        SALT_SPRAY, WIND_FATIGUE, THERMAL_SAG, GALLOPING,
    )
}
