"""How much does a HAND-SET model constant actually matter?

Why this exists
---------------
``sensitivity/parameters.py`` sweeps ``_met``, ``_support`` and ``_chem``
specs - the model's INPUTS. Nothing in that module perturbs the model's
own CONFIG, so no hand-set constant in this repository has ever been shown
to matter or not to matter. That is the gap this closes.

It is not a substitute for estimation. Where a measurement exists the
repository calibrates against it - salt spray's ``max_dry_flux`` went from
60.0 to 4.73 against NADP TDep, corrosion's rate against ISO 9223 - and
where none exists a constant is set by judgement. The useful question in
that second case is not "what is the optimum" but "does the answer depend
on it at all", because:

* a constant the output is INSENSITIVE to can stay hand-set without
  apology, and fitting it would be fitting noise;
* a constant the output is SENSITIVE to is a measurement that needs
  acquiring, and naming which ones those are is the actionable result.

Method
------
One-at-a-time sweep over a declared range, holding everything else at its
default, with the pipeline re-run per point. Reported as the span of the
hazard index over the range and as an elasticity at the default. OAT is
deliberate and its limitation is stated: it cannot see interactions, so a
constant that reads inert here could still matter jointly. It answers the
cheaper question - "is this one obviously consequential" - on a fixture
small enough to run per point.

A SENSITIVITY IS A STATEMENT ABOUT A REGIME, not about a model, and that
is the second limitation. Measured for two hazards both ways::

    thermal_sag          shared snow fixture   own regime (hot calm sun)
      forced_exponent               267.8%                        0.0%
      forced_coefficient            159.1%                        0.0%
      natural_coefficient             2.9%                       23.0%

    wind_fatigue         shared snow fixture   own regime (steady band)
      bending.scale                  18.5%                       87.1%
      endurance_limit                17.3%                       81.7%
      flow.high_mps                  35.3%                        0.0%

Both flips are physically right, which is the point: in calm air forced
convection is irrelevant and natural convection carries the heat balance,
and in a wind the reverse. A single ranking per hazard would have been
wrong in both directions. So each hazard is swept in its OWN conformance
regime, and a ranking should be read as "in this regime" - sweeping the
other declared regimes is the obvious extension and is not done here.

Usage::

    .venv/bin/python examples/measure_config_sensitivity.py [--hazard snow_shedding]
"""

from __future__ import annotations

import argparse
import datetime
import logging
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))

logger = logging.getLogger("config_sensitivity")

N_DAYS = 180
START = datetime.date(2020, 1, 1)


@dataclass(frozen=True)
class ConfigParam:
    """One hand-set constant, its path in the config, and its range."""

    #: Dotted path from the model config root, e.g. "sleeve.dry_collection_floor".
    path: str
    lo: float
    hi: float
    units: str
    #: Why this range, and what the constant is for.
    note: str
    #: True when a measurement could in principle pin it down.
    measurable: bool = True


#: The constants added for the conductor sleeve and the snow/conductor bond.
#: Every one is literature-shaped and NONE is fitted to an observed release,
#: which is why they are the first set to be swept.
SLEEVE_PARAMS: tuple[ConfigParam, ...] = (
    ConfigParam("sleeve.dry_collection_floor", 0.0, 0.6, "fraction",
                "Collection efficiency floor for dry snow. 0.0 reproduces "
                "the defect where a -8 C storm loads nothing."),
    ConfigParam("sleeve.melt_kg_m2_per_degree_day", 0.5, 4.0, "kg/m2/K/day",
                "Degree-day ablation of the sleeve."),
    ConfigParam("sleeve.melt_threshold_c", -2.0, 2.0, "deg C",
                "Temperature above which the sleeve ablates."),
    ConfigParam("sleeve.max_load_kg_m2", 20.0, 60.0, "kg/m2",
                "Ceiling of the sleeve recursion; shares a value with "
                "intensity.load_saturation_kg_m2 by design."),
    ConfigParam("sleeve.present_load_kg_m2", 0.02, 1.0, "kg/m2",
                "Load above which the persistence counter runs."),
    ConfigParam("load_instability.bond_threshold_c", -6.0, 0.0, "deg C",
                "Below this the sleeve is frozen hard on and instability "
                "is zero. Sits on a fixture value at its default, which is "
                "a reason to check it."),
    ConfigParam("load_instability.bond_scale_c", 0.5, 6.0, "deg C",
                "Degrees from the threshold to a fully lubricated bond."),
    ConfigParam("load_instability.sinter_strength", 0.0, 1.0, "fraction",
                "How much a fortnight of sintering damps the weakness."),
    ConfigParam("load_instability.sinter_floor", 0.1, 1.0, "fraction",
                "Floor on the sintering damping; 1.0 disables sintering."),
)


#: Hazards whose constants are declared below. Every pipeline here takes
#: its model config as an optional first argument and every runner in
#: ``generate_all_hazards`` constructs it with NO argument, so overriding
#: the class is enough to reach any of them without a bespoke runner.
#: FROST HEAVE's own config carries a CALIBRATION STATUS block naming its
#: judgement calls, and claims ``optimal_rate_mm_day`` is "the parameter
#: most worth calibrating against local heave observations". Sweeping it is
#: how that claim gets checked rather than inherited.
FROST_HEAVE_PARAMS: tuple[ConfigParam, ...] = (
    ConfigParam("segregation.optimal_rate_mm_day", 2.0, 20.0, "mm/day",
                "Frost-penetration rate at which lensing is most effective. "
                "The config calls this the parameter most worth calibrating."),
    ConfigParam("segregation.rate_sigma_mm_day", 2.0, 14.0, "mm/day",
                "Width of that rate window."),
    ConfigParam("segregation.heave_scale_mm_per_day", 2.0, 14.0, "mm/day",
                "Converts segregation potential into a heave rate."),
    ConfigParam("segregation.ice_richness_reference_mm", 5.0, 80.0, "mm",
                "Accumulated heave at which the thaw arm's ice gate "
                "saturates. Measured to bind on 13.75 % of the strongest "
                "conformance regime's days."),
    ConfigParam("segregation.heave_relaxation_mm_per_dd", 0.0, 0.6,
                "mm/degree-day",
                "Settling of accumulated heave as lenses melt. Zero makes a "
                "cell read as permanently heaved from its first winter."),
    ConfigParam("segregation.max_cumulative_heave_mm", 50.0, 300.0, "mm",
                "Ceiling of the heave recursion, and the index's fixed "
                "reference for it - so this sets the term's whole scale."),
    ConfigParam("frost_depth.coefficient_m_per_sqrt_dd", 0.01, 0.08,
                "m/sqrt(degree-day)",
                "Lumped Stefan / modified-Berggren constant, NOT derived "
                "from measured soil thermal properties."),
    ConfigParam("susceptibility.silt_weight", 0.4, 1.0, "weight",
                "Casagrande/Beskow ordering is standard; the config says "
                "the exact value is a judgement call."),
    ConfigParam("susceptibility.clay_weight", 0.0, 0.7, "weight",
                "As above, for clay."),
    ConfigParam("thaw_weakening.ice_exponent", 0.5, 3.0, "exponent",
                "How sharply the thaw arm's ice gate closes; p > 1 demands "
                "a genuinely ice-rich profile."),
)

#: THERMAL SAG. Only CONFIG-ONLY constants are declared. Its asset
#: attributes - ``current_a``, ``span_m``, ``design_clearance_m``,
#: ``conductor_diameter_m`` - are supplied by the support frame on every
#: real run, so their ``default_*`` config values are dead there and
#: sweeping them would read 0.0 % for the wrong reason. They are INPUTS and
#: are already covered by ``sensitivity.parameters.THERMAL_SAG``.
#:
#: That also means this hazard's headline claim is tested elsewhere: its
#: calibration note says "a per-circuit loading profile is the single
#: biggest improvement available to this model", which is about
#: ``current_a`` - an input in the existing manifest, not a constant here.
THERMAL_SAG_PARAMS: tuple[ConfigParam, ...] = (
    ConfigParam("heat_balance.natural_coefficient", 1.5, 7.0, "W/m2/K",
                "Natural-convection coefficient. The config says the "
                "convection pair is NOT calibrated and that it sets the "
                "absolute conductor temperature, which sag follows."),
    ConfigParam("heat_balance.forced_coefficient", 1.0, 4.5, "W/m2/K",
                "Forced-convection coefficient; the other half of the "
                "uncalibrated pair."),
    ConfigParam("heat_balance.forced_exponent", 0.3, 0.9, "exponent",
                "Wind-speed exponent on forced convection."),
    ConfigParam("heat_balance.emissivity", 0.2, 0.95, "fraction",
                "Radiative loss. Weathered conductor runs high, bright new "
                "conductor low; a real value is a surface condition."),
    ConfigParam("heat_balance.absorptivity", 0.2, 0.95, "fraction",
                "Solar gain, and physically correlated with emissivity - "
                "which a one-at-a-time sweep cannot see."),
    ConfigParam("heat_balance.parallel_wind_floor", 0.1, 1.0, "fraction",
                "Floor on the wind-direction factor, so a wind blowing "
                "along the span still cools it somewhat."),
    ConfigParam("geometry.reference_sag_fraction", 0.01, 0.06, "fraction",
                "Sag at the reference condition as a fraction of span."),
    ConfigParam("geometry.violation_scale_m", 0.1, 2.0, "m",
                "Softness of the clearance-violation term, which carries "
                "the largest index weight."),
    ConfigParam("geometry.sag_exceedance_threshold_m", 0.1, 1.5, "m",
                "Sag increase counted as an exceedance day."),
)

#: WIND FATIGUE. Its calibration note is explicit about which side is
#: uncalibrated: "the flow-side numbers are literature-anchored ... the
#: damage-side numbers are not", naming ``BendingStrainConfig.scale`` and
#: the S-N anchor. Both sides are swept so the claim can be compared
#: rather than taken.
WIND_FATIGUE_PARAMS: tuple[ConfigParam, ...] = (
    ConfigParam("bending.strand_diameter_m", 2.0e-3, 8.0e-3, "m",
                    "Outer strand diameter in the Poffenberger-Swart "
                    "strain. NOT bending.scale, which this and the four "
                    "below now derive: that became a read-only property "
                    "when the lumped 500.0 was replaced by the P-S "
                    "geometry, so sweeping it raised rather than measured."),
        ConfigParam("bending.flexural_rigidity_nm2", 400.0, 4000.0, "N m2",
                    "Conductor EI, and the one P-S input this index CANNOT "
                    "see: measured span 1.1e-08 across a 10x range. P-S is "
                    "genuinely sensitive to it - the scale runs 1509 to "
                    "1291 - but the strain term normalises by a reference "
                    "built from the same scale, so it cancels there, and "
                    "the only other path is the ABSOLUTE 150 microstrain "
                    "endurance limit. At 400 N m2 strain reaches ~132, "
                    "still under the limit, so EI can never cross it "
                    "within any plausible range. The four inputs that do "
                    "register are the four whose ranges can."),
        ConfigParam("bending.tension_n", 10000.0, 60000.0, "N",
                    "Everyday tension. Raising it LOWERS the strain scale - "
                    "1842 at 14 kN against 1000 at 56 kN - because a "
                    "tighter conductor bends less at the clamp."),
        ConfigParam("bending.mass_per_length_kg_m", 0.5, 4.0, "kg/m",
                    "Unit mass, which sets the natural frequency."),
        ConfigParam("bending.measurement_offset_m", 0.03, 0.2, "m",
                    "The 89 mm standard offset from the clamp at which "
                    "P-S strain is defined."),
        ConfigParam("damage.endurance_limit_microstrain", 50.0, 400.0,
                "microstrain",
                "The S-N endurance limit, and ALSO the index's fixed "
                "reference for the strain term - so its sensitivity "
                "conflates physics with normalisation, like frost heave's "
                "max_cumulative_heave_mm."),
    ConfigParam("damage.reference_strain_microstrain", 100.0, 400.0,
                "microstrain",
                "The other half of the S-N anchor the config says must be "
                "calibrated against measured conductor strain."),
    ConfigParam("conductor.strouhal", 0.12, 0.26, "dimensionless",
                "Vortex-shedding number, ~0.185 and literature-anchored - "
                "so a LARGE sensitivity here would be reassuring and a "
                "small one would mean the model barely uses it."),
    ConfigParam("conductor.max_amplitude_ratio", 0.1, 1.0, "Y/d",
                "Cap on antinode amplitude over diameter."),
    ConfigParam("flow.reference_ti", 0.05, 0.35, "fraction",
                "Turbulence intensity at which the steadiness term is "
                "centred; aeolian vibration needs smooth flow."),
    ConfigParam("flow.ti_exponent", 1.0, 6.0, "exponent",
                "How sharply turbulence suppresses vibration."),
    ConfigParam("flow.low_mps", 0.3, 2.5, "m/s",
                "Lower edge of the aeolian wind band, ~1 m/s and standard."),
    ConfigParam("flow.high_mps", 4.0, 12.0, "m/s",
                "Upper edge of that band, ~7 m/s and standard."),
    ConfigParam("flow.edge_sigma_mps", 0.5, 4.0, "m/s",
                "Softness of both band edges."),
)

#: The remaining hazards. Blend weights (``w_*``, ``c1_``..) are
#: DELIBERATELY ABSENT: those are the composite-weight question, which has
#: its own estimator in ``validation/fitting.py``, and sweeping them here
#: would confuse "is this constant consequential" with "are these weights
#: right". True physical constants are absent for the opposite reason -
#: air density and Stefan-Boltzmann are not hand-set.
REMAINING_PARAMS: dict[str, tuple[ConfigParam, ...]] = {
    "corrosion": (
        ConfigParam("tow.rh_wet_threshold_pct", 65.0, 95.0, "%",
                    "RH above which a surface counts as wet. ISO 9223 reasons in time of wetness,"
                    "so this threshold sets the whole exposure."),
        ConfigParam("tow.rh_dry_threshold_pct", 40.0, 75.0, "%",
                    "RH below which it counts as dry; the hysteresis partner."),
        ConfigParam("tow.frozen_penalty", 0.0, 1.0, "fraction",
                    "How much freezing suppresses wetness. Zero says ice is as corrosive as"
                    "liquid water."),
        ConfigParam("tow.dew_boost", 0.0, 0.5, "fraction",
                    "Added wetness from dew formation, which no input measures."),
        ConfigParam("marine.alpha", 0.0, 2.0, "fraction",
                    "Marine chloride amplification - but it CANNOT amplify "
                    "the marine end. The index path divides by a reference "
                    "of deposition_max * (1 + alpha), so a fully marine "
                    "cell (M = 1) is alpha-free by construction and only a "
                    "cell with M < 1 moves at all; raising alpha ATTENUATES "
                    "the inland end rather than lifting the coastal one. "
                    "Its effect on the ISO 9223 rate is zero whenever "
                    "measured deposition is supplied, which is the "
                    "configured path."),
        ConfigParam("temperature.gamma", 0.0, 0.08, "1/K",
                    "Arrhenius-shaped temperature acceleration of the rate."),
    ),
    "salt_spray": (
        ConfigParam("generation.whitecap_exponent", 2.5, 4.5, "exponent",
                    "Monahan & O'Muircheartaigh whitecap law, ~3.4 and the "
                    "one number this config calls literature-anchored. It "
                    "reaches the index only below 10 m/s of effective wind: "
                    "source_strength clips W against W(10 m/s), so a windier "
                    "day generates the same salt whatever this is set to. "
                    "Measured 0.0 % at 11.14 m/s effective and 6.8 % at "
                    "6.4 m/s - the same constant, two regimes, and only the "
                    "second says anything about it."),
        ConfigParam("generation.whitecap_coefficient", 1.0e-06, 1e-05,
                    "coefficient",
                    "Its prefactor, and EXACTLY unidentifiable from the "
                    "index at any wind speed: it multiplies both W and the "
                    "reference W(10 m/s), so it cancels identically in "
                    "their ratio. The exponent does not cancel - the ratio "
                    "keeps it as (U/10)^n - which is why that one measures "
                    "6.8 % below the cap and this one measures zero. "
                    "Calibrating it can only move the absolute whitecap "
                    "column, never the hazard."),
        ConfigParam("generation.whitecap_threshold_mps", 1.0, 6.0, "m/s",
                    "Wind speed at which whitecaps start producing aerosol."),
        ConfigParam("transport.coastal_lambda_per_km", 0.01, 0.2, "1/km",
                    "Inland decay of airborne salt - except that nothing in "
                    "this hazard consumes it. coastal_exposure is computed "
                    "from it and PUBLISHED, while airborne_concentration "
                    "uses transport_decay_length_km and the raw distance "
                    "instead, so the knob moves a diagnostic column and "
                    "never the index. Measured: moves 1 column, not the "
                    "index."),
        ConfigParam("deposition.max_dry_flux_mg_m2_day", 1.0, 60.0, "mg/m2/day",
                    "CALIBRATED against NADP TDep from 60.0 to 4.73 - so this is a control: a"
                    "calibrated constant should still matter, and if it does not then the"
                    "calibration bought nothing."),
        ConfigParam("deposition.max_wet_flux_mg_m2_day", 30.0, 200.0, "mg/m2/day",
                    "The wet arm's ceiling, and part of the index's own reference."),
        ConfigParam("chemistry.flashover_wetness_exponent", 0.5, 3.0, "exponent",
                    "How sharply wetness converts surface salt into flashover risk."),
    ),
    "galloping": (
        ConfigParam("ice_shape.lift_slope_gain", 1.0, 12.0, "gain",
                    "Named by this config as not fitted; sets where Den Hartog instability peaks"
                    "in ice load."),
        ConfigParam("ice_shape.thickness_symmetry_scale", 0.2, 3.0, "scale",
                    "The other named one: how asymmetric a deposit must be."),
        ConfigParam("amplitude.amplitude_coefficient", 0.02, 1.0, "coefficient",
                    "Named as setting metres of motion, which is why the output is a relative"
                    "ranking rather than a predicted amplitude."),
        ConfigParam("wind.low_mps", 2.0, 9.0, "m/s",
                    "Lower edge of the galloping wind band."),
        ConfigParam("wind.high_mps", 12.0, 30.0, "m/s",
                    "Upper edge of that band."),
    ),
    "wet_dry": (
        ConfigParam("damage.strain_per_unit_saturation", 0.01, 0.2, "strain",
                    "Swell strain per unit saturation change - the quantity the whole Miner"
                    "accumulation is built on."),
        ConfigParam("damage.strain_reference", 0.005, 0.08, "strain",
                    "Reference strain in the fatigue law; its partner, and the two together set"
                    "whether damage reaches 1.0 at all."),
        ConfigParam("damage.exponent", 1.5, 4.0, "exponent",
                    "Fatigue exponent. eec7f5b recorded the Miner reference BINDING on 22.9 % of"
                    "the conformance fixture and reaching 9.74, which is ten times the fatigue"
                    "life - this is the likely cause."),
        ConfigParam("susceptibility.clay_threshold", 0.1, 0.4, "fraction",
                    "Clay fraction below which a soil does not shrink-swell."),
        ConfigParam("crack.open_rate", 0.002, 0.05, "1/day",
                    "How fast desiccation cracks open."),
        ConfigParam("soil_water.k_drain", 0.05, 0.5, "1/day",
                    "Drainage rate of the soil store."),
    ),
    "thermal": (
        ConfigParam("threshold.hot_day_c", 27.0, 38.0, "deg C",
                    "Hot-day threshold. 32.2 C is 90 F, a convention rather than a fitted value."),
        ConfigParam("thermal_cycle.kappa", 1.0, 2.0, "exponent",
                    "Cycle-damage exponent."),
        ConfigParam("chronic.kappa_baseline", 1.0, 2.5, "exponent",
                    "Chronic accumulation exponent; the chronic term carries weight in the"
                    "combined index but not in the split arms."),
    ),
    "ice": (
        ConfigParam("freezing.sigma_c", 1.0, 5.0, "deg C",
                    "Width of the freezing transition. Narrow makes the "
                    "hazard a near-threshold switch at 0 C."),
        ConfigParam("phase.rain_threshold_c", 0.5, 4.0, "deg C",
                    "Above this everything falls as rain. The accretion "
                    "model cannot see freezing rain from surface met, so "
                    "the phase thresholds ARE the discrimination."),
        ConfigParam("phase.snow_threshold_c", -4.0, -0.5, "deg C",
                    "Below this everything falls as snow; the partner "
                    "threshold, and the pair set the mixed band."),
        ConfigParam("efficiency.rh_threshold_pct", 50.0, 90.0, "%",
                    "Minimum humidity for efficient accretion. Live, "
                    "unlike the temperature Gaussian that used to be "
                    "declared alongside it - see this hazard's config."),
        ConfigParam("efficiency.wind_optimal_mps", 2.0, 12.0, "m/s",
                    "Wind at which retention peaks."),
        ConfigParam("efficiency.wind_max_mps", 10.0, 35.0, "m/s",
                    "Wind above which shedding dominates."),
    ),
    "snow": (
        ConfigParam("wet_snow_band.t_wet_c", -1.0, 2.0, "deg C",
                    "Centre of the wet-snow adhesion band."),
        ConfigParam("wet_snow_band.sigma_c", 0.5, 4.0, "deg C",
                    "Its width. At 1.5 the band is 0.0012 at -5 C, which is what made the"
                    "composite near-blind to the 28 % of snow events below -5 C until load"
                    "stopped being multiplied by it."),
        ConfigParam("sticking.wind_optimal_mps", 1.0, 10.0, "m/s",
                    "Wind at which snow sticks best - the bell this hazard and the conductor"
                    "sleeve both read."),
        ConfigParam("sticking.rh_threshold_pct", 50.0, 90.0, "%",
                    "RH above which sticking is significant."),
        ConfigParam("phase.snow_water_ratio", 0.05, 0.2, "ratio",
                    "Snow depth to water equivalent."),
    ),
    "wind": (
        ConfigParam("terrain.gamma", 0.2, 1.0, "exponent",
                    "Topographic speed-up exponent. 582c281 found this chain had a GAIN where a"
                    "correction belonged, so its scale is load-bearing."),
        ConfigParam("terrain.f_s_max", 1.0, 3.0, "factor",
                    "Cap on topographic amplification - the one that was doing the physics when"
                    "the roughness factor was a gain."),
        ConfigParam("coastal.alpha", 0.0, 1.0, "fraction",
                    "Coastal exposure amplification."),
        ConfigParam("coastal.lambda_decay", 0.02, 0.4, "1/km",
                    "Inland decay of that amplification."),
        ConfigParam("gust.g_max", 1.3, 3.0, "factor",
                    "Cap on the gust factor. The index is now a single pressure term, so anything"
                    "touching pressure is the whole model."),
    ),
    "soil": (
        ConfigParam("et.hargreaves_coeff", 0.0015, 0.0035, "coefficient",
                    "Hargreaves reference-ET constant, 0.0023 and standard."),
        ConfigParam("threshold.field_capacity_fraction", 0.5, 0.8, "fraction",
                    "Field capacity as a fraction of storage. The support "
                    "builder hardcoded this same 0.65 as a literal, so "
                    "retuning it here used to leave field_capacity_mm "
                    "behind silently; now both read one config. "
                    "wilting_point_fraction is NOT declared alongside it: "
                    "the soil pipeline never reads that one, only its own "
                    "ordering validator does."),
        ConfigParam("water_balance.k_drain", 0.05, 0.5, "1/day",
                    "Drainage rate. Soil's index is now its anomaly term alone, so anything"
                    "shaping the store shapes everything."),
    ),
    "drought": (
        ConfigParam("shrink_swell.clay_threshold", 0.1, 0.3, "fraction",
                    "Clay fraction below which shrink-swell is negligible."),
        ConfigParam("shrink_swell.clay_scale", 0.2, 0.8, "scale",
                    "How fast susceptibility rises above it."),
        ConfigParam("chronic.kappa", 1.0, 2.5, "exponent",
                    "Chronic exponent. Drought is the one composite here whose weights were"
                    "FITTED and improved, 0.770 to 0.802, so its constants deserve the same"
                    "scrutiny."),
    ),
    "flood": (
        ConfigParam("antecedent.saturating_precip_mm", 25.0, 150.0, "mm",
                    "Antecedent rainfall at which the wetness term saturates."),
        ConfigParam("terrain.twi_reference", 6.0, 20.0, "TWI",
                    "Reference topographic wetness index. Measured TWI sat at the 92nd percentile"
                    "against this 12.0, so it was never saturating."),
        ConfigParam("terrain.groundwater_alpha", 0.02, 0.4, "1/day",
                    "Shallow groundwater response rate."),
        ConfigParam("runoff.k_drain", 0.05, 0.5, "1/day",
                    "Soil store drainage."),
        ConfigParam("phase.slope", 0.5, 5.0, "1/K",
                    "Sharpness of the rain-snow phase split."),
    ),
    "tropical_cyclone": (
        ConfigParam("surge.reach_km", 2.0, 30.0, "km",
                    "Inland reach of surge. Its input was once CONSTANT, which made three"
                    "measurements give three answers, so its scale matters."),
        ConfigParam("wind.duration_threshold_mps", 12.0, 25.0, "m/s",
                    "Sustained wind counted as damaging duration. 17.49 m/s is 34 knots, a"
                    "convention."),
    ),
}

HAZARD_PARAMS: dict[str, tuple[ConfigParam, ...]] = {
    "frost_heave": FROST_HEAVE_PARAMS,
    "thermal_sag": THERMAL_SAG_PARAMS,
    "wind_fatigue": WIND_FATIGUE_PARAMS,
    **REMAINING_PARAMS,
}


def _patch_pipeline(hazard: str, overrides: dict) -> tuple:
    """Make a no-argument pipeline construction pick up ``overrides``.

    The pipeline class is replaced in BOTH its defining module and in
    ``generate_all_hazards``, because the runners there use a mix of
    top-level and function-level imports and a name bound at import time
    would otherwise miss the patch. Returns what is needed to undo it.
    """
    import importlib

    import generate_all_hazards as G

    camel = "".join(part.title() for part in hazard.split("_"))
    cls_name = f"{camel}HazardPipeline"
    cfg_name = f"{camel}HazardModelConfig"
    mod = importlib.import_module(f"hazard_platform.hazards.{hazard}.pipeline")
    cfg_mod = importlib.import_module(f"hazard_platform.hazards.{hazard}.config")
    original = getattr(mod, cls_name)
    config = getattr(cfg_mod, cfg_name)()
    for path, value in overrides.items():
        _set(config, path, value)

    class Patched(original):  # type: ignore[misc, valid-type]
        def __init__(self, cfg: object = None) -> None:
            super().__init__(cfg if cfg is not None else config)

    setattr(mod, cls_name, Patched)
    had_g = hasattr(G, cls_name)
    g_original = getattr(G, cls_name, None)
    if had_g:
        setattr(G, cls_name, Patched)
    return mod, cls_name, original, had_g, g_original


def _unpatch(state: tuple) -> None:
    import generate_all_hazards as G

    mod, cls_name, original, had_g, g_original = state
    setattr(mod, cls_name, original)
    if had_g:
        setattr(G, cls_name, g_original)


def _run_hazard(
    hazard: str,
    overrides: dict,
    grid: object,
    met: object,
    support: dict | None = None,
    frame: bool = False,
) -> float:
    """Mean hazard index under ``overrides``, via the shared runner.

    With ``frame=True`` the whole gold frame comes back instead of the
    mean index, which is what tells an INERT constant apart from an
    UNIDENTIFIABLE one.

    Uses ``generate_all_hazards``' own runner so the support frames,
    upstream gold and column contracts are exactly the ones every other
    harness sees - this measures the shipped pipeline, not a reimplemented
    one.
    """
    import generate_all_hazards as G

    state = _patch_pipeline(hazard, overrides)
    builder_name = f"_{hazard}_support"
    builder = getattr(G, builder_name, None)
    if builder is not None:
        # ALWAYS, not only when the regime overrides something. Every
        # support builder ends in ``_with_real()``, which overlays
        # measured terrain and soils from a 1.7 GB cache, so an unpinned
        # sweep reports a baseline - and with it every "% of base" - that
        # belongs to this machine's cache on the day it ran. The span
        # itself is a within-run difference and survives that; the
        # fraction it is quoted as does not.
        #
        # The regime's own asset and soil overrides go on top of the
        # pinned support row - the same flattening the conformance
        # harness does, so a per-cell sweep in the demo builders cannot
        # be mistaken for a sensitivity to the constant under test.
        import validate_physics_conformance as V

        def patched(grid_in: object, _orig: object = builder) -> object:
            frame = _orig(grid_in)
            flat = frame.copy()
            template = V._pinned_template(hazard, frame)
            for column in frame.columns:
                if column in V.IDENTITY:
                    continue
                flat[column] = template[column]
            for column, value in support.items():
                flat[column] = value
            return flat

        setattr(G, builder_name, patched)
    try:
        ctx = G.RunContext(
            grid=grid, met=met,
            domain=G.load_domain_config(G.DOMAIN_CONFIG),
            start=START, end=START + datetime.timedelta(days=N_DAYS - 1),
        )
        gold = {s.key: s.runner for s in G.HAZARDS}[hazard](ctx)
    finally:
        _unpatch(state)
        if builder is not None:
            setattr(G, builder_name, builder)
    if frame:
        return gold
    return float(gold[_index_column(hazard, gold.columns)].mean())


def _index_column(hazard: str, columns: object) -> str:
    """The hazard's composite index column, by an ORDERED preference.

    Not a pattern match. ``wind`` and ``soil`` name theirs plainly
    ``hazard_index`` while the other fifteen prefix it, and a suffix test
    for ``_hazard_index`` matched neither - both sweeps died on
    StopIteration after the baseline run. A looser test would have been
    worse: ``soil`` also publishes ``surface_wetness_index``, so
    "something ending in _index" could have picked a TERM and reported
    its sensitivity as the composite's.

    Raises naming the candidates, because picking the wrong column is a
    silent wrong answer and failing is not.
    """
    names = list(columns)
    for candidate in (
        f"{hazard}_hazard_index", f"{hazard}_support_index", "hazard_index",
    ):
        if candidate in names:
            return candidate
    raise KeyError(
        f"{hazard}: no composite index column among "
        f"{[c for c in names if c.endswith('_index')]}",
    )


def _get(obj: object, path: str) -> float:
    for part in path.split("."):
        obj = getattr(obj, part)
    return float(obj)


def _set(obj: object, path: str, value: float) -> None:
    parts = path.split(".")
    for part in parts[:-1]:
        obj = getattr(obj, part)
    setattr(obj, parts[-1], value)


def _wet_then_burst(part: pd.DataFrame) -> pd.DataFrame:
    """Antecedent wetting, then one heavy day - flood's own shape."""
    part = part.copy()
    part["precipitation_mm"] = 8.0
    part.loc[part.index[-1], "precipitation_mm"] = 90.0
    return part


def _dry_spell(part: pd.DataFrame) -> pd.DataFrame:
    """A rainless run after one wetting day, for the two dry hazards."""
    part = part.copy()
    part["precipitation_mm"] = 0.0
    part.loc[part.index[0], "precipitation_mm"] = 20.0
    return part


def _sweep_regimes() -> dict:
    """One regime per hazard that the conformance suite does not cover.

    THE SHARED SNOW FIXTURE IS NOT A NEUTRAL DEFAULT. Ten of the
    seventeen hazards have no conformance suite, so before this table
    they all fell through to ``_fixture()`` - a snow-loading frame. On it
    drought sees 15 mm/day of precipitation, so every drought constant
    would have measured at or near 0.0 % span and the sweep would have
    reported a dozen "inconsequential" parameters that are merely out of
    season. That is the same failure the docstring below records for
    ``wind_fatigue``, and it is silent in exactly the same way: a
    parameter that cannot fire and a parameter that does not matter both
    read zero.

    So each entry states the conditions the hazard was built for. These
    are NOT calibration targets and nothing is fitted to them; they are
    the operating point at which a sensitivity is worth quoting, and
    every number out of this sweep is a statement about that point only.
    """
    import validate_physics_conformance as V

    return {
        # ISO 9223 time of wetness needs warmth AND humidity together.
        "corrosion": V.Regime(
            name="warm_marine_humid",
            met={"temperature_mean_c": 20.0, "temperature_min_c": 16.0,
                 "temperature_max_c": 25.0, "relative_humidity_mean_pct": 88.0,
                 "relative_humidity_max_pct": 97.0, "precipitation_mm": 2.0,
                 "wind_speed_mps": 5.0},
            # NOT 1.0, and the first run of this sweep is why. The demo
            # support frame pins marine_exposure_index at exactly 1.000
            # for every cell, and at M = 1 the marine amplification
            # cancels EXACTLY against its own normalisation reference -
            # the kernel multiplies by (1 + alpha*M) and the reference
            # divides by (1 + alpha) - so alpha measured 0.0 % span on a
            # saturated input, the same artefact that made the cyclone
            # surge term read three different numbers. An interior value
            # makes the constant identifiable at all.
            support={"marine_exposure_index": 0.4},
        ),
        # Both deposition arms must be live, or sweeping either reads
        # zero: whitecap generation needs wind, the wet arm needs rain.
        "salt_spray": V.Regime(
            name="coastal_blow",
            # 8 m/s, NOT the 14 m/s this regime started at. The
            # generation term is clip(W / W(whitecap_reference_mps), 0, 1)
            # with the reference at 10 m/s, so it SATURATES at 10 m/s of
            # effective wind: 14 m/s declared came out at 11.14 m/s after
            # the wind pipeline's site adjustment, the ratio hit 1.44, and
            # all four Monahan constants were absorbed by the clip -
            # measured as four identical "moves 1 column, not the index"
            # verdicts. Above 10 m/s the whitecap law cannot influence
            # this hazard at all, which is worth knowing on its own.
            met={"temperature_mean_c": 12.0, "temperature_min_c": 8.0,
                 "temperature_max_c": 15.0, "wind_speed_mps": 8.0,
                 "gust_speed_mps": 11.0, "relative_humidity_mean_pct": 80.0,
                 "precipitation_mm": 3.0},
            # MEASURED 0.0 on the pinned cell, and every one of this
            # hazard's seven constants read 0.0 % span because of it.
            # ``source_strength`` takes open water as a NECESSARY
            # multiplicative factor - its docstring says "there has to be
            # water upwind to generate it" - but what the support frame
            # supplies is the WITHIN-CELL water fraction from NLCD class
            # 11, which is 0.0 for 73.3 % of 60 real Rhode Island cells
            # (median 0.0), the pinned cell included even though it sits
            # 1.67 km from the coast with 80 km of fetch. A cell with no
            # pond inside it therefore generates no sea salt at all.
            #
            # That is a defect in the INPUT SEMANTICS, not in this sweep,
            # and it is recorded in the salt_spray config rather than
            # patched here. An interior value makes the seven constants
            # measurable at all; it does not make the model right.
            support={"open_water_fraction": 0.35},
        ),
        # The hot arm. Thermal's cold arm is a SEPARATE operating point
        # and these spans say nothing about it.
        "thermal": V.Regime(
            name="hot_spell",
            met={"temperature_mean_c": 30.0, "temperature_min_c": 24.0,
                 "temperature_max_c": 37.0, "radiation_wm2": 320.0,
                 "wind_speed_mps": 1.5, "relative_humidity_mean_pct": 45.0,
                 "precipitation_mm": 0.0, "vpd_kpa": 3.2},
        ),
        # Freezing rain: liquid precipitation just below zero.
        "ice": V.Regime(
            name="freezing_rain",
            met={"temperature_mean_c": -2.0, "temperature_min_c": -4.0,
                 "temperature_max_c": -0.5, "precipitation_mm": 8.0,
                 "relative_humidity_mean_pct": 95.0,
                 "relative_humidity_max_pct": 99.0, "wind_speed_mps": 6.0},
        ),
        # Wet snow at the adhesion band, which is where this hazard's
        # sticking constants are meant to bite.
        "snow": V.Regime(
            name="wet_snowfall",
            met={"temperature_mean_c": -0.5, "temperature_min_c": -2.0,
                 "temperature_max_c": 0.5, "precipitation_mm": 15.0,
                 "relative_humidity_mean_pct": 90.0, "wind_speed_mps": 4.0},
        ),
        # A gale. The index is a single pressure term now, so this is
        # the only regime in which any wind constant can show at all.
        "wind": V.Regime(
            name="gale",
            met={"wind_speed_mps": 26.0, "gust_speed_mps": 38.0,
                 "temperature_mean_c": 10.0, "precipitation_mm": 5.0},
        ),
        # A drying soil column: the store has to move for k_drain and
        # the capacity fractions to mean anything.
        "soil": V.Regime(
            name="drydown",
            met={"temperature_mean_c": 26.0, "temperature_min_c": 18.0,
                 "temperature_max_c": 34.0, "radiation_wm2": 300.0,
                 "relative_humidity_mean_pct": 40.0, "vpd_kpa": 2.8,
                 "wind_speed_mps": 3.0},
            shape=_dry_spell,
        ),
        "drought": V.Regime(
            name="dry_spell",
            met={"temperature_mean_c": 28.0, "temperature_min_c": 19.0,
                 "temperature_max_c": 36.0, "radiation_wm2": 310.0,
                 "relative_humidity_mean_pct": 35.0, "vpd_kpa": 3.4,
                 "wind_speed_mps": 3.0},
            shape=_dry_spell,
        ),
        # Antecedent wetting then a burst - the two halves flood's
        # composite actually multiplies together.
        "flood": V.Regime(
            name="wet_then_burst",
            met={"temperature_mean_c": 14.0, "temperature_min_c": 10.0,
                 "temperature_max_c": 18.0,
                 "relative_humidity_mean_pct": 90.0, "wind_speed_mps": 4.0},
            shape=_wet_then_burst,
        ),
        # Landfall conditions. The track inputs come from the support
        # frame, so wind and rain here set only the met-driven terms.
        "tropical_cyclone": V.Regime(
            name="landfall",
            met={"wind_speed_mps": 32.0, "gust_speed_mps": 45.0,
                 "precipitation_mm": 110.0, "temperature_mean_c": 24.0,
                 "relative_humidity_mean_pct": 95.0},
        ),
    }


def _hazard_fixture(hazard: str) -> tuple:
    """The hazard's OWN active regime, from the conformance suite.

    A SHARED fixture is wrong for this measurement and measurably so. The
    snow-loading fixture below was used for every hazard at first, and on
    it ``wind_fatigue``'s ``bending_strain_ue`` tops out at 16.96 against
    an endurance limit of 150, so ZERO days exceed it and
    ``cumulative_fatigue_damage`` - the largest-weighted term in that index
    - is identically zero. Every sensitivity measured there was therefore a
    sensitivity of the terms that happen to fire in a snowstorm, and the
    S-N anchor read exactly 0.0 % because there was no damage for it to
    scale, not because it does not matter.

    Aeolian vibration needs a steady 1-7 m/s band; frost heave needs a
    freezing front; sag needs a hot calm afternoon. ``validate_physics_
    conformance`` already declares exactly those regimes, one per hazard,
    so the first regime of a hazard's suite is used where it has one. That
    makes each sensitivity a statement about the hazard in the conditions
    it was built for.
    """
    import generate_all_hazards as G
    import validate_physics_conformance as V

    suite = next((s for s in V.SUITES if s.hazard == hazard), None)
    if suite is not None:
        regime = suite.regimes[0]
    else:
        regime = _sweep_regimes().get(hazard)
    if regime is None:
        return _fixture()
    grid = G.build_h3_grid(2)
    met = G.synthesize_met(grid, N_DAYS)
    parts = []
    for cell in list(grid["h3_index_res9"]):
        part = met[met["h3_index_res9"] == cell].copy().reset_index(drop=True)
        for column, value in regime.met.items():
            part[column] = value
        if regime.shape is not None:
            part = regime.shape(part)
            for column, value in regime.met.items():
                part[column] = value
        parts.append(part)
    return grid, pd.concat(parts, ignore_index=True), regime


def _fixture() -> tuple:
    """A loading storm then a thaw, for a hazard with no declared regime."""
    import generate_all_hazards as G

    grid = G.build_h3_grid(2)
    met = G.synthesize_met(grid, N_DAYS)
    half = N_DAYS // 2
    out = []
    for cell in list(grid["h3_index_res9"]):
        part = met[met["h3_index_res9"] == cell].copy().reset_index(drop=True)
        part.loc[: half - 1, "temperature_mean_c"] = -6.0
        part.loc[: half - 1, "temperature_min_c"] = -10.0
        part.loc[: half - 1, "temperature_max_c"] = -2.0
        part.loc[: half - 1, "precipitation_mm"] = 8.0
        part.loc[half:, "temperature_mean_c"] = 3.0
        part.loc[half:, "temperature_min_c"] = 0.0
        part.loc[half:, "temperature_max_c"] = 6.0
        part.loc[half:, "precipitation_mm"] = 0.0
        out.append(part)
    return grid, pd.concat(out, ignore_index=True), None


def _run_shedding(
    support_cfg: object,
    model_cfg: object,
    grid: pd.DataFrame,
    met: pd.DataFrame,
) -> float:
    """Mean snow-shedding index for one config pair."""
    import generate_all_hazards as G

    from hazard_platform.features.snow_shedding_support.shedding_support_builder import (
        SheddingSupportPipeline,
    )
    from hazard_platform.hazards.snow.pipeline import SnowHazardPipeline
    from hazard_platform.hazards.snow_shedding.shedding_pipeline import (
        SnowSheddingSupportPipeline,
    )

    domain = G.load_domain_config(G.DOMAIN_CONFIG)
    snow = SnowHazardPipeline().run(met, grid)
    pre = SheddingSupportPipeline(domain, support_cfg).run(
        grid, START, START + datetime.timedelta(days=N_DAYS - 1),
        wet_snow_hazard=snow, met=met,
    )
    gold = SnowSheddingSupportPipeline(model_cfg).run(
        pre, grid, source_forcing="historical",
    )
    return float(gold["snow_shedding_support_index"].mean())


#: Span below which an index is treated as unmoved. Floating-point
#: round-off in a mean over thousands of rows is far below this.
INERT_SPAN = 1e-9

#: WIND FATIGUE'S INDEX IS ONE-SIDED AROUND ITS DEFAULT, and the table
#: shows it: ``index_min`` equals the baseline exactly for ten of its
#: fourteen constants. Baseline ``bending_strain_ue`` is 117.95
#: microstrain against a 150 microstrain endurance limit, so
#: ``cumulative_fatigue_damage`` and ``endurance_exceedance_days_30d``
#: are IDENTICALLY ZERO - and they carry ``c1_damage`` 0.30, the largest
#: weight, plus ``c4_exceedance`` 0.12. Forty-two per cent of the index
#: weight is dormant in the aeolian band this hazard exists to describe,
#: leaving favorability and strain to carry it.
#:
#: Below the limit that is PHYSICS, not a defect - an endurance limit
#: means exactly "no damage accumulates here". What it does mean is that
#: a constant only registers if it pushes strain ABOVE 150, which is why
#: every span here is a one-sided measurement and why lowering tension
#: to 10 kN moves the index while raising it to 60 kN does not.
#:
#: Baseline index below which "% of base" stops meaning anything.
#:
#: SEVERAL INDICES REST THEIR WEIGHT ON AN ANOMALY TERM, and an anomaly is
#: a value minus its own climatology. These regimes hold the weather
#: constant, so the climatology equals the value and the anomaly is
#: identically zero - measured: corrosion, snow, salt_spray and ice all
#: report exactly 0.000000 for theirs. Soil, whose index is its anomaly
#: term alone, baselines at 0.0104 and tropical_cyclone at 0.0113, so a
#: span of 0.0002 prints as "2.3 % of base" while being 0.02 % of the
#: index's actual range. The spans are still real; the fraction is not,
#: and quoting it without saying so would overstate every one of them.
DEGENERATE_BASE = 0.05


def _classify(
    hazard: str,
    spec: ConfigParam,
    span: float,
    grid: object,
    met: object,
    support: dict,
    base_frame: object,
) -> tuple:
    """Why a constant did not move the index: inert, or unidentifiable.

    A SPAN OF ZERO IS TWO DIFFERENT FINDINGS and the table cannot tell
    them apart on its own:

    * the constant gates a process this regime never reaches - a freezing
      penalty in a 20 C frame - which says nothing about the constant;
    * the constant moves the model's own intermediate columns and the
      index absorbs all of it, which says the index CANNOT SEE IT.

    The second is the serious one, and it is real: ``marine.alpha``
    multiplies chloride loading by (1 + alpha*M) while the index
    normalises by a reference of deposition_max * (1 + alpha), so on a
    fully marine cell the two cancel exactly. Reported as a flat 0.0 %
    that reads as "this constant does not matter" - when what it means is
    that the constant is unidentifiable from the output by construction.

    So on a zero span, the endpoint is re-run for its FRAME and compared
    column by column. One extra pipeline run, and only for the constants
    that measured zero.
    """
    if span > INERT_SPAN:
        return "moves the index", -1
    import numpy as _np
    import pandas as _pd

    far = spec.hi if abs(spec.hi - _get_default(hazard, spec.path)) >= abs(
        spec.lo - _get_default(hazard, spec.path)) else spec.lo
    other = _run_hazard(
        hazard, {spec.path: float(far)}, grid, met, support, frame=True,
    )
    moved = 0
    for column in base_frame.columns:
        if column not in other.columns:
            continue
        if not _pd.api.types.is_numeric_dtype(base_frame[column]):
            continue
        a = base_frame[column].to_numpy(dtype=float)
        b = other[column].to_numpy(dtype=float)
        if a.shape != b.shape or not _np.allclose(
            a, b, rtol=1e-12, atol=1e-15, equal_nan=True,
        ):
            moved += 1
    verdict = ("inert in this regime" if moved == 0
               else f"UNIDENTIFIABLE: moves {moved} columns, not the index")
    return verdict, moved


def _get_default(hazard: str, path: str) -> float:
    import importlib

    camel = "".join(part.title() for part in hazard.split("_"))
    cfg_cls = getattr(
        importlib.import_module(f"hazard_platform.hazards.{hazard}.config"),
        f"{camel}HazardModelConfig",
    )
    return _get(cfg_cls(), path)


def sweep_hazard(hazard: str, points: int = 5) -> pd.DataFrame:
    """One-at-a-time sweep of a hazard's declared model constants."""
    import importlib

    camel = "".join(part.title() for part in hazard.split("_"))
    cfg_cls = getattr(
        importlib.import_module(f"hazard_platform.hazards.{hazard}.config"),
        f"{camel}HazardModelConfig",
    )
    grid, met, regime = _hazard_fixture(hazard)
    support = dict(regime.support) if regime is not None else {}
    base = _run_hazard(hazard, {}, grid, met, support)
    logger.info("%s baseline index %.6f (regime %s)", hazard, base,
                regime.name if regime is not None else "shared snow fixture")

    base_frame = _run_hazard(hazard, {}, grid, met, support, frame=True)
    if base < DEGENERATE_BASE:
        logger.warning(
            "%s baseline is %.6f: an ANOMALY-weighted index collapses on a "
            "constant fixture, because the climatology it is differenced "
            "against is computed from the same constant data. Spans below "
            "are real; the percentages are fractions of almost nothing.",
            hazard, base,
        )

    rows = []
    for spec in HAZARD_PARAMS[hazard]:
        values = np.linspace(spec.lo, spec.hi, points)
        seen = np.asarray(
            [_run_hazard(hazard, {spec.path: float(v)}, grid, met, support)
             for v in values],
            dtype=float,
        )
        default = _get(cfg_cls(), spec.path)
        span = float(seen.max() - seen.min())
        verdict, moved = _classify(
            hazard, spec, span, grid, met, support, base_frame,
        )
        rows.append({
            "hazard": hazard, "parameter": spec.path, "default": default,
            "baseline_index": base,
            "lo": spec.lo, "hi": spec.hi, "units": spec.units,
            "index_min": seen.min(), "index_max": seen.max(), "span": span,
            "span_frac_of_base": span / base if base else float("nan"),
            "verdict": verdict, "columns_moved": moved,
            "note": spec.note,
        })
        logger.info("%-46s span %.6f (%.1f%% of base)  %s",
                    spec.path, span, 100.0 * span / base if base else 0.0,
                    verdict)
    return pd.DataFrame(rows).sort_values("span", ascending=False)


def sweep(points: int = 5) -> pd.DataFrame:
    """One-at-a-time sweep of every sleeve and bond constant."""
    from hazard_platform.features.snow_shedding_support.config import (
        SheddingSupportConfig,
    )
    from hazard_platform.hazards.snow_shedding.config import (
        SnowSheddingModelConfig,
    )

    grid, met = _fixture()
    base = _run_shedding(
        SheddingSupportConfig(), SnowSheddingModelConfig(), grid, met,
    )
    logger.info("baseline index %.6f", base)

    rows = []
    for spec in SLEEVE_PARAMS:
        values = np.linspace(spec.lo, spec.hi, points)
        seen = []
        for value in values:
            support_cfg = SheddingSupportConfig()
            _set(support_cfg, spec.path, float(value))
            seen.append(_run_shedding(
                support_cfg, SnowSheddingModelConfig(), grid, met,
            ))
        seen = np.asarray(seen, dtype=float)
        default = _get(SheddingSupportConfig(), spec.path)
        span = float(seen.max() - seen.min())
        # Elasticity at the default: d(ln index) / d(ln param), by the
        # closest pair of swept points. Dimensionless, so constants in
        # different units are comparable.
        order = np.argsort(np.abs(values - default))[:2]
        i, j = sorted(order)
        elasticity = float("nan")
        if seen[i] > 0 and values[i] > 0 and values[j] != values[i]:
            d_ln_y = np.log(max(seen[j], 1e-12)) - np.log(max(seen[i], 1e-12))
            d_ln_x = np.log(max(values[j], 1e-12)) - np.log(max(values[i], 1e-12))
            if d_ln_x != 0:
                elasticity = d_ln_y / d_ln_x
        rows.append({
            "parameter": spec.path,
            "default": default,
            "lo": spec.lo, "hi": spec.hi, "units": spec.units,
            "index_lo": seen[0], "index_hi": seen[-1],
            "index_min": seen.min(), "index_max": seen.max(),
            "span": span,
            "span_frac_of_base": span / base if base else float("nan"),
            "elasticity": elasticity,
            "note": spec.note,
        })
        logger.info("%-44s span %.6f (%.1f%% of base)",
                    spec.path, span, 100.0 * span / base if base else 0.0)
    return pd.DataFrame(rows).sort_values("span", ascending=False)


def main(argv: list[str] | None = None) -> int:
    """Entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--points", type=int, default=5)
    parser.add_argument(
        "--refresh-support-pin", action="store_true",
        help="capture the frozen support row for any declared hazard the "
             "pin does not cover yet. MERGE ONLY: entries already in the "
             "file are left alone, so this cannot move a published "
             "conformance ratio as a side effect.",
    )
    parser.add_argument(
        "--hazard", default="snow_shedding",
        choices=("snow_shedding", *sorted(HAZARD_PARAMS)),
        help="which hazard's declared constants to sweep",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s",
                        stream=sys.stdout)
    for noisy in ("hazard_platform", "real_support", "footprint_terrain"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    if args.refresh_support_pin:
        import validate_physics_conformance as V

        added = V._add_support_pins(sorted(HAZARD_PARAMS))
        print(f"pinned {len(added)} newly covered hazards: {added}")
        return 0

    table = (sweep(points=args.points) if args.hazard == "snow_shedding"
             else sweep_hazard(args.hazard, points=args.points))
    out = Path(__file__).parent / "demo_outputs" / "config_sensitivity"
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / f"{args.hazard}.csv", index=False)

    print(f"\n{'=' * 92}")
    print(f"hand-set constant sensitivity: {args.hazard}")
    print("=" * 92)
    # Read from the table, NEVER back-computed from span / span_frac: that
    # ratio is 0/0 for a hazard whose every constant measured zero, and it
    # printed "baseline index 0.000000 is degenerate" for snow, whose
    # baseline is 0.300000 and whose index is not anomaly-weighted at all.
    if "baseline_index" in table.columns and len(table):
        base_index = float(table["baseline_index"].iloc[0])
        if base_index < DEGENERATE_BASE:
            print(f"  NOTE: baseline index {base_index:.6f} is degenerate - "
                  "this index rests on an anomaly term that a constant\n"
                  "        fixture forces to zero. Read the spans, not the "
                  "percentages.")
    has_elasticity = "elasticity" in table.columns
    head = f"  {'parameter':44}{'default':>10}{'span':>11}{'% of base':>11}"
    print(head + (f"{'elasticity':>12}" if has_elasticity else ""))
    for _, r in table.iterrows():
        line = (f"  {r['parameter']:44}{r['default']:>10.3f}"
                f"{r['span']:>11.6f}{100 * r['span_frac_of_base']:>10.1f}%")
        # Only printed where it is defined: the elasticity is a log
        # derivative, so it is undefined for a constant whose default is
        # 0.0 or which can be negative - several here are both.
        if has_elasticity:
            line += f"{r['elasticity']:>12.3f}"
        print(line)
        # Printed BELOW the row and only where the index did not move, so
        # a zero cannot be read as "measured and found not to matter"
        # when it is either out of regime or absorbed by construction.
        if "verdict" in table.columns and r["span"] <= INERT_SPAN:
            print(f"      -> {r['verdict']}")
    print(f"\nwritten: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
