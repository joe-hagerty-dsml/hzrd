"""Configuration for the Salt Spray / Marine Aerosol hazard model.

Thresholds that belong to shared physics live in ``configs/foundation/``
and reach this model through the foundation kernels; only salt-spray
parameters are declared here.

**Calibration status.** Order-of-magnitude values, not site-calibrated
constants. The whitecap exponent is literature-anchored (Monahan &
O'Muircheartaigh, ~3.4) but the deposition fluxes are nominal, so the
emitted chloride fluxes and ESDD are *relative* magnitudes rather than
measured mg/m2/day. See the model YAML for the same caveat.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class ValidationConfig(BaseModel):
    """Physical plausibility bounds on the raw inputs."""

    temp_min_c: float = -60.0
    temp_max_c: float = 55.0
    precip_max_mm: float = 500.0
    wind_max_mps: float = 90.0
    radiation_max_wm2: float = 1400.0


class GenerationConfig(BaseModel):
    """Whitecap source function.

    ``exponent`` near 3.4 is the Monahan & O'Muircheartaigh scaling and is
    the most physically anchored number in this model. It is also the
    reason a handful of windy days dominate a cell's annual salt budget:
    at this exponent a 25 m/s gale generates ~3600x the aerosol of a
    5 m/s breeze.
    """

    whitecap_coefficient: float = Field(default=3.84e-6, gt=0)
    whitecap_exponent: float = Field(default=3.41, gt=0)
    whitecap_threshold_mps: float = Field(default=3.0, ge=0)
    #: Sustained wind defining a "reference generation day". The whitecap
    #: fraction at this speed normalises the source term to [0, 1], so the
    #: deposition maxima mean the flux on such a day rather than the flux at
    #: an unreachable 100 % whitecap coverage.
    whitecap_reference_mps: float = Field(default=10.0, gt=0)
    #: Overland-to-overwater wind conversion for the GENERATION term only.
    #:
    #: Even the open-exposure wind in the gold frame is a wind measured
    #: over land, and the whitecap law needs the wind over the sea. The two
    #: differ because the surface under them differs: open water has a
    #: roughness length around 2e-4 m against 0.03-1.0 m for land, so the
    #: same pressure gradient drives a faster surface wind offshore. Wave
    #: hindcasting has used an overland-to-overwater ratio for this since
    #: the Shore Protection Manual; the quoted range is about 1.2-1.5 at
    #: these speeds, and 1.25 is taken from the lower-middle of it.
    #:
    #: SET FROM THE LITERATURE, NOT SOLVED, and the difference is the point.
    #: Swept against TDep total chloride the model wants 1.90 to reach a
    #: ratio of 1.0 - outside the physical range - and even 1.50 leaves it
    #: 2.2x low. Setting it to 1.90 would make the magnitude agree by
    #: putting an unphysical wind in a 3.41-power law, so the shortfall is
    #: left visible instead. What the sweep does corroborate is that the
    #: term is not distorting anything: across 1.0 to 1.5 the dry
    #: partition holds at 7.0-7.2 % against an observed 5.5 %, and the
    #: Spearman against observed dry chloride rises monotonically from
    #: 0.534 to 0.572.
    #:
    #: The reference wind is NOT scaled by it. ``whitecap_reference_mps``
    #: defines a reference generation day as 10 m/s of MARINE wind, so
    #: scaling both would cancel and the constant would do nothing.
    marine_wind_ratio: float = Field(default=1.25, ge=1.0, le=2.0)
    # Above 1 this narrows the onshore acceptance lobe, reflecting that
    # aerosol transport concentrates downwind rather than spreading over a
    # half-plane.
    onshore_exponent: float = Field(default=2.0, gt=0)
    fetch_reference_km: float = Field(default=50.0, gt=0)
    default_fetch_km: float = Field(default=50.0, ge=0)
    default_open_water_fraction: float = Field(default=0.6, ge=0, le=1.0)


class TransportConfig(BaseModel):
    """Inland transport of airborne salt.

    ``base_length_km`` is the decay length in calm conditions; it stretches
    with wind speed, so the inland reach of a salt event is a property of
    the storm rather than a fixed geometric constant.

    It is **calibrated against NADP**, not chosen. Measured on 180 New England
    cells spanning 0 to 250 km inland, observed wet chloride deposition decays
    with a length of 84.4 km (log-fit r = 0.84) and falls 8.4x from the coast
    to 150 km inland. The original 2.0 km reproduced neither: an effective
    decay of 4.4 km and a coast-to-inland contrast of 10^11.

    RE-SOLVED 45.0 -> 50.0 ON 2026-12-10, because the 45.0 was stale in the
    same way salt spray's deposition maxima were. It had been fitted when
    wind's roughness factor was a 2.39x GAIN rather than a correction, and
    ``L = L_0 * (1 + U / U_ref)`` reads that wind directly: with the
    corrected wind the model's decay fell to 62.0 km against an observed
    103.5 on TDep, so the inland gradient had become too steep. Two changes
    put it back. The decay length now reads the PATH's wind rather than the
    receptor's - it describes a journey from the coast, and the receptor's
    own canopy did not slow the air over the eighty kilometres before it,
    so charging shelter here as well as in the shelter factor steepened the
    gradient twice. And the base length was re-fitted: at 50.0 the model
    gives 83.9 km against the observed 84.4.

    The contrast is the corroboration and it was NOT fitted: at the
    decay-selected 50.0 it reads 9.4x against an observed 8.4x. The sweep
    is ranked on decay error alone, so tuning to the contrast instead -
    52.0 would give 8.7x - would turn the check into part of the objective
    and leave nothing independent to check against.

    Worth recording why the rank statistic did not catch either version.
    Spearman against the observed field is 0.747 at the old 2.0 km, 0.742
    at the stale 45.0 and 0.720 at the re-solved 50.0 - so ranking
    PREFERS, slightly, both the setting whose gradient is wrong by ten
    orders of magnitude and the one whose contrast is 12.0x against an
    observed 8.4x. A scale-free statistic cannot see a scale error; only
    the absolute comparison can.
    """

    base_length_km: float = Field(default=50.0, gt=0)
    wind_reference_mps: float = Field(default=10.0, gt=0)
    shelter_weight: float = Field(default=0.5, ge=0, le=1.0)
    coastal_lambda_per_km: float = Field(default=0.05, gt=0)
    default_distance_to_coast_km: float = Field(default=5.0, ge=0)
    default_coast_bearing_deg: float = Field(default=180.0)
    default_wind_exposure: float = Field(default=0.5, ge=0, le=1.0)


class DepositionConfig(BaseModel):
    """Dry and wet deposition fluxes, and washoff.

    The washoff threshold is what makes the model non-monotonic in
    rainfall: rain below it wets the surface without running off, so it
    dissolves salt into a conductive film rather than removing it. The
    worst rainfall for surface contamination is the drizzle just under
    this threshold, not zero and not a downpour.
    """

    #: Flux on a reference generation day, not an absolute ceiling - the
    #: source term is normalised by the whitecap fraction at
    #: ``whitecap_reference_mps``, so these are reachable quantities.
    #:
    #: **The wet maximum** is 1.5x the originally shipped 60.0, fitted to NADP
    #: NTN wet chloride on 180 New England cells after the transport decay was
    #: calibrated. NTN is a direct measurement of the quantity, and the model
    #: lands at a median ratio of 0.829 against it.
    #:
    #: **The dry maximum** was for a while the same 1.5x applied to 40.0,
    #: purely to preserve the model's own wet/dry partition - a number with no
    #: observation behind it, which is what ``validate_salt_spray_tdep.py``
    #: was written to fix. Against NADP's TDep ``cl_dw`` surface on the same
    #: 176 cells, 60.0 put the modelled dry flux at **12.7x** observed (p10
    #: 6.2, p90 40.5) and the dry share of total deposition at **58.2 %**
    #: against TDep's **5.5 %**. The model had dry deposition dominating where
    #: the reference says it is a small minority even on a coastal transect.
    #: ``dry_deposition`` is ``F_max * C * velocity_factor``, strictly linear
    #: in this parameter, so the correction solves in closed form: 60.0 /
    #: 12.68 = **4.73**, which puts the median ratio at 1.00 (p10 0.49, p90
    #: 3.2) and the partition at 9.9 %.
    #:
    #: Read it as "moved from no evidence onto the best available reference",
    #: not as a measurement. TDep's dry surface is CMAQ output bias-adjusted
    #: toward CASTNET, so this is partly model-against-model. The one direct
    #: measurement brackets it only from below: CASTNET's filter pack catches
    #: particulate chloride and undersamples the coarse mode that carries most
    #: sea-salt mass, so TDep dry runs 3.8x CASTNET's inland and 13.2x within
    #: 25 km of the coast - and the chloride it does catch is 64.7 % depleted
    #: against sodium, because sea-salt chloride volatilises as HCl.
    #:
    #: The wet arm is untouched by this and stays bitwise identical; what does
    #: change is everything fed by ``total_flux`` - surface salt load and ESDD
    #: fall 2.6x and the index reorders at Spearman 0.89 against the old one.
    #: STILL NOT RE-SOLVED, and the reason has changed. This value was
    #: measured stale on 2026-12-10 - the model ran 35.9x LOW against TDep
    #: 2019 on 176 cells where the constant had been solved to match - and
    #: the cause was two source-chain defects, both since fixed: the
    #: necessary open-water factor was the within-cell NLCD fraction, and
    #: the whitecap law was reading the wind at the RECEPTOR rather than
    #: over the sea. Repairing those took the total ratio from 0.0279 to
    #: 0.304, an 11x improvement, with the partition holding at 7.1 %
    #: against an observed 5.5 % and the Spearman rising 0.504 -> 0.543.
    #:
    #: THE GRADIENT HAS SINCE BEEN FIXED TOO (``base_length_km`` 45 -> 50,
    #: and the decay length now reads the path's wind), which took the
    #: total ratio to 0.374 - 2.7x low - and the decay to 83.9 km against
    #: NTN's observed 84.4. So the shape argument for leaving these alone
    #: is weaker than it was, and what remains is closer to a true scale
    #: error.
    #:
    #: STILL NOT RE-SOLVED, for a different reason: the two observations
    #: disagree about the gradient. NTN wet puts the decay at 84.4 km and
    #: TDep total at 103.5, and the model now sits at 83.9 - right against
    #: one and 1.4x short against the other. Scaling these maxima to close
    #: a 2.7x median against TDep would be fitting to whichever dataset
    #: was picked, and the 2.1x shortfall against NTN says the answer is
    #: not the same either way. Reconcile the two observations first.
    #:
    #: And note what ``--calibrate`` did when the chain was broken: it
    #: returned 173.06, matching the dry magnitude while destroying the
    #: partition to 73.4 % dry against 5.5 %. That is the failure
    #: ``cl_dwpct`` exists to catch - a magnitude fit that gets the physics
    #: backwards - and it is what solving a shared-chain deficit through
    #: one arm's maximum looks like.
    max_dry_flux_mg_m2_day: float = Field(default=4.73, gt=0)
    max_wet_flux_mg_m2_day: float = Field(default=90.0, gt=0)
    dry_wind_reference_mps: float = Field(default=10.0, gt=0)
    scavenging_reference_mm: float = Field(default=3.0, gt=0)
    washoff_threshold_mm: float = Field(default=1.0, ge=0)
    washoff_reference_mm: float = Field(default=8.0, gt=0)
    washoff_max_efficiency: float = Field(default=0.9, ge=0, le=1.0)
    # Background loss to wind re-entrainment and settling. Small, but it
    # must be non-zero: washoff alone is not a sufficient recovery term
    # because a dry cell never gets the rain that drives it.
    background_decay_fraction: float = Field(default=0.01, ge=0, lt=1.0)
    max_surface_load_mg_m2: float = Field(default=2000.0, gt=0)


class ChemistryConfig(BaseModel):
    """Conversion to the units downstream consumers expect.

    The emitted ``chloride_*`` columns match the schema
    ``hazards.corrosion`` already consumes, so this model can replace the
    constant chemistry stub that feeds it. ESDD is the IEC 60815
    contamination measure used for insulator selection.
    """

    chloride_to_nacl: float = Field(default=1.65, gt=0)
    concentration_reference_mg_l: float = Field(default=20.0, gt=0)
    esdd_reference_mg_cm2: float = Field(default=0.1, gt=0)
    flashover_wetness_exponent: float = Field(default=1.5, gt=0)


class SurfaceConfig(BaseModel):
    """Surface wetness, which decides whether deposited salt conducts."""

    rh_wet_threshold_pct: float = Field(default=80.0, ge=0, le=100)
    precip_wet_threshold_mm: float = Field(default=0.2, ge=0)
    time_of_wetness_window_days: int = Field(default=30, ge=2)
    canopy_weight: float = Field(default=0.2, ge=0, le=1.0)
    default_canopy_fraction: float = Field(default=0.2, ge=0, le=1.0)


class EventConfig(BaseModel):
    """Onshore-event screening windows."""

    event_alignment_threshold: float = Field(default=0.5, ge=0, le=1.0)
    event_window_days: int = Field(default=30, ge=2)
    deposition_window_days: int = Field(default=30, ge=2)


class FavorabilityConfig(BaseModel):
    """Daily favorability composite weights."""

    w_airborne: float = Field(default=0.3, ge=0)
    w_load: float = Field(default=0.45, ge=0)
    w_wetness: float = Field(default=0.25, ge=0)


class ChronicConfig(BaseModel):
    """Chronic accumulation functional."""

    kappa: float = Field(default=1.5, gt=0)


class HazardIndexConfig(BaseModel):
    """Composite hazard-index weights and logistic shape.

    Accumulated surface load carries the most weight - it is the state that
    determines insulator and hardware condition. Flashover keeps its own
    weight because it scores an immediate electrical risk rather than slow
    degradation.
    """

    c1_load: float = Field(default=0.28, ge=0)
    c2_favorability: float = Field(default=0.18, ge=0)
    c3_flashover: float = Field(default=0.22, ge=0)
    c4_deposition: float = Field(default=0.14, ge=0)
    c5_chronic: float = Field(default=0.10, ge=0)
    c6_anomaly: float = Field(default=0.08, ge=0)
    sigmoid_scale: float = Field(default=0.18, gt=0)
    sigmoid_center: float = Field(default=0.38)


class ClimatologyConfig(BaseModel):
    """Monthly climatology + anomaly parameters."""

    min_obs_for_std: int = Field(default=2, ge=1)


class ClippingConfig(BaseModel):
    """Output clipping bounds."""

    index_min: float = 0.0
    index_max: float = 1.0


class ExecutionConfig(BaseModel):
    """Panel batching. Affects run time and peak memory, never results.

    Cells sharing a date axis are processed as one ``(n_cells, n_days)``
    panel instead of one at a time. See
    :mod:`foundation.temporal.panels` for the mechanism and
    ``flood.config.ExecutionConfig`` for the measurements behind the
    1024 default -- throughput peaks in the middle, because larger
    panels stop being cache-resident.
    """

    max_cells_per_panel: int = Field(default=1024, ge=1)


class SaltSprayHazardModelConfig(BaseModel):
    """Top-level Salt Spray / Marine Aerosol model configuration."""

    model_version: str = "1.0.0"
    config_version: str = "1.0"
    validation: ValidationConfig = Field(default_factory=ValidationConfig)
    generation: GenerationConfig = Field(default_factory=GenerationConfig)
    transport: TransportConfig = Field(default_factory=TransportConfig)
    deposition: DepositionConfig = Field(default_factory=DepositionConfig)
    chemistry: ChemistryConfig = Field(default_factory=ChemistryConfig)
    surface: SurfaceConfig = Field(default_factory=SurfaceConfig)
    event: EventConfig = Field(default_factory=EventConfig)
    favorability: FavorabilityConfig = Field(default_factory=FavorabilityConfig)
    chronic: ChronicConfig = Field(default_factory=ChronicConfig)
    hazard_index: HazardIndexConfig = Field(default_factory=HazardIndexConfig)
    climatology: ClimatologyConfig = Field(default_factory=ClimatologyConfig)
    clipping: ClippingConfig = Field(default_factory=ClippingConfig)
    execution: ExecutionConfig = Field(default_factory=ExecutionConfig)
