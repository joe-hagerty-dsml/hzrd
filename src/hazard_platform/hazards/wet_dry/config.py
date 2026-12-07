"""Configuration for the Wet-Dry Cycling hazard model.

Thresholds that belong to shared physics live in ``configs/foundation/``
and reach this model through the foundation kernels; only wet-dry
parameters are declared here.

**Calibration status.** Order-of-magnitude values, not site-calibrated
constants. The two that most need local calibration before any output is
read as a physical quantity are ``CycleConfig.deadband`` (which sets how
many cycles are even counted) and ``DamageConfig.exponent`` (which sets
how much the large ones dominate). See the model YAML for the same
caveat.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class ValidationConfig(BaseModel):
    """Physical plausibility bounds on the raw met inputs."""

    temp_min_c: float = -60.0
    temp_max_c: float = 55.0
    precip_max_mm: float = 500.0
    wind_max_mps: float = 60.0
    radiation_max_wm2: float = 1400.0


class SoilWaterConfig(BaseModel):
    """Local soil-water balance producing the saturation series.

    Only used where no upstream ``foundation.hydrology`` output is
    supplied. The store drains above field capacity and loses water to
    ET, both through foundation kernels, so it recovers during dry spells
    instead of filling monotonically - and, for this model especially,
    so that it actually *cycles*.
    """

    field_capacity_fraction: float = Field(default=0.65, gt=0, lt=1.0)
    initial_saturation_fraction: float = Field(default=0.5, ge=0, le=1.0)
    k_drain: float = Field(default=0.2, ge=0, le=1.0)
    infiltration_capacity_mm_day: float = Field(default=35.0, gt=0)
    runoff_coefficient: float = Field(default=0.25, ge=0, le=1.0)
    default_awc_mm: float = Field(default=150.0, gt=0)
    default_ra_mj_m2_day: float = Field(default=22.0, gt=0)


class SusceptibilityConfig(BaseModel):
    """Static shrink-swell susceptibility (foundation.soil_state).

    Expansive behaviour is a clay-mineralogy property with a practical
    threshold: below roughly 20% clay a soil barely moves however much
    its moisture swings.
    """

    clay_threshold: float = Field(default=0.20, ge=0, le=1.0)
    clay_scale: float = Field(default=0.30, gt=0)
    default_clay_fraction: float = Field(default=0.25, ge=0, le=1.0)


class CycleConfig(BaseModel):
    """Deadband turning-point extraction on the saturation series.

    ``deadband`` is the retrace a series must make before a reversal is
    confirmed. It is the single most consequential parameter in the
    model: too small and daily noise manufactures thousands of spurious
    micro-cycles, too large and real seasonal swings go uncounted. 0.05
    saturation units filters jitter while keeping anything that would
    plausibly strain a foundation.
    """

    deadband: float = Field(default=0.05, gt=0, le=1.0)
    amplitude_window_days: int = Field(default=90, ge=2)
    cycle_count_window_days: int = Field(default=365, ge=2)


class DamageConfig(BaseModel):
    """Amplitude-weighted (Miner-style) damage accumulation.

    ``exponent`` above 1 is what makes this an amplitude model rather
    than a count: at 2.5, a handful of large seasonal swings dominates
    thousands of small ones, matching how expansive-soil foundation
    damage is actually observed to accumulate. Setting it to 1.0
    collapses the model toward a weighted cycle count, which is the
    behaviour the structural variants exist to compare against.
    """

    strain_per_unit_saturation: float = Field(default=0.06, gt=0)
    strain_reference: float = Field(default=0.02, gt=0)
    exponent: float = Field(default=2.5, gt=0)
    damage_reference: float = Field(default=50.0, gt=0)


class CrackConfig(BaseModel):
    """Desiccation cracking and its infiltration feedback.

    Both rates read as "fraction of full crack depth per day at full
    drive", against drives normalised either side of ``crack_threshold``.
    Crack networks still survive ordinary rain, but because a real soil
    spends little time near saturation rather than because the closing
    coefficient is tiny - see ``kernels.desiccation_crack_step`` for why
    that distinction is load-bearing.

    ``max_infiltration_enhancement`` is the feedback strength: cracked
    soil admits the next storm far faster, which makes the next swing
    larger.
    """

    crack_threshold: float = Field(default=0.35, gt=0, lt=1.0)
    # A *mature* crack network is years of cycling, not one dry summer:
    # at full drive these give ~80 days to open fully and ~17 to close.
    # Opening faster than this saturates the state at its cap within a
    # single season, after which crack depth carries no information and
    # the infiltration feedback stops varying between cells.
    open_rate: float = Field(default=0.012, ge=0)
    close_rate: float = Field(default=0.06, ge=0)
    max_depth: float = Field(default=1.0, gt=0)
    max_infiltration_enhancement: float = Field(default=2.0, ge=0)


class SurfaceConfig(BaseModel):
    """Surface wetness / drying for the material-cycling term."""

    rh_wet_threshold_pct: float = Field(default=80.0, ge=0, le=100)
    precip_wet_threshold_mm: float = Field(default=0.2, ge=0)
    time_of_wetness_window_days: int = Field(default=30, ge=2)
    surface_cycle_window_days: int = Field(default=90, ge=2)
    canopy_weight: float = Field(default=0.2, ge=0, le=1.0)
    default_canopy_fraction: float = Field(default=0.3, ge=0, le=1.0)
    default_vpd_kpa: float = Field(default=0.6, ge=0)
    vpd_coef: float = 1.2
    wind_coef: float = 0.6
    radiation_coef: float = 0.8
    temp_coef: float = 0.5
    intercept: float = -1.2


class MaterialConfig(BaseModel):
    """Coating / timber cycling severity."""

    cycle_reference: float = Field(default=30.0, gt=0)
    severity_weight: float = Field(default=0.6, ge=0, le=1.0)


class FavorabilityConfig(BaseModel):
    """Daily favorability composite weights."""

    w_amplitude: float = Field(default=0.65, ge=0)
    w_crack: float = Field(default=0.35, ge=0)


class ChronicConfig(BaseModel):
    """Chronic accumulation functional."""

    kappa: float = Field(default=1.5, gt=0)


class HazardIndexConfig(BaseModel):
    """Composite hazard-index weights and logistic shape.

    The accumulated amplitude-weighted damage carries the most weight -
    it is the quantity the model exists to estimate. The material term
    keeps its own weight because it scores a different asset class from
    the same forcing.
    """

    c1_damage: float = Field(default=0.50, ge=0)
    c2_favorability: float = Field(default=0.20, ge=0)
    c3_material: float = Field(default=0.16, ge=0)
    c4_amplitude: float = Field(default=0.14, ge=0)
    #: ZEROED on 2026-10-22, structurally. The chronic functional is
    #: ``rolling_cumulative_exposure`` - an UNBOUNDED running cumsum - so
    #: it is monotone in the length of the record and has no fixed
    #: reference to normalise against: its scale is set by how many days
    #: were asked for, not by any physical quantity. Min-max hid that by
    #: rescaling it per run; with fixed references there is nothing
    #: defensible to divide it by. Wind's ``fatigue_damage`` was dropped
    #: for exactly this, after it was measured to be "time since record
    #: start" and scored 0.5663 alone.
    #:
    #: Its weight moves to c1_damage, keeping the sum at 1.0.
    c5_chronic: float = Field(default=0.0, ge=0)
    #: ZEROED on 2026-10-22, measured. ``examples/validate_physics_conformance.py``
    #: tested every numeric gold column of this hazard against the ordering
    #: claims its published physics requires, and ``wet_dry_anomaly`` INVERTED
    #: EVERY ONE of them - as it also did for the other two hazards tested
    #: the same way. The reason is structural rather than particular to
    #: any of them: an anomaly is a value minus its OWN climatology, so a
    #: cell that is permanently severe has an anomaly of zero while a mild
    #: cell having a slightly-less-mild day has a positive one. Blending
    #: that into an index meant to read as absolute severity works
    #: directly against it.
    #:
    #: Its weight moves to c1_damage rather than vanishing, so the weights
    #: still sum to 1.0 and the sigmoid centre keeps its meaning.
    #:
    #: The same change was already made for ice and snow by the
    #: fixed-reference work, and wind dropped the term entirely. Eight
    #: hazards still carried it when this was written; three have now been
    #: measured and corrected.
    c6_anomaly: float = Field(default=0.0, ge=0)
    # ``sigmoid_scale`` and ``sigmoid_center`` are GONE, not defaulted:
    # eec7f5b removed the logistic squash from this index but left both
    # parameters here and in the kernel signature, read by nothing.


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


class WetDryHazardModelConfig(BaseModel):
    """Top-level Wet-Dry Cycling model configuration."""

    model_version: str = "1.0.0"
    config_version: str = "1.0"
    validation: ValidationConfig = Field(default_factory=ValidationConfig)
    soil_water: SoilWaterConfig = Field(default_factory=SoilWaterConfig)
    susceptibility: SusceptibilityConfig = Field(
        default_factory=SusceptibilityConfig,
    )
    cycle: CycleConfig = Field(default_factory=CycleConfig)
    damage: DamageConfig = Field(default_factory=DamageConfig)
    crack: CrackConfig = Field(default_factory=CrackConfig)
    surface: SurfaceConfig = Field(default_factory=SurfaceConfig)
    material: MaterialConfig = Field(default_factory=MaterialConfig)
    favorability: FavorabilityConfig = Field(default_factory=FavorabilityConfig)
    chronic: ChronicConfig = Field(default_factory=ChronicConfig)
    hazard_index: HazardIndexConfig = Field(default_factory=HazardIndexConfig)
    climatology: ClimatologyConfig = Field(default_factory=ClimatologyConfig)
    clipping: ClippingConfig = Field(default_factory=ClippingConfig)
    execution: ExecutionConfig = Field(default_factory=ExecutionConfig)
