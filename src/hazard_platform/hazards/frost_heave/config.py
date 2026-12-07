"""Configuration for the Frost Heave Support hazard model.

Thresholds that belong to shared physics live in ``configs/foundation/``
and reach this model through the foundation kernels; only frost-heave
parameters are declared here.

**Calibration status.** These are physically reasonable order-of-magnitude
values for the northeastern United States, not site-calibrated constants.
In particular ``FrostDepthConfig.coefficient_m_per_sqrt_dd`` and the
segregation-potential rate window are the two that most need local
calibration before the output is read as a depth or a millimetre rather
than a relative index. See the model YAML for the same caveat.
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


class SurfaceTemperatureConfig(BaseModel):
    """Weights for ``foundation.energy_balance.surface_temperature_proxy``.

    Frost heave is driven by the temperature at the soil surface, not the
    air temperature 2 m above it. Snow cover, wind and radiation can move
    the two apart by several degrees, which is enough to decide whether a
    front advances at all.
    """

    b1_radiation: float = 2.0
    b2_solar: float = 1.5
    b3_wind: float = 1.0
    b4_wetness: float = 0.8
    b5_land_cover: float = 0.5
    wind_scale_mps: float = 10.0
    default_land_cover_modifier: float = 0.0
    default_albedo: float = 0.25
    absorbed_fraction: float = 0.7
    longwave_temperature_coef: float = 0.5
    longwave_humidity_coef: float = 0.2
    radiation_reference_wm2: float = 300.0


class SnowInsulationConfig(BaseModel):
    """Snowpack damping of frost penetration.

    Deep snow is an excellent insulator: a persistent pack can keep the
    ground from freezing at all through a cold winter, while a cold snap
    on bare ground drives the front down fast. Ignoring this makes the
    model predict its deepest frost exactly where snow is deepest, which
    is backwards.
    """

    phase_temp_c: float = 1.0
    phase_slope: float = 0.6
    snow_water_ratio: float = 10.0
    melt_rate_mm_per_dd: float = 3.0
    insulation_depth_mm: float = 200.0
    max_damping: float = Field(default=0.85, ge=0.0, le=1.0)


class DegreeDayConfig(BaseModel):
    """Freezing / thawing degree-day accounting."""

    freeze_reference_c: float = 0.0
    thaw_reference_c: float = 0.0
    freezing_index_window_days: int = Field(default=60, ge=2)


class FrostDepthConfig(BaseModel):
    """Frost-front penetration and retreat.

    ``coefficient_m_per_sqrt_dd`` is the Stefan / modified-Berggren lumped
    constant; 0.045 m per sqrt(degree-day) puts a 1000 degree-day winter
    at roughly 1.4 m, which is a plausible New England design frost depth.
    **Order of magnitude, not a calibrated value.**
    """

    coefficient_m_per_sqrt_dd: float = Field(default=0.045, gt=0)
    max_depth_m: float = Field(default=3.0, gt=0)
    advance_fraction: float = Field(default=0.25, gt=0, le=1.0)
    thaw_retreat_m_per_dd: float = Field(default=0.02, ge=0)
    base_temperature_c: float = 4.0
    min_gradient_depth_m: float = Field(default=0.1, gt=0)
    gradient_reference_c_per_m: float = Field(default=20.0, gt=0)


class SoilWaterConfig(BaseModel):
    """Local soil-water balance feeding the freezing front.

    Only used where no upstream ``foundation.hydrology`` output is
    supplied. The store drains above field capacity and loses water to
    ET, both through foundation kernels, so it recovers during dry
    spells instead of filling monotonically.
    """

    field_capacity_fraction: float = Field(default=0.65, gt=0, lt=1.0)
    initial_saturation_fraction: float = Field(default=0.5, ge=0, le=1.0)
    k_drain: float = Field(default=0.15, ge=0, le=1.0)
    infiltration_capacity_mm_day: float = Field(default=40.0, gt=0)
    default_awc_mm: float = Field(default=150.0, gt=0)
    default_ra_mj_m2_day: float = Field(default=20.0, gt=0)
    groundwater_alpha: float = Field(default=0.1, gt=0, le=1.0)
    twi_epsilon: float = Field(default=0.01, gt=0)


class FrostSusceptibilityConfig(BaseModel):
    """Static soil frost susceptibility (Casagrande / Beskow weighting).

    Silt dominates: it has both the fine pores needed for cryosuction and
    enough permeability to actually deliver water to the lens. Clay has
    the suction but not the permeability, so it contributes less.
    """

    silt_weight: float = Field(default=0.85, ge=0, le=1.0)
    clay_weight: float = Field(default=0.30, ge=0, le=1.0)
    default_silt_fraction: float = Field(default=0.35, ge=0, le=1.0)
    default_clay_fraction: float = Field(default=0.20, ge=0, le=1.0)
    frozen_temp_slope: float = Field(default=1.5, gt=0)


class WaterSupplyConfig(BaseModel):
    """Capillary delivery of water to the freezing front."""

    capillary_rise_m: float = Field(default=1.5, gt=0)
    saturation_weight: float = Field(default=0.6, ge=0)
    groundwater_weight: float = Field(default=0.5, ge=0)


class SegregationConfig(BaseModel):
    """Segregation-potential rate window (Konrad & Morgenstern).

    ``optimal_rate_mm_day`` is the frost-penetration rate at which ice
    lensing is most effective. Faster than this and pore water freezes
    in place before cryosuction can draw more to the lens; slower and
    too little new soil freezes to matter. This window is the reason the
    model's worst day is not its coldest, and it is the parameter most
    worth calibrating against local heave observations.
    """

    optimal_rate_mm_day: float = Field(default=8.0, gt=0)
    rate_sigma_mm_day: float = Field(default=6.0, gt=0)
    heave_scale_mm_per_day: float = Field(default=6.0, gt=0)
    max_cumulative_heave_mm: float = Field(default=150.0, gt=0)
    # Lenses melt out over days-to-weeks, not on the first warm day.
    # Too fast here and accumulated ice is gone before thaw_support
    # rises, so the spring thaw-weakening window never opens.
    heave_relaxation_mm_per_dd: float = Field(default=0.15, ge=0)
    ice_richness_reference_mm: float = Field(default=25.0, gt=0)


class ThawWeakeningConfig(BaseModel):
    """Spring thaw-weakening weights."""

    temp_scale_c: float = Field(default=8.0, gt=0)
    rad_weight: float = Field(default=0.3, ge=0)
    warming_weight: float = Field(default=0.2, ge=0)
    # Ice richness gates the index multiplicatively rather than adding to
    # it, so a warm wet day with no segregated ice scores near zero.
    ice_exponent: float = Field(default=1.0, gt=0)
    w_saturation: float = Field(default=0.6, ge=0)
    w_drainage: float = Field(default=0.4, ge=0)
    default_drainage_limitation: float = Field(default=0.4, ge=0, le=1.0)


class CyclingConfig(BaseModel):
    """Freeze-thaw cycling.

    Repeated cycling loosens and reworks soil structure independently of
    how far any single cycle heaved, so this enters the index on its own.
    """

    transition_sigma_c: float = Field(default=2.0, gt=0)
    cycle_threshold: float = Field(default=0.25, ge=0, le=1.0)
    cycle_window_days: int = Field(default=30, ge=2)
    amplitude_window_days: int = Field(default=30, ge=2)


class FavorabilityConfig(BaseModel):
    """Daily frost-heave favorability composite."""

    gradient_weight: float = Field(default=0.4, ge=0, le=1.0)


class ChronicConfig(BaseModel):
    """Chronic accumulation functional."""

    kappa: float = Field(default=1.5, gt=0)


class HazardIndexConfig(BaseModel):
    """Composite hazard-index weights and logistic shape.

    Heave magnitude and thaw weakening carry the most weight: they are
    two distinct failure modes on the same asset, and the thaw half is
    generally the more destructive.
    """

    c1_heave: float = Field(default=0.46, ge=0)
    c2_favorability: float = Field(default=0.18, ge=0)
    c3_thaw_weakening: float = Field(default=0.24, ge=0)
    #: Weighs ``cyclic_loosening_index``, which is the 30-day cycle count
    #: GATED on frost susceptibility - NOT the raw count this used to
    #: weigh. The weight is unchanged at 0.12 because measurement found
    #: nothing wrong with the weight: the quantity was a property of the
    #: AIR, so a clean sand and a lensing silt under the same weather
    #: scored an identical 1.25 cycles/30 d, a ratio of exactly 1.00. The
    #: term then carried 80 % of the sand regime's whole index and, being
    #: equal on both sides, compressed the model's central susceptibility
    #: claim from 34.2x to 7.5x against a physical 29.1x. Gated, that
    #: claim reads 32.2x. See ``kernels.cyclic_loosening_index``.
    c4_cycles: float = Field(default=0.12, ge=0)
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
    #: Its weight moves to c1_heave, keeping the sum at 1.0.
    c5_chronic: float = Field(default=0.0, ge=0)
    #: ZEROED on 2026-10-22, measured. ``examples/validate_physics_conformance.py``
    #: tested every numeric gold column of this hazard against the ordering
    #: claims its published physics requires, and ``frost_heave_anomaly`` INVERTED
    #: EVERY ONE of them - as it also did for the other two hazards tested
    #: the same way. The reason is structural rather than particular to
    #: any of them: an anomaly is a value minus its OWN climatology, so a
    #: cell that is permanently severe has an anomaly of zero while a mild
    #: cell having a slightly-less-mild day has a positive one. Blending
    #: that into an index meant to read as absolute severity works
    #: directly against it.
    #:
    #: Its weight moves to c1_heave rather than vanishing, so the weights
    #: still sum to 1.0 and the sigmoid centre keeps its meaning.
    #:
    #: The same change was already made for ice and snow by the
    #: fixed-reference work, and wind dropped the term entirely. Eight
    #: hazards still carried it when this was written; three have now been
    #: measured and corrected.
    c6_anomaly: float = Field(default=0.0, ge=0)
    # ``sigmoid_scale`` and ``sigmoid_center`` are GONE, not defaulted.
    # eec7f5b removed the logistic squash from the index - a weighted mean
    # of [0, 1] quantities is already bounded, and the squash cost the
    # index its zero - but left both parameters in the config and in the
    # kernel signature, where they were passed on every call and read by
    # nothing. A knob that looks live and is not misleads exactly the
    # person who comes to tune the weights, which is what happened here.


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


class FrostHeaveHazardModelConfig(BaseModel):
    """Top-level Frost Heave Support model configuration."""

    model_version: str = "1.0.0"
    config_version: str = "1.0"
    validation: ValidationConfig = Field(default_factory=ValidationConfig)
    surface_temperature: SurfaceTemperatureConfig = Field(
        default_factory=SurfaceTemperatureConfig,
    )
    snow: SnowInsulationConfig = Field(default_factory=SnowInsulationConfig)
    degree_day: DegreeDayConfig = Field(default_factory=DegreeDayConfig)
    frost_depth: FrostDepthConfig = Field(default_factory=FrostDepthConfig)
    soil_water: SoilWaterConfig = Field(default_factory=SoilWaterConfig)
    susceptibility: FrostSusceptibilityConfig = Field(
        default_factory=FrostSusceptibilityConfig,
    )
    water_supply: WaterSupplyConfig = Field(default_factory=WaterSupplyConfig)
    segregation: SegregationConfig = Field(default_factory=SegregationConfig)
    thaw_weakening: ThawWeakeningConfig = Field(
        default_factory=ThawWeakeningConfig,
    )
    cycling: CyclingConfig = Field(default_factory=CyclingConfig)
    favorability: FavorabilityConfig = Field(default_factory=FavorabilityConfig)
    chronic: ChronicConfig = Field(default_factory=ChronicConfig)
    hazard_index: HazardIndexConfig = Field(default_factory=HazardIndexConfig)
    climatology: ClimatologyConfig = Field(default_factory=ClimatologyConfig)
    clipping: ClippingConfig = Field(default_factory=ClippingConfig)
    execution: ExecutionConfig = Field(default_factory=ExecutionConfig)
