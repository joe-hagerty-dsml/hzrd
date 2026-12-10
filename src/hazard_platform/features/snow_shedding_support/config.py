"""Configuration models for snow shedding support precursor data.

All physics coefficients, thresholds, and bounds are config-driven so the
downstream Snow Shedding Support Model can tune behavior without code changes.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


# ───────────────────────────────────────────────────────────────────────────
# Units
# ───────────────────────────────────────────────────────────────────────────


class SheddingUnitsConfig(BaseModel):
    """Unit conventions for shedding support tables."""

    temperature: str = "celsius"
    precipitation: str = "mm"
    humidity: str = "percent"
    wind_speed: str = "m/s"
    wind_direction: str = "degrees"
    radiation: str = "W/m2"
    warming_rate: str = "C/day"
    snow_load: str = "kg/m2"
    trigger: str = "dimensionless"


# ───────────────────────────────────────────────────────────────────────────
# Antecedent snow state (consumed from snow hazard output or mocked)
# ───────────────────────────────────────────────────────────────────────────


class AntecedentSnowConfig(BaseModel):
    """Antecedent snow accretion state parameters.

    When the wet snow hazard model has not yet produced outputs for the
    target domain, this config drives mocked generation of antecedent
    radial snow state / load / persistence.
    """

    load_min_kg_m2: float = 0.0
    load_max_kg_m2: float = 40.0
    persistence_max_days: int = 14
    baseline_persistence_decay: float = Field(
        default=0.10, ge=0.0, le=1.0,
        description="Daily exponential decay applied when no new snow arrives",
    )


# ───────────────────────────────────────────────────────────────────────────
# Temperature transition support
# ───────────────────────────────────────────────────────────────────────────


class TemperatureTransitionConfig(BaseModel):
    """Temperature transition support configuration."""

    freezing_threshold_c: float = 0.0
    wet_snow_band_lower_c: float = -2.0
    wet_snow_band_upper_c: float = 2.0
    rapid_warming_rate_c_per_day: float = Field(
        default=3.0, gt=0.0,
        description="dT/dt threshold above which warming is tagged rapid",
    )
    # Sigmoid scaling for transition magnitude → [0,1] support
    transition_sigmoid_scale: float = 1.5
    transition_sigmoid_center_c: float = 2.0


# ───────────────────────────────────────────────────────────────────────────
# Radiation / surface warming support
# ───────────────────────────────────────────────────────────────────────────


class RadiationReleaseConfig(BaseModel):
    """Radiation-driven surface warming support configuration."""

    release_threshold_wm2: float = Field(default=150.0, gt=0.0)
    saturation_wm2: float = Field(default=450.0, gt=0.0)
    temperature_gate_c: float = Field(
        default=-2.0,
        description="Below this temperature, radiation contributes little to release",
    )
    temperature_gate_sigma_c: float = 3.0


# ───────────────────────────────────────────────────────────────────────────
# Wind dislodgement support
# ───────────────────────────────────────────────────────────────────────────


class WindReleaseConfig(BaseModel):
    """Wind-driven dislodgement support configuration."""

    release_threshold_mps: float = Field(default=6.0, gt=0.0)
    saturation_mps: float = Field(default=25.0, gt=0.0)
    gust_factor_default: float = Field(default=1.4, ge=1.0)
    shear_sensitivity: float = Field(
        default=1.0, gt=0.0,
        description="Exponent applied to normalized wind forcing",
    )


# ───────────────────────────────────────────────────────────────────────────
# Humidity / retention-loss support
# ───────────────────────────────────────────────────────────────────────────


class RetentionLossConfig(BaseModel):
    """Retention-loss support configuration."""

    humidity_ref_pct: float = 75.0
    humidity_sigma_pct: float = 10.0
    # weights must sum to ~1 for readability; applied via safe normalization
    w_temperature: float = 0.40
    w_radiation: float = 0.30
    w_humidity: float = 0.30


# ───────────────────────────────────────────────────────────────────────────
# Load instability support
# ───────────────────────────────────────────────────────────────────────────


class LoadInstabilityConfig(BaseModel):
    """Load instability support configuration."""

    critical_load_kg_m2: float = Field(
        default=15.0, gt=0.0,
        description="Load above which stability decreases markedly",
    )
    saturation_load_kg_m2: float = Field(default=35.0, gt=0.0)
    #: RETIRED, like ``persistence_weight`` and for the same reason: it is
    #: not a force on the bond. It weighted ``radial_snow_baseline``, which
    #: is the SNOW HAZARD's favourability rather than a load on this
    #: conductor - measured, it reads 0.225 in a regime carrying ZERO snow,
    #: so with the bond correction in place but this term still weighted,
    #: the snow-free conductor scored the MOST unstable of three at 0.112
    #: against a loaded one's 0.035.
    state_weight: float = Field(default=0.0, ge=0.0, le=1.0)
    #: The whole forcing now: the weight of what is up there.
    load_weight: float = Field(default=1.0, ge=0.0, le=1.0)
    #: RETIRED. This weighted ``persistence_days / 14`` INTO the
    #: instability, so a sleeve that had stood a fortnight scored more
    #: unstable than a fresh one. Backwards: snow sinters, and an old
    #: deposit has bonded, settled and refrozen into something harder to
    #: dislodge. Days standing is also not a FORCE on the bond, so it does
    #: not belong in the forcing at all. It now enters through
    #: ``sinter_strength`` with the opposite sign.
    persistence_weight: float = Field(default=0.0, ge=0.0, le=1.0)
    #: Max temperature at or below which the sleeve counts as frozen hard
    #: on, so the forcing has nothing to act against and the instability is
    #: zero however heavy the load.
    bond_threshold_c: float = -2.0
    #: Degrees from that threshold to a fully lubricated bond. With the
    #: default pair, -2 C gives zero weakness and 0 C gives full.
    bond_scale_c: float = Field(default=2.0, gt=0.0)
    #: How much a fortnight of sintering damps the bond weakness.
    sinter_strength: float = Field(default=0.5, ge=0.0, le=1.0)
    #: Floor on the sintering factor: age never makes a sleeve safe.
    sinter_floor: float = Field(default=0.3, gt=0.0, le=1.0)


# ───────────────────────────────────────────────────────────────────────────
# Shedding baseline
# ───────────────────────────────────────────────────────────────────────────


class SheddingBaselineConfig(BaseModel):
    """Shedding favorability baseline weights (5 components)."""

    # THE LIVE WEIGHTS. ``hazards.snow_shedding.SheddingBaselineConfig``
    # holds a second copy for its recompute path, whose ``recompute``
    # defaults to False - so these are the ones that run. The two are kept
    # equal and a test asserts it, because two sets of weights for one
    # quantity is how one of them silently stops mattering.
    # UNCHANGED when ``w_retention_loss`` was retired. This baseline
    # divides by the weight total, so removing a term already
    # renormalises the rest and preserves the declared balance. An
    # earlier version added +0.05 to each of these to absorb the freed
    # weight, which was gratuitous hand-weighting.
    w_temperature_trigger: float = 0.25
    w_radiation_trigger: float = 0.20
    w_wind_trigger: float = 0.20
    #: Kept: the only term here that knows whether the sleeve can let go.
    w_load_instability: float = 0.20
    #: RETIRED: ``compute_retention_loss_support`` is
    #: ``w_T*temperature_trigger + w_R*radiation_trigger + w_H*dryness``, so
    #: weighting it counted temperature once directly and again inside it -
    #: measured at 0.878 Spearman with ``temperature_trigger``. A composite
    #: must not contain both a term and a function of that term.
    w_retention_loss: float = 0.0
    # ``sigmoid_scale``/``sigmoid_center`` are GONE: the squash bounded an
    # already-bounded weighted mean and left a 0.0759 floor under a bare
    # conductor.


# ───────────────────────────────────────────────────────────────────────────
# Climatology
# ───────────────────────────────────────────────────────────────────────────


class SheddingClimatologyConfig(BaseModel):
    """Climatology parameters."""

    percentiles: list[int] = Field(default_factory=lambda: [10, 25, 50, 75, 90, 95, 99])
    seasons: dict[str, list[int]] = Field(default_factory=lambda: {
        "winter": [12, 1, 2], "spring": [3, 4, 5],
        "summer": [6, 7, 8], "fall": [9, 10, 11],
    })


# ───────────────────────────────────────────────────────────────────────────
# Clipping
# ───────────────────────────────────────────────────────────────────────────


class SheddingClippingConfig(BaseModel):
    """Clipping bounds for derived quantities."""

    trigger_min: float = 0.0
    trigger_max: float = 1.0
    load_min_kg_m2: float = 0.0
    load_max_kg_m2: float = 100.0
    warming_rate_min_c_per_day: float = -20.0
    warming_rate_max_c_per_day: float = 20.0
    baseline_min: float = 0.0
    baseline_max: float = 1.0


# ───────────────────────────────────────────────────────────────────────────
# Mock data
# ───────────────────────────────────────────────────────────────────────────


class SheddingMockConfig(BaseModel):
    """Mock data generation parameters.

    Seed offsets are staggered from snow_support to avoid correlation
    between shedding and snow mock fields generated in the same run.
    """

    seed: int = Field(default=700, ge=0)
    # Antecedent snow state
    load_range_kg_m2: tuple[float, float] = (0.0, 40.0)
    persistence_range_days: tuple[int, int] = (0, 14)
    antecedent_snow_probability: float = Field(default=0.45, ge=0.0, le=1.0)
    # Temperature / radiation / wind / humidity (used when a forcing not supplied)
    temperature_mean_annual_c: float = 10.5
    temperature_seasonal_amplitude_c: float = 13.0
    temperature_min_range_c: tuple[float, float] = (-25.0, 20.0)
    temperature_max_range_c: tuple[float, float] = (-15.0, 30.0)
    radiation_range_wm2: tuple[float, float] = (20.0, 450.0)
    wind_range_mps: tuple[float, float] = (0.5, 25.0)
    humidity_range_pct: tuple[float, float] = (30.0, 100.0)
    gust_factor_range: tuple[float, float] = (1.2, 2.0)


# ───────────────────────────────────────────────────────────────────────────
# Forecast
# ───────────────────────────────────────────────────────────────────────────


class SheddingForecastConfig(BaseModel):
    """Forecast interface parameters."""

    horizons_hours: list[int] = Field(default_factory=lambda: [6, 12, 24, 48, 72, 120, 168])
    issue_frequency_hours: int = Field(default=6, ge=1)
    sample_fraction: float = Field(default=0.02, gt=0.0, le=1.0)


# ───────────────────────────────────────────────────────────────────────────
# Top-level shedding support config
# ───────────────────────────────────────────────────────────────────────────


class SleeveAccretionConfig(BaseModel):
    """Standing wet-snow sleeve on the conductor, from the Snow hazard.

    Feeds :func:`foundation.accretion.snow_sleeve_load_kg_m2`. CALIBRATION
    STATUS: the degree-day melt factor is of the literature's order for an
    exposed deposit and is NOT fitted to measured sleeve persistence, so
    the load is a relative magnitude until it is checked against observed
    conductor loads.
    """

    #: Degree-day ablation, kg/m2 per degree-day above the threshold.
    #: Collection efficiency floor for DRY snow. Must not be zero: the
    #: sticking efficiency contains the wet-snow band (0.0012 at -5 C), so
    #: a zero floor says a cold storm loads nothing, which is the defect
    #: ``snow_water_equivalent`` was corrected for.
    dry_collection_floor: float = Field(default=0.25, ge=0.0, le=1.0)
    melt_kg_m2_per_degree_day: float = Field(default=1.5, ge=0.0)
    melt_threshold_c: float = 0.0
    #: Matches ``SheddingIntensityConfig.load_saturation_kg_m2`` so the
    #: ceiling of the recursion and the reference the index normalises
    #: against cannot drift apart.
    max_load_kg_m2: float = Field(default=40.0, gt=0.0)
    #: Load above which the conductor counts as carrying a sleeve, for the
    #: persistence counter only.
    present_load_kg_m2: float = Field(default=0.1, gt=0.0)
    #: Matches the mock's ``persistence_range_days`` upper bound, so the
    #: derived and mocked paths produce the same-shaped column.
    max_persistence_days: int = Field(default=14, ge=1)


class SheddingSupportConfig(BaseModel):
    """Aggregate configuration for the full shedding support framework."""

    sleeve: SleeveAccretionConfig = Field(

        default_factory=SleeveAccretionConfig)

    units: SheddingUnitsConfig = Field(default_factory=SheddingUnitsConfig)
    antecedent: AntecedentSnowConfig = Field(default_factory=AntecedentSnowConfig)
    temperature_transition: TemperatureTransitionConfig = Field(
        default_factory=TemperatureTransitionConfig,
    )
    radiation: RadiationReleaseConfig = Field(default_factory=RadiationReleaseConfig)
    wind: WindReleaseConfig = Field(default_factory=WindReleaseConfig)
    retention: RetentionLossConfig = Field(default_factory=RetentionLossConfig)
    load_instability: LoadInstabilityConfig = Field(default_factory=LoadInstabilityConfig)
    baseline: SheddingBaselineConfig = Field(default_factory=SheddingBaselineConfig)
    climatology: SheddingClimatologyConfig = Field(default_factory=SheddingClimatologyConfig)
    clipping: SheddingClippingConfig = Field(default_factory=SheddingClippingConfig)
    mock: SheddingMockConfig = Field(default_factory=SheddingMockConfig)
    forecast: SheddingForecastConfig = Field(default_factory=SheddingForecastConfig)
