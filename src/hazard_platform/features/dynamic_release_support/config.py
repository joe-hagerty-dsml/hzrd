"""Configuration models for the Dynamic Release / Line Slap support framework.

All physics coefficients, thresholds, weights, and bounds live here. Defaults
match the Section 5G specification; the authoritative runtime values come
from ``configs/hazards/{dynamic_release_support, line_slap_support,
release_transition_thresholds}.yaml``.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


# ───────────────────────────────────────────────────────────────────────────
# Units
# ───────────────────────────────────────────────────────────────────────────


class DynamicReleaseUnitsConfig(BaseModel):
    """Unit conventions for dynamic release support tables."""

    temperature: str = "celsius"
    humidity: str = "percent"
    wind_speed: str = "m/s"
    wind_direction: str = "degrees"
    radiation: str = "W/m2"
    support: str = "dimensionless"


# ───────────────────────────────────────────────────────────────────────────
# Antecedent state (consumed from upstream hazards or mocked)
# ───────────────────────────────────────────────────────────────────────────


class AntecedentStateConfig(BaseModel):
    """Antecedent ice/snow/shedding state defaults used when upstream outputs
    are unavailable."""

    ice_max_baseline: float = Field(default=1.0, gt=0.0)
    snow_max_baseline: float = Field(default=1.0, gt=0.0)
    shedding_probability_threshold: float = Field(default=0.3, ge=0.0, le=1.0,
        description="Probability threshold above which shedding is counted as 'recent'")
    recent_window_days: int = Field(default=3, ge=1,
        description="Rolling window used to count recent release events")


# ───────────────────────────────────────────────────────────────────────────
# Wind excitation / directional variability
# ───────────────────────────────────────────────────────────────────────────


class WindExcitationConfig(BaseModel):
    """Wind excitation + directional variability parameters.

    Directional variability uses a circular standard deviation over a rolling
    window, normalized to [0,1] by dividing by π (half the maximum possible
    circular std in radians).
    """

    variability_window_days: int = Field(default=7, ge=1)
    excitation_wind_threshold_mps: float = Field(default=6.0, gt=0.0)
    excitation_wind_saturation_mps: float = Field(default=25.0, gt=0.0)
    gust_factor_default: float = Field(default=1.4, ge=1.0)
    w_speed: float = 0.50
    w_gust: float = 0.25
    w_variability: float = 0.25


class CrosswindProxyConfig(BaseModel):
    """Cross-wind support proxy parameters.

    Without conductor orientation, variability is used as a proxy for how
    often winds deviate from a prevailing direction (i.e. how often a
    potential crosswind configuration is realized).
    """

    variability_weight: float = 0.60
    speed_weight: float = 0.40
    min_speed_mps: float = Field(default=2.0, ge=0.0)


# ───────────────────────────────────────────────────────────────────────────
# Release transition
# ───────────────────────────────────────────────────────────────────────────


class ReleaseTransitionConfig(BaseModel):
    """Release-transition support config (Section H, eq. 2)."""

    w_temperature_transition: float = 0.35
    w_freezing_exit: float = 0.30
    w_shedding_support: float = 0.35
    sigmoid_scale: float = Field(default=4.0, gt=0.0)
    sigmoid_center: float = 0.4


class DynamicReleaseTemperatureConfig(BaseModel):
    """``ri_dynamic_release_temperature_support`` parameters.

    Combines the 5E temperature transition signals with a bias toward
    above-freezing regime (where ice/snow release is likely).
    """

    w_transition_magnitude: float = 0.40
    w_above_freezing: float = 0.40
    w_freezing_exit: float = 0.20


# ───────────────────────────────────────────────────────────────────────────
# Recent release
# ───────────────────────────────────────────────────────────────────────────


class RecentReleaseConfig(BaseModel):
    """Recent-release support config (Section H, eq. 1)."""

    # Rolling window over which we measure recent shedding intensity/state change
    window_days: int = Field(default=3, ge=1)
    intensity_weight: float = 0.6
    state_change_weight: float = 0.4


# ───────────────────────────────────────────────────────────────────────────
# Asymmetric loading
# ───────────────────────────────────────────────────────────────────────────


class AsymmetricLoadingConfig(BaseModel):
    """Asymmetric loading support config (Section H, eq. 3).

    Represents the likelihood that snow/ice accretions are distributed
    unevenly — strong when both states are present simultaneously and
    heterogeneity (|ice - snow|) is non-negligible.
    """

    w_mixed_presence: float = 0.40
    w_heterogeneity: float = 0.30
    w_release_transition: float = 0.30
    # Minimum combined state below which asymmetric loading is treated as 0
    state_floor: float = 0.05


# ───────────────────────────────────────────────────────────────────────────
# Dynamic excitation
# ───────────────────────────────────────────────────────────────────────────


class DynamicExcitationConfig(BaseModel):
    """Dynamic excitation support config (Section H, eq. 4).

    ``E_dyn(x,t) = f(wind_speed, gust_factor, directional_variability)``
    """

    threshold_mps: float = Field(default=5.0, gt=0.0)
    saturation_mps: float = Field(default=25.0, gt=0.0)
    w_speed: float = 0.50
    w_gust: float = 0.25
    w_variability: float = 0.25


# ───────────────────────────────────────────────────────────────────────────
# Rebound opportunity
# ───────────────────────────────────────────────────────────────────────────


class ReboundOpportunityConfig(BaseModel):
    """Rebound opportunity support config (Section H, eq. 5).

    ``R_bnd(x,t) = f(R_rel, E_dyn, A_load)``
    """

    w_recent_release: float = 0.40
    w_dynamic_excitation: float = 0.35
    w_asymmetric_loading: float = 0.25


# ───────────────────────────────────────────────────────────────────────────
# Line slap baseline
# ───────────────────────────────────────────────────────────────────────────


class LineSlapBaselineConfig(BaseModel):
    """Line slap favorability baseline support config (Section H, eq. 6)."""

    w_recent_release: float = 0.20
    w_release_transition: float = 0.20
    w_asymmetric_loading: float = 0.20
    w_dynamic_excitation: float = 0.20
    w_rebound_opportunity: float = 0.20
    sigmoid_scale: float = Field(default=5.0, gt=0.0)
    sigmoid_center: float = 0.5


# ───────────────────────────────────────────────────────────────────────────
# Climatology
# ───────────────────────────────────────────────────────────────────────────


class DynamicReleaseClimatologyConfig(BaseModel):
    """Climatology parameters."""

    percentiles: list[int] = Field(
        default_factory=lambda: [10, 25, 50, 75, 90, 95, 99],
    )
    seasons: dict[str, list[int]] = Field(default_factory=lambda: {
        "winter": [12, 1, 2], "spring": [3, 4, 5],
        "summer": [6, 7, 8], "fall": [9, 10, 11],
    })


# ───────────────────────────────────────────────────────────────────────────
# Clipping
# ───────────────────────────────────────────────────────────────────────────


class DynamicReleaseClippingConfig(BaseModel):
    """Clipping bounds for derived quantities."""

    support_min: float = 0.0
    support_max: float = 1.0
    variability_min: float = 0.0
    variability_max: float = 1.0
    baseline_min: float = 0.0
    baseline_max: float = 1.0


# ───────────────────────────────────────────────────────────────────────────
# Mock (for when upstream outputs unavailable)
# ───────────────────────────────────────────────────────────────────────────


class DynamicReleaseMockConfig(BaseModel):
    """Mock controls for antecedent ice/snow/shedding state.

    When real upstream hazard outputs exist, they are preferred; this config
    only drives synthetic fallbacks.
    """

    seed: int = Field(default=900, ge=0)
    ice_hazard_probability: float = Field(default=0.30, ge=0.0, le=1.0)
    snow_hazard_probability: float = Field(default=0.40, ge=0.0, le=1.0)
    shedding_probability_mean: float = Field(default=0.25, ge=0.0, le=1.0)
    shedding_intensity_mean: float = Field(default=0.15, ge=0.0, le=1.0)


# ───────────────────────────────────────────────────────────────────────────
# Forecast
# ───────────────────────────────────────────────────────────────────────────


class DynamicReleaseForecastConfig(BaseModel):
    """Forecast interface parameters. Reuses the Section 5E forecast schemas
    so the ``forecast.ri_*`` table contracts are shared across sections.
    """

    horizons_hours: list[int] = Field(
        default_factory=lambda: [6, 12, 24, 48, 72, 120, 168],
    )
    issue_frequency_hours: int = Field(default=6, ge=1)
    sample_fraction: float = Field(default=0.02, gt=0.0, le=1.0)


# ───────────────────────────────────────────────────────────────────────────
# Top-level config
# ───────────────────────────────────────────────────────────────────────────


class DynamicReleaseSupportConfig(BaseModel):
    """Aggregate configuration for the dynamic-release / line-slap framework."""

    units: DynamicReleaseUnitsConfig = Field(default_factory=DynamicReleaseUnitsConfig)
    antecedent: AntecedentStateConfig = Field(default_factory=AntecedentStateConfig)
    wind_excitation: WindExcitationConfig = Field(default_factory=WindExcitationConfig)
    crosswind: CrosswindProxyConfig = Field(default_factory=CrosswindProxyConfig)
    release_transition: ReleaseTransitionConfig = Field(
        default_factory=ReleaseTransitionConfig,
    )
    dynamic_release_temperature: DynamicReleaseTemperatureConfig = Field(
        default_factory=DynamicReleaseTemperatureConfig,
    )
    recent_release: RecentReleaseConfig = Field(default_factory=RecentReleaseConfig)
    asymmetric_loading: AsymmetricLoadingConfig = Field(
        default_factory=AsymmetricLoadingConfig,
    )
    dynamic_excitation: DynamicExcitationConfig = Field(
        default_factory=DynamicExcitationConfig,
    )
    rebound: ReboundOpportunityConfig = Field(default_factory=ReboundOpportunityConfig)
    line_slap: LineSlapBaselineConfig = Field(default_factory=LineSlapBaselineConfig)
    climatology: DynamicReleaseClimatologyConfig = Field(
        default_factory=DynamicReleaseClimatologyConfig,
    )
    clipping: DynamicReleaseClippingConfig = Field(
        default_factory=DynamicReleaseClippingConfig,
    )
    mock: DynamicReleaseMockConfig = Field(default_factory=DynamicReleaseMockConfig)
    forecast: DynamicReleaseForecastConfig = Field(
        default_factory=DynamicReleaseForecastConfig,
    )
