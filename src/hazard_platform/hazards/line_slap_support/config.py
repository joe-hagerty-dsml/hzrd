"""Configuration for the Line Slap Support Model (Section 5H).

Mirrors the structure of ``SnowSheddingModelConfig`` so downstream tooling
can treat the two models symmetrically.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


# ── Trigger refinement (Sections 3–7) ───────────────────────────────────────


class TriggerRefinementConfig(BaseModel):
    """Optional post-processing applied to each of the 5 precursor supports.

    Defaults are pass-through; enable ``apply_sigmoid`` or ``floor_threshold``
    to shape triggers without re-implementing their physics.
    """

    sigmoid_scale: float = Field(default=1.0, gt=0.0)
    sigmoid_center: float = 0.5
    floor_threshold: float = Field(default=0.0, ge=0.0, le=1.0)
    apply_sigmoid: bool = False


# ── Baseline recombination (Section 8) ──────────────────────────────────────


class LineSlapBaselineConfig(BaseModel):
    """Weights for the 5-component baseline recombination.

    Default: ``recompute=False`` (trust the 5G baseline). When ``True``,
    the pipeline rebuilds the baseline from its five triggers with these
    weights.
    """

    recompute: bool = False
    a1_recent_release: float = 0.20
    a2_release_transition: float = 0.20
    a3_asymmetric_loading: float = 0.20
    a4_dynamic_excitation: float = 0.20
    a5_rebound_opportunity: float = 0.20
    sigmoid_scale: float = Field(default=5.0, gt=0.0)
    sigmoid_center: float = 0.5


# ── Probability + intensity (Section 9) ─────────────────────────────────────


class LineSlapProbabilityConfig(BaseModel):
    """``LS_prob(x,t) = A_asym(x,t) * LS_base(x,t)``.

    No parameters: the gate is the asymmetric-release support itself and
    the squash is gone. ``sigmoid_scale``/``sigmoid_center`` were removed
    because the baseline is already bounded and the squash only put a
    0.0474 floor under a bare, still conductor.
    """


class LineSlapIntensityConfig(BaseModel):
    """Intensity normalization.

    ``LS_int(x,t) = LS_prob(x,t) * h_load(I_state, S_state)``
    """

    # How the combined ice+snow state is projected to [0,1]:
    #   "min_max"    — global min/max across the input window
    #   "saturation" — (ice + snow) / load_saturation clipped to [0,1]
    load_normalization: str = "min_max"
    load_saturation: float = Field(default=1.5, gt=0.0)
    # Combine ice and snow states into a single "load" proxy via weighted sum
    ice_weight: float = 0.5
    snow_weight: float = 0.5


# ── Temporal (Section 10) ───────────────────────────────────────────────────


class TemporalConfig(BaseModel):
    """Rolling windows required by Section 10: ``k ∈ {1, 3, 7, 30}``."""

    rolling_windows_days: list[int] = Field(
        default_factory=lambda: [1, 3, 7, 30],
    )
    exceedance_threshold: float = Field(default=0.3, ge=0.0, le=1.0,
        description="τ_ls for E_ls,k(x,t)")


# ── Climatology (Section 11) ────────────────────────────────────────────────


class ClimatologyConfig(BaseModel):
    """Monthly climatology configuration."""

    percentiles: list[int] = Field(
        default_factory=lambda: [10, 25, 50, 75, 90, 95, 99],
    )
    min_obs_for_std: int = Field(default=2, ge=1)


# ── Spatial smoothing (Section 12) ──────────────────────────────────────────


class SmoothingConfig(BaseModel):
    """Spatial smoothing hook. Off by default."""

    enabled: bool = False
    smooth_probability: bool = True
    smooth_intensity: bool = True
    smooth_hazard_index: bool = False
    self_weight: float = Field(default=0.5, ge=0.0, le=1.0)


# ── Chronic (Section 13) ────────────────────────────────────────────────────


class ChronicConfig(BaseModel):
    """``D_ls(x,t) = cumsum(LS_int(x,t)^κ)``."""

    kappa: float = Field(default=1.5, gt=0.0)


# ── Hazard / support index (Section 14) ─────────────────────────────────────


class HazardIndexConfig(BaseModel):
    """Weights + sigmoid parameters for the final support index.

    Weights are renormalized to sum to 1 internally.
    """

    b1_probability: float = 0.30
    b2_intensity: float = 0.25
    b3_cumulative: float = 0.20
    b4_chronic: float = 0.10
    b5_anomaly: float = 0.15
    sigmoid_scale: float = Field(default=6.0, gt=0.0)
    sigmoid_center: float = 0.5


# ── Forecast (Section 15) ───────────────────────────────────────────────────


class ForecastConfig(BaseModel):
    """Forecast-mode parameters."""

    load_decay_per_day: float = Field(default=0.10, ge=0.0, le=1.0)
    ensemble_exceedance_thresholds: list[float] = Field(
        default_factory=lambda: [0.25, 0.50, 0.75],
    )


# ── Normalization + clipping ────────────────────────────────────────────────


class NormalizationConfig(BaseModel):
    """Global normalization config."""

    method: str = "min_max"
    #: DEAD KNOBS, kept only so removing them is a separate decision from
    #: this change. Nothing in this hazard's pipeline reads them - verified
    #: by grep across src/, tests/ and examples/ - so setting them has no
    #: effect whatsoever. Only the wind hazard ever applied a percentile
    #: clip, and it is now off by default there because it made the hazard
    #: time-window dependent; see ``hazards.wind.config``. Do not wire
    #: these up: a percentile clip on a hazard's primary signal ties the
    #: top of the ranking, which is where the label lives.
    outlier_percentile_low: float = Field(default=1.0, ge=0.0, le=50.0)
    outlier_percentile_high: float = Field(default=99.0, ge=50.0, le=100.0)


class ClippingConfig(BaseModel):
    """Output clipping bounds."""

    probability_min: float = 0.0
    probability_max: float = 1.0
    intensity_min: float = 0.0
    intensity_max: float = 1.0
    index_min: float = 0.0
    index_max: float = 1.0


# ── Top-level ───────────────────────────────────────────────────────────────


class LineSlapModelConfig(BaseModel):
    """Aggregate configuration for the Line Slap Support Model."""

    model_version: str = "1.0.0"
    config_version: str = "1.0.0"

    trigger_refinement: TriggerRefinementConfig = Field(
        default_factory=TriggerRefinementConfig,
    )
    baseline: LineSlapBaselineConfig = Field(default_factory=LineSlapBaselineConfig)
    probability: LineSlapProbabilityConfig = Field(
        default_factory=LineSlapProbabilityConfig,
    )
    intensity: LineSlapIntensityConfig = Field(
        default_factory=LineSlapIntensityConfig,
    )
    temporal: TemporalConfig = Field(default_factory=TemporalConfig)
    climatology: ClimatologyConfig = Field(default_factory=ClimatologyConfig)
    smoothing: SmoothingConfig = Field(default_factory=SmoothingConfig)
    chronic: ChronicConfig = Field(default_factory=ChronicConfig)
    hazard_index: HazardIndexConfig = Field(default_factory=HazardIndexConfig)
    forecast: ForecastConfig = Field(default_factory=ForecastConfig)
    normalization: NormalizationConfig = Field(default_factory=NormalizationConfig)
    clipping: ClippingConfig = Field(default_factory=ClippingConfig)
