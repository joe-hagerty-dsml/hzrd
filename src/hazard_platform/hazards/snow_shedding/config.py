"""Configuration for the Snow Shedding Support Model.

Every threshold, weight, exponent, and normalization bound used by the
model is declared here. All defaults match the Section 5F spec; the
``snow_shedding_model.yaml`` file is the authoritative runtime source.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


# ───────────────────────────────────────────────────────────────────────────
# Section 3–7: trigger refinement coefficients
# ───────────────────────────────────────────────────────────────────────────


class TriggerRefinementConfig(BaseModel):
    """Optional post-processing applied to precursor trigger supports.

    The precursor framework already produces bounded [0,1] values; this
    config lets the model re-scale, apply a smoothing sigmoid, or gate
    tiny values to zero without re-implementing the physics.
    """

    sigmoid_scale: float = Field(default=1.0, gt=0.0)
    sigmoid_center: float = 0.5
    floor_threshold: float = Field(default=0.0, ge=0.0, le=1.0)
    apply_sigmoid: bool = False


# ───────────────────────────────────────────────────────────────────────────
# Section 8: baseline favorability recombination
# ───────────────────────────────────────────────────────────────────────────


class SheddingBaselineConfig(BaseModel):
    """Weights for the 5-component baseline favorability recombination.

    By default the model trusts the precursor's ``shedding_favorability_baseline``
    directly. When ``recompute`` is True the pipeline will recompute the
    baseline from its five triggers using these weights.
    """

    recompute: bool = False
    a1_temperature: float = 0.25
    a2_radiation: float = 0.20
    a3_wind: float = 0.20
    #: UNCHANGED at 0.20, deliberately, against an earlier objection of
    #: mine that it could not be earning its weight. Measured, its p95 is
    #: 0.00000 in all three conformance regimes - but that is now a
    #: property of the PHYSICS rather than a defect: a sleeve becomes
    #: unstable and begins melting at the same moment, so the window in
    #: which load and warmth coexist is genuinely short. Being near-zero
    #: in every regime alike, it also scales them all by the same factor
    #: and changes no RATIO, so there is no claim-level case for removing
    #: it either.
    #:
    #: And it is the ONLY term here that knows whether the sleeve can
    #: actually let go - the bond state, added in 338a729. Zeroing it would
    #: delete that and leave a baseline made entirely of weather. The
    #: anomaly term in the INDEX was zeroed for being identically zero AND
    #: wrong-shaped; this one is right-shaped and quiet, which is not the
    #: same thing.
    a4_load_instability: float = 0.20
    #: RETIRED: it is a FUNCTION OF TWO TERMS ALREADY IN THIS SUM.
    #: ``compute_retention_loss_support`` is
    #: ``w_T*temperature_trigger + w_R*radiation_trigger + w_H*dryness``,
    #: so weighting it here counted temperature once directly at 0.25 and
    #: again inside this 0.15. Measured, it is **0.878 Spearman-correlated
    #: with ``temperature_trigger``** - very largely a restatement of it.
    #: A composite must not contain both a term and a function of that
    #: term.
    #:
    #: Its one unique input, the dryness signal, is the weakest of the
    #: three it is built from, and plumbing that alone into this sum would
    #: be a new quantity rather than a corrected weight. Dropping it costs
    #: the thaw-versus-cold claim 1.657 -> 1.597 on the p95 the claim uses,
    #: which is reported rather than hidden: this is shipped on removing a
    #: double count, NOT on improving a number.
    a5_retention_loss: float = 0.0
    # ``sigmoid_scale``/``sigmoid_center`` are GONE. The baseline squash was
    # removed with the probability one: ``z`` is a weighted mean of five
    # [0, 1] terms over weights summing to 1, so it was already bounded, and
    # the squash left a 0.0759 floor that the probability chain turned into
    # 0.0728 - a 7.3 % chance of snow leaving a bare conductor.


# ───────────────────────────────────────────────────────────────────────────
# Section 9: probability + intensity
# ───────────────────────────────────────────────────────────────────────────


class SheddingProbabilityConfig(BaseModel):
    """Shedding probability configuration.

    ``Shed_prob(x,t) = G_presence(x,t) * Shed_base(x,t)``
    """

    #: Load at which the presence gate saturates, kg/m2. A PRESENCE
    #: threshold, not a magnitude: above it every day reads 1.0 and only
    #: the near-empty conductors are damped, because magnitude is already
    #: carried by ``SheddingIntensityConfig.load_saturation_kg_m2`` (40.0)
    #: and counting it twice would make intensity quadratic in the load.
    #: 1.0 kg/m2 over a span is a visible sleeve of snow and is sheddable;
    #: below that there is nothing to come off.
    presence_load_kg_m2: float = Field(default=1.0, gt=0.0)
    # ``sigmoid_scale``/``sigmoid_center`` are GONE: the squash bounded an
    # already-bounded weighted mean and gave the chain a 0.0728 floor at
    # zero forcing. See ``kernels.shedding_probability``.


class SheddingIntensityConfig(BaseModel):
    """Shedding intensity normalization.

    ``Shed_int(x,t) = Shed_prob(x,t) * L_snow_norm(x,t)``

    Normalization is min–max across the input window.
    """

    load_normalization: str = Field(default="min_max",
        description="'min_max' or 'saturation'. Saturation uses load_saturation_kg_m2.")
    load_saturation_kg_m2: float = Field(default=40.0, gt=0.0)


# ───────────────────────────────────────────────────────────────────────────
# Section 10: temporal operators
# ───────────────────────────────────────────────────────────────────────────


class TemporalConfig(BaseModel):
    """Rolling window configuration."""

    rolling_windows_days: list[int] = Field(
        default_factory=lambda: [1, 3, 7, 30],
        description="Required by spec Section 10: k ∈ {1, 3, 7, 30}.",
    )
    exceedance_threshold: float = Field(default=0.3, ge=0.0, le=1.0,
        description="τ_shed for E_shed,k(x,t)")


# ───────────────────────────────────────────────────────────────────────────
# Section 11: climatology + anomaly
# ───────────────────────────────────────────────────────────────────────────


class ClimatologyConfig(BaseModel):
    """Climatology configuration (monthly basis)."""

    percentiles: list[int] = Field(
        default_factory=lambda: [10, 25, 50, 75, 90, 95, 99],
    )
    min_obs_for_std: int = Field(default=2, ge=1)


# ───────────────────────────────────────────────────────────────────────────
# Section 12: spatial smoothing
# ───────────────────────────────────────────────────────────────────────────


class SmoothingConfig(BaseModel):
    """Neighbor smoothing configuration."""

    enabled: bool = False
    # Applied before hazard-index construction when enabled (Section 12)
    smooth_probability: bool = True
    smooth_intensity: bool = True
    smooth_hazard_index: bool = False
    self_weight: float = Field(default=0.5, ge=0.0, le=1.0)


# ───────────────────────────────────────────────────────────────────────────
# Section 13: chronic release functional
# ───────────────────────────────────────────────────────────────────────────


class ChronicConfig(BaseModel):
    """Cumulative release-opportunity functional.

    ``D_shed(x,t) = Σ Shed_int(x,t)^κ``
    """

    kappa: float = Field(default=1.5, gt=0.0)


# ───────────────────────────────────────────────────────────────────────────
# Section 14: final hazard / support index
# ───────────────────────────────────────────────────────────────────────────


class HazardIndexConfig(BaseModel):
    """Weights for the final support index.

    ``H = b1*prob_n + b2*int_n + b3*cum_n + b4*D_n + b5*anom_n``

    Weights are normalized internally if they do not sum to 1.0.
    """

    #: UNCHANGED when the chronic and anomaly terms were zeroed. The
    #: index divides by the weight TOTAL, so removing a term already
    #: renormalises the rest proportionally and preserves the relative
    #: balance the model declared. An earlier version of this change
    #: bumped this weight to absorb the freed amount, which was
    #: gratuitous hand-weighting: it altered the relative balance for
    #: no reason and had no justification beyond keeping a sum at 1.0.
    b1_probability: float = 0.30
    b2_intensity: float = 0.25
    b3_cumulative: float = 0.20
    #: ZEROED, structurally. ``chronic_shedding_functional`` is
    #: ``cumsum(Shed_int^kappa)`` - an UNBOUNDED running cumsum, so it is
    #: monotone in the LENGTH OF THE RECORD and has no fixed reference to
    #: normalise against: its scale is set by how many days were asked
    #: for, not by any physical quantity. Min-max hid that by rescaling it
    #: per run; measured on the conformance fixture it reached 1.05 - above
    #: the unit interval every other term lives in - and it ranked a warm
    #: snow-free spell ABOVE a thaw after a loading storm, 1.05 to 0.60,
    #: because that cell had simply been accumulating longer.
    #:
    #: Wind's ``fatigue_damage`` was dropped for exactly this after being
    #: measured as "time since record start", and frost heave, galloping
    #: and wet-dry lost the same term to eec7f5b.
    b4_chronic: float = 0.0
    #: ZEROED. Two independent reasons, either sufficient.
    #:
    #: It is IDENTICALLY ZERO on this forcing - 0.00000 in every regime of
    #: the conformance fixture - so 0.15 of the index weight was carried
    #: by a term that could not move the answer at all, diluting every
    #: other term by 15 % for nothing.
    #:
    #: And an anomaly is the wrong SHAPE for this index regardless: it is
    #: a value minus its own climatology, so a cell that is permanently
    #: severe scores zero while a mild cell having a less-mild day scores
    #: positive. Blended into an index meant to read as absolute severity
    #: it works directly against it - measured, the ``*_anomaly`` term
    #: INVERTED every ordering claim in all three hazards tested for it.
    b5_anomaly: float = 0.0
    # ``sigmoid_scale``/``sigmoid_center`` are GONE: the squash bounded an
    # already-bounded weighted mean and put a 0.0474 floor under a cell
    # with every term at zero. See ``kernels.shedding_hazard_index``.


# ───────────────────────────────────────────────────────────────────────────
# Section 15: forecast propagation
# ───────────────────────────────────────────────────────────────────────────


class ForecastConfig(BaseModel):
    """Forecast-mode parameters."""

    # Persistence-decay applied to antecedent snow load during propagation.
    load_decay_per_day: float = Field(default=0.10, ge=0.0, le=1.0)
    # Ensemble threshold list used when computing P(H > h*).
    ensemble_exceedance_thresholds: list[float] = Field(
        default_factory=lambda: [0.25, 0.50, 0.75],
    )


# ───────────────────────────────────────────────────────────────────────────
# Normalization + clipping
# ───────────────────────────────────────────────────────────────────────────


class NormalizationConfig(BaseModel):
    """Global normalization + clipping bounds."""

    # Method: "min_max" (default) or "z_score" (when std > 0)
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
    """Clipping bounds for output quantities."""

    probability_min: float = 0.0
    probability_max: float = 1.0
    intensity_min: float = 0.0
    intensity_max: float = 1.0
    index_min: float = 0.0
    index_max: float = 1.0


# ───────────────────────────────────────────────────────────────────────────
# Top-level model config
# ───────────────────────────────────────────────────────────────────────────


class SnowSheddingModelConfig(BaseModel):
    """Aggregate configuration for the Snow Shedding Support Model."""

    model_version: str = "1.0.0"
    config_version: str = "1.0.0"

    trigger_refinement: TriggerRefinementConfig = Field(
        default_factory=TriggerRefinementConfig,
    )
    baseline: SheddingBaselineConfig = Field(default_factory=SheddingBaselineConfig)
    probability: SheddingProbabilityConfig = Field(
        default_factory=SheddingProbabilityConfig,
    )
    intensity: SheddingIntensityConfig = Field(
        default_factory=SheddingIntensityConfig,
    )
    temporal: TemporalConfig = Field(default_factory=TemporalConfig)
    climatology: ClimatologyConfig = Field(default_factory=ClimatologyConfig)
    smoothing: SmoothingConfig = Field(default_factory=SmoothingConfig)
    chronic: ChronicConfig = Field(default_factory=ChronicConfig)
    hazard_index: HazardIndexConfig = Field(default_factory=HazardIndexConfig)
    forecast: ForecastConfig = Field(default_factory=ForecastConfig)
    normalization: NormalizationConfig = Field(default_factory=NormalizationConfig)
    clipping: ClippingConfig = Field(default_factory=ClippingConfig)
