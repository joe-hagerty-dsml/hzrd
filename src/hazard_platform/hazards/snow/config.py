"""Configuration for the snow accretion hazard model."""

from __future__ import annotations

from pydantic import BaseModel, Field


class ValidationConfig(BaseModel):
    """Input data quality bounds."""

    temp_min_c: float = Field(default=-60.0)
    temp_max_c: float = Field(default=60.0)
    precip_max_mm: float = Field(default=300.0, gt=0)
    wind_max_mps: float = Field(default=60.0, gt=0)


class WetSnowBandConfig(BaseModel):
    """Wet-snow temperature band parameters (Section 3)."""

    t_wet_c: float = Field(default=0.5, description="Center of wet-snow Gaussian band (C)")
    sigma_c: float = Field(default=1.5, gt=0, description="Width of wet-snow Gaussian band")


class PhasePartitionConfig(BaseModel):
    """Snow phase partition parameters (Section 4)."""

    rain_threshold_c: float = Field(default=2.0)
    snow_threshold_c: float = Field(default=-2.0)
    snow_water_ratio: float = Field(default=0.1, gt=0, le=1.0)


class StickingConfig(BaseModel):
    """Sticking efficiency parameters (Section 6)."""

    rh_threshold_pct: float = Field(default=70.0, ge=0, le=100)
    wind_optimal_mps: float = Field(default=4.0, ge=0)
    wind_max_mps: float = Field(default=20.0, gt=0)


class BaselineConfig(BaseModel):
    """Snow accretion baseline weights (Section 9)."""

    w_precip: float = Field(default=0.35, ge=0, le=1.0)
    w_sticking: float = Field(default=0.30, ge=0, le=1.0)
    w_retention: float = Field(default=0.20, ge=0, le=1.0)
    w_density: float = Field(default=0.15, ge=0, le=1.0)


class TemporalConfig(BaseModel):
    """Temporal operator parameters (Section 10)."""

    rolling_windows_days: list[int] = Field(
        default_factory=lambda: [3, 7, 30, 90],
    )
    exceedance_threshold: float = Field(default=0.3, ge=0, le=1.0)


class ClimatologyConfig(BaseModel):
    """Climatology parameters (Section 11)."""

    percentiles: list[int] = Field(
        default_factory=lambda: [50, 75, 90, 95, 99],
    )


class ChronicConfig(BaseModel):
    """Chronic snow functional parameters (Section 12)."""

    kappa: float = Field(default=1.5, gt=0)


class HazardIndexConfig(BaseModel):
    """Hazard index component weights (Section 13).

    **Refitting these weights does not help, measured.**
    ``examples/fit_composite_weights.py`` fits them to NOAA Storm Events with
    blocked cross-validation, against the bar that matters: the best SINGLE
    predictor available, counting the shipped index, every baseline and every
    individual component. Scoring a refit against the hand-chosen weights is
    the comfortable comparison and says nothing - a refit almost always wins
    that one.

    Over 453 events on 94 counties, 2012-2020: the shipped index scores 0.743
    by state, a refit reaches 0.771, and a two-line ``cold_and_wet``
    predictor - precipitation times a near-freezing temperature window -
    scores **0.920**. The refit loses by 0.149, the widest gap of the four
    composites tested. This is the same finding ice produced, and the same
    response applies: report it rather than refit until the composite wins.

    Nothing was shipped. Two cautions for anyone re-running it. The fitted
    weights come out close to uniform at the default ridge and that is a
    regularisation artefact, not evidence the terms are equally informative:
    a rare-event log loss is tiny, so the penalty dominates. Unregularised
    they differentiate sharply and the across-fold spread blows up, i.e. they
    are then fitted to the folds. And the verdict is unchanged across three
    orders of magnitude of ridge, which is what makes this a robust null
    rather than an artefact.
    """

    #: THE SNOW-WATER-EQUIVALENT TERM NOW CARRIES THE WHOLE WEIGHT, and
    #: the six wet-snow terms are zeroed rather than deleted - they remain
    #: correct descriptions of wet-snow ADHESION, which is real physics for
    #: conductor accretion and is still emitted as gold.
    #:
    #: What was wrong. Every strong term in the composite was multiplied by
    #: the wet-snow band, ``exp(-(T-0.5)^2/(2*1.5^2))``, which is 0.0012 at
    #: -5 C. Measured on 129,390 cold-month county-days over 95 counties
    #: and 9 years, 28 % of reported snow events occur below -5 C and
    #: ``wet_snow_precipitation`` is exactly zero on 30 % of event days. A
    #: band that is right for adhesion was applied to a model of LOAD, and
    #: load is mass: a 40 cm dry snowfall at -8 C loads a span whether or
    #: not it sticks.
    #:
    #: What fixed it, and it is one change with no fitted parameters: feed
    #: the phase partition the daily MINIMUM temperature rather than the
    #: mean. The minimum bounds whether snow was possible at all; a day
    #: averaging +4 C with a -1 C minimum can snow heavily. Same kernel,
    #: same shipped thresholds, different input.
    #:
    #: =============================  ========  =========
    #: predictor                      pooled    held-out
    #: =============================  ========  =========
    #: P x snow_frac(T_min)  SHIPPED  0.9463    0.9493
    #: cold_and_wet baseline          0.9155    0.9202
    #: P x snow_frac(T_mean)          0.9076    0.9038
    #: the six-term composite         --        0.6669
    #: =============================  ========  =========
    #:
    #: Paired cluster bootstrap on the county, both statistics resolved:
    #: **+0.0308 [+0.0230, +0.0402] pooled** and **+0.0197 [+0.0143,
    #: +0.0252] per-county** against the baseline, **+0.2404** against the
    #: shipped composite, and it beats the baseline in **9 of 9** yearly
    #: folds. This is the first composite here to beat its trivial rival on
    #: a damage label.
    #:
    #: TWO WRONG TURNS, recorded because they shaped the result. A 2-day
    #: accumulation looked best at 0.9023 on the 80-event SNODAS overlap;
    #: on the full 453-event footprint out-of-fold selection chose a
    #: 1-day window in 9 of 9 folds and the accumulation gain vanished -
    #: the small footprint gave the wrong answer. And the first fix used
    #: ``snow_frac(T_mean)``, which has the MIRROR defect: it is zero above
    #: +2 C, so it was blind to the 9 % of events that occur warmer, just
    #: as the shipped model was blind below -5 C. The minimum fixes both
    #: tails at once.
    #:
    #: A grid search over the band centre and width ran to its boundary in
    #: all 9 folds, which is what showed the FAMILY was mis-specified
    #: rather than the parameters mis-tuned, and pointed at the phase
    #: discriminator instead of the weighting.
    d0_swe: float = Field(
        default=1.00, description="Snow water equivalent weight",
    )
    d1_precip: float = Field(default=0.0, description="Wet snow precipitation weight")
    d2_sticking: float = Field(default=0.0, description="Sticking efficiency weight")
    d3_retention: float = Field(default=0.0, description="Wetness retention weight")
    d4_cumulative: float = Field(default=0.0, description="Cumulative exposure weight")
    d5_chronic: float = Field(default=0.0, description="Chronic functional weight")
    d6_anomaly: float = Field(default=0.0, description="Anomaly weight")
    sigmoid_scale: float = Field(default=6.0, gt=0)
    sigmoid_center: float = Field(default=0.5)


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


class NormalisationConfig(BaseModel):
    """Fixed reference for the index (replaces per-run min-max).

    THE REFERENCE IS A DESIGN-LEVEL DAILY SNOW WATER EQUIVALENT. 50 mm of
    SWE in a day is about 50 cm of settled snow at a 10:1 ratio - a major
    storm, and the scale at which daily snow loading becomes a structural
    question rather than a nuisance. ASCE 7 maps GROUND snow load, which is
    a seasonal accumulation and the wrong quantity for a daily index; this
    reference is stated as the engineering scale it is rather than borrowed
    from a standard that measures something else.

    Comparable between places and runs, which min-max is not. See
    :func:`foundation.numerics.kernels.normalize_to_reference`.
    """

    swe_reference_mm: float = Field(
        default=50.0, gt=0,
        description="design-level daily snow water equivalent, mm",
    )


class SnowHazardModelConfig(BaseModel):
    """Complete snow accretion hazard model configuration."""

    model_version: str = "1.0.0"
    normalisation: NormalisationConfig = Field(default_factory=NormalisationConfig)
    validation: ValidationConfig = Field(default_factory=ValidationConfig)
    wet_snow_band: WetSnowBandConfig = Field(default_factory=WetSnowBandConfig)
    phase: PhasePartitionConfig = Field(default_factory=PhasePartitionConfig)
    sticking: StickingConfig = Field(default_factory=StickingConfig)
    baseline: BaselineConfig = Field(default_factory=BaselineConfig)
    temporal: TemporalConfig = Field(default_factory=TemporalConfig)
    climatology: ClimatologyConfig = Field(default_factory=ClimatologyConfig)
    chronic: ChronicConfig = Field(default_factory=ChronicConfig)
    hazard_index: HazardIndexConfig = Field(default_factory=HazardIndexConfig)
    execution: ExecutionConfig = Field(default_factory=ExecutionConfig)
