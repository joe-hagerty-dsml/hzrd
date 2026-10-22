"""Configuration for the soil saturation hazard model."""

from __future__ import annotations

from pydantic import BaseModel, Field, model_validator


class ValidationConfig(BaseModel):
    """Data quality bounds for meteorological inputs."""

    precip_max_mm: float = Field(default=500.0, gt=0)
    temp_min_c: float = Field(default=-60.0)
    temp_max_c: float = Field(default=60.0)


class ETConfig(BaseModel):
    """Evapotranspiration estimation parameters."""

    method: str = Field(default="hargreaves")
    hargreaves_coeff: float = Field(default=0.0023, gt=0)
    hargreaves_exponent: float = Field(default=0.5, gt=0, le=1.0)
    temp_offset_c: float = Field(default=17.8)
    ra_default_wm2: float = Field(default=200.0, gt=0)
    et_min_mm: float = Field(default=0.0, ge=0)
    et_max_mm: float = Field(default=15.0, gt=0)


class WaterBalanceConfig(BaseModel):
    """Soil water balance parameters.

    The pipeline now consumes foundation.hydrology kernels (field-capacity
    drainage). The Brooks-Corey-style ``drainage_exponent`` and
    ``max_drainage_rate_fraction`` are kept on the config for backward
    compatibility with the deprecated in-package
    :func:`hazards.soil.kernels.run_water_balance` but are NOT consumed
    by :class:`hazards.soil.pipeline.SoilHazardPipeline`.
    """

    initial_saturation_fraction: float = Field(
        default=0.40, ge=0, le=1.0,
        description="Initial soil moisture as fraction of storage capacity",
    )
    drainage_exponent: float = Field(
        default=2.5, ge=1.0, le=5.0,
        description="(DEPRECATED) Brooks-Corey drainage exponent — used by "
                    "the deprecated local kernels only.",
    )
    max_drainage_rate_fraction: float = Field(
        default=0.25, gt=0, le=1.0,
        description="(DEPRECATED) Max daily drainage as fraction of storage "
                    "capacity — used by the deprecated local kernels only.",
    )
    k_drain: float = Field(
        default=0.20, ge=0, le=1.0,
        description="Foundation field-capacity drainage rate constant. "
                    "D = k_drain * max(0, S - field_capacity_mm).",
    )


class LateralConfig(BaseModel):
    """Lateral redistribution parameters."""

    weight: float = Field(
        default=0.10, ge=0, le=1.0,
        description="Weight of lateral contribution to moisture update",
    )
    smoothing_iterations: int = Field(default=1, ge=0, le=5)


class TemporalWindowConfig(BaseModel):
    """Temporal operator window sizes."""

    windows_days: list[int] = Field(
        default_factory=lambda: [3, 7, 14, 30, 90],
        description="Rolling window sizes in days",
    )


class ThresholdConfig(BaseModel):
    """Soil moisture threshold fractions."""

    field_capacity_fraction: float = Field(default=0.65, gt=0, lt=1.0)
    saturation_fraction: float = Field(default=0.95, gt=0, le=1.0)
    wilting_point_fraction: float = Field(default=0.20, ge=0, lt=1.0)

    @model_validator(mode="after")
    def validate_ordering(self) -> ThresholdConfig:
        if not (self.wilting_point_fraction < self.field_capacity_fraction < self.saturation_fraction):
            raise ValueError(
                "Must have wilting_point < field_capacity < saturation"
            )
        return self


class ClimatologyConfig(BaseModel):
    """Climatology parameters."""

    baseline_years: int = Field(default=30, ge=1)
    percentiles: list[int] = Field(default_factory=lambda: [50, 75, 90, 95, 99])


class HazardIndexConfig(BaseModel):
    """Hazard index component weights.

    **Refitting these weights does not help, measured.**
    ``examples/fit_composite_weights.py`` fits them to NOAA Storm Events with
    blocked cross-validation, against the bar that matters: the best SINGLE
    predictor available, counting the shipped index, every baseline and every
    individual component. Scoring a refit against the hand-chosen weights is
    the comfortable comparison and says nothing - a refit almost always wins
    that one.

    Over 951 events on 94 counties, 2012-2020: the shipped index scores 0.755
    by state, a refit reaches 0.784, and raw ``precipitation`` scores
    **0.886**. The refit loses by 0.103. Read with the proxy caveat already
    attached to this hazard - the label is Flood / Flash Flood, a loose proxy
    for saturation - so the gap is partly that precipitation predicts FLOODS
    better than a saturation index does, which is not quite the same claim.

    Nothing was shipped. Two cautions for anyone re-running it. The fitted
    weights come out close to uniform at the default ridge and that is a
    regularisation artefact, not evidence the terms are equally informative:
    a rare-event log loss is tiny, so the penalty dominates. Unregularised
    they differentiate sharply and the across-fold spread blows up, i.e. they
    are then fitted to the folds. And the verdict is unchanged across three
    orders of magnitude of ridge, which is what makes this a robust null
    rather than an artefact.
    """

    #: REDUCED TO THE ANOMALY TERM ALONE, measured. The other four are
    #: zeroed rather than deleted - the pipeline still emits them as gold
    #: columns, which are meaningful descriptions of the soil state even
    #: where they are not evidence about where flooding is reported.
    #:
    #: Confirmed the sound way: the weights were changed and the PIPELINE
    #: re-run, so the index is computed per cell before the county-day
    #: aggregation. On 95 counties / 10 states / 2012-2020 the index moves
    #: **0.730 -> 0.805** against Flood and Flash Flood reports.
    #:
    #: A post-hoc search over all 31 subsets of the five terms, blending
    #: the already-aggregated gold columns, predicted +0.097 where the real
    #: gain is +0.075 - optimistic by 0.022. That is why the confirmation
    #: run is not optional: a composite is a sigmoid of a weighted sum and
    #: ``mean(sigmoid(x)) != sigmoid(mean(x))``, so any subset analysis of
    #: county-MEAN gold is analysing a different model. The same search
    #: could not reproduce four of the five hazards' own indices at all.
    #:
    #: TWO THINGS THIS DOES NOT ESTABLISH. The index still loses to
    #: precipitation, 0.805 against 0.896, so this is a model that has
    #: stopped diluting its best term rather than one that has earned its
    #: place. And the label is a PROXY - flood reports are evidence that
    #: water arrived somewhere, not that this cell's profile was saturated.
    #: Measured soil moisture (SCAN, USCRN, SMAP L4) remains the test that
    #: would settle it, and is the only thing that can promote this past a
    #: proxy correlation.
    #:
    #: WHY THIS LABEL CANNOT BE WON, measured rather than argued. The soil
    #: model predicts a STATE - how saturated the profile is - and the label
    #: is an EVENT. Their timescales are incompatible: the lag-1
    #: autocorrelation of ``anomaly_theta`` is **0.944** while the
    #: precipitation that drives flood reports is **0.191**. A predictor
    #: that smooth cannot rank instantaneous events within a county however
    #: it is weighted, and no reweighting changes an autocorrelation.
    #:
    #: Bending soil toward the label would mean adding a same-day rainfall
    #: interaction, which is the flood hazard - this platform already has
    #: one. The honest fix is the right exam: measured soil moisture (SCAN,
    #: USCRN, SMAP L4, or NOAA CPC's operational analysis, which is
    #: reachable without authentication). That is the only thing that can
    #: promote this past a proxy correlation, and it is why no model change
    #: was made on 2026-10-22 when the question was asked again.
    #:
    #: One suspicion was checked and refused. On a flood-report label the
    #: soil term that most resembles precipitation should win for the wrong
    #: reason - but it does not: ``anomaly_theta`` correlates with
    #: precipitation at Spearman 0.242, LOWER than saturation's 0.280 and
    #: well under persistence's 0.457. The most rain-like term is not the
    #: winner, so the gain is not an artefact of the proxy.
    a_saturation: float = Field(default=0.0, description="Saturation ratio weight")
    b_exceedance: float = Field(default=0.0, description="Threshold exceedance weight")
    c_anomaly: float = Field(default=1.00, description="Saturation anomaly weight")
    d_lateral: float = Field(default=0.0, description="Lateral wetness weight")
    e_persistence: float = Field(default=0.0, description="Precipitation persistence weight")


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

    THE REFERENCE IS A SATURATION ANOMALY OF 0.10 m3/m3 of volumetric water
    content. That is a large departure for a mineral soil - comparable to
    the difference between field capacity and saturation in a loam - and it
    is stated as a physical scale rather than taken from a design standard,
    because none covers soil-moisture anomaly.

    Unlike the others this term is SIGNED: a negative anomaly is a dry
    soil, which is not a saturation hazard, so the low end is zero and dry
    anomalies normalise to 0.0.

    Comparable between places and runs, which min-max is not. See
    :func:`foundation.numerics.kernels.normalize_to_reference`.
    """

    #: 1.0, which is the CONSTRUCTION BOUND rather than a chosen scale.
    #: ``anomaly_theta`` is an anomaly of a saturation RATIO, and a ratio
    #: lies in [0, 1], so its anomaly lies in [-1, +1]. A reference of 1.0
    #: therefore cannot bind, whatever the weather.
    #:
    #: The first attempt used 0.10 on the mistaken reading that this was a
    #: volumetric water content in m3/m3. It is not - the sample reaches
    #: 0.765, which exceeds the porosity of any mineral soil and should
    #: have been the clue. At 0.10 the cap bound on 17.8 % of rows and cost
    #: 0.026 of average precision.
    anomaly_reference: float = Field(
        default=1.0, gt=0,
        description="saturation-ratio anomaly bound, dimensionless",
    )


class SoilHazardModelConfig(BaseModel):
    """Complete soil saturation hazard model configuration."""

    model_version: str = "1.0.0"
    normalisation: NormalisationConfig = Field(default_factory=NormalisationConfig)
    validation: ValidationConfig = Field(default_factory=ValidationConfig)
    et: ETConfig = Field(default_factory=ETConfig)
    water_balance: WaterBalanceConfig = Field(default_factory=WaterBalanceConfig)
    lateral: LateralConfig = Field(default_factory=LateralConfig)
    temporal: TemporalWindowConfig = Field(default_factory=TemporalWindowConfig)
    threshold: ThresholdConfig = Field(default_factory=ThresholdConfig)
    climatology: ClimatologyConfig = Field(default_factory=ClimatologyConfig)
    hazard_index: HazardIndexConfig = Field(default_factory=HazardIndexConfig)
    #: DEAD KNOBS, kept only so removing them is a separate decision from
    #: this change. Nothing in this hazard's pipeline reads them - verified
    #: by grep across src/, tests/ and examples/ - so setting them has no
    #: effect whatsoever. Only the wind hazard ever applied a percentile
    #: clip, and it is now off by default there because it made the hazard
    #: time-window dependent; see ``hazards.wind.config``. Do not wire
    #: these up: a percentile clip on a hazard's primary signal ties the
    #: top of the ranking, which is where the label lives.
    outlier_percentile_low: float = Field(default=1.0, ge=0, le=50)
    outlier_percentile_high: float = Field(default=99.0, ge=50, le=100)
    execution: ExecutionConfig = Field(default_factory=ExecutionConfig)
