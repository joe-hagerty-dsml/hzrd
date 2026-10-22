"""Configuration for the wind loading hazard model."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator


class TerrainAdjustmentConfig(BaseModel):
    """Terrain and roughness adjustment parameters (Section 3)."""

    z_ref_m: float = Field(default=10.0, gt=0, description="Reference height in meters")
    beta: float = Field(default=0.15, ge=0.1, le=0.3, description="Roughness exponent")
    gamma: float = Field(default=0.5, gt=0, description="Slope amplification coefficient")
    z0_min: float = Field(default=0.0001, gt=0)
    z0_max: float = Field(default=2.0, gt=0)
    f_s_max: float = Field(default=2.0, description="Max slope factor")
    f_e_min: float = Field(default=0.5, description="Min exposure factor")
    f_e_max: float = Field(default=3.0, description="Max exposure factor")


class CoastalAmplificationConfig(BaseModel):
    """Coastal amplification parameters (Section 4)."""

    alpha: float = Field(default=0.3, gt=0, description="Coastal amplification coefficient")
    lambda_decay: float = Field(default=0.1, gt=0, description="Marine exposure decay rate")
    f_c_min: float = Field(default=1.0)
    f_c_max: float = Field(default=1.5)


class GustConfig(BaseModel):
    """Gust model parameters (Section 5).

    The shipped model SYNTHESIZES the gust: ``clip(gust_factor, g_min,
    g_max) * V``, off a per-cell constant from the support frame. Hourly
    ASOS carries an observed gust instead, and ``measured_column`` is how
    a caller says so.

    Why this is opted into by name rather than detected
    ---------------------------------------------------
    The first version used the measured gust whenever a column called
    ``gust_speed_mps`` happened to be present. That is the wrong contract
    and it was caught by a test: the integration suite's shared met
    fixture already carried a random ``gust_speed_mps`` that nothing
    consumed, so presence-detection silently re-pointed the physics of a
    caller that had not asked for it, and a test contrasting a 2 m/s cell
    against a 10 m/s one started reading the fixture's unrelated gust
    instead. Nothing raised; the pressures simply stopped meaning what the
    test said.

    A column appearing is not a request. Naming it is.
    """

    g_min: float = Field(default=1.1, gt=1.0)
    g_max: float = Field(default=2.0, gt=1.0)
    measured_column: str | None = Field(
        default=None,
        description=(
            "Column holding an OBSERVED gust speed in m/s. None (the "
            "default) synthesizes the gust from gust_factor instead."
        ),
    )


class DynamicPressureConfig(BaseModel):
    """Dynamic pressure parameters (Section 6)."""

    rho_kg_m3: float = Field(default=1.225, gt=0, description="Air density")


class TemporalWindowConfig(BaseModel):
    """Temporal operator window sizes (Section 8), in DAYS.

    Days, not samples. Every rolling kernel underneath counts ROWS, so the
    pipeline converts with :attr:`CadenceConfig.samples_per_day`. That
    conversion is the whole reason this class is documented at length: the
    pipeline hard-coded a 7-row window and called it ``_7d``, which is only
    true while the input is daily.
    """

    windows_days: list[int] = Field(
        default_factory=lambda: [3, 7, 30, 90, 365],
        description="Rolling window sizes in days",
    )
    index_window_days: int = Field(
        default=7, ge=1,
        description="Window the composite index's temporal terms use, in days",
    )


class CadenceConfig(BaseModel):
    """How many input records there are per day: measured, or asserted.

    What goes wrong without it
    --------------------------
    The pipeline was written for hourly wind and has only ever been fed
    daily gridMET; its own validation note records that the gust and
    duration terms "see a single value where they expect 24". Feeding it
    hourly records fixes that - but every temporal operator in Section 8
    is a *row* window, so the same ``window=7`` that means a week on daily
    input means **seven hours** on hourly input. Nothing would raise. The
    columns would still be named ``_7d``, the index would still be in
    [0, 1], and five of its terms would quietly be measuring a different
    quantity.

    So the cadence is part of the configuration rather than an implicit
    property of whatever frame was passed in, and
    ``WindHazardPipeline._resolve_cadence`` is where it is settled.

    Inferred by default, and why
    ----------------------------
    ``samples_per_day=None`` measures the cadence from the panel's own time
    axis, which is what makes ``_7d`` mean seven days whatever the input.
    That default is not timidity about breaking things - it fixes something
    already broken. The pipeline's own test fixture has always been
    SIX-HOURLY, so its "7-day" window has always covered 42 hours. Nothing
    flagged it, because a row window cannot tell a day from a quarter of
    one. Inference is also exactly right for the only production input so
    far: daily gridMET measures 1.0 and every window is unchanged.

    Setting a number instead makes the cadence an ASSERTION. The pipeline
    then measures the data anyway and raises if the two disagree, which is
    the check worth having when a caller believes it is passing hourly data
    - a resampling bug that drops half the hours should stop the run, not
    quietly halve every window.

    Accumulating terms are divided by the resolved rate to stay per-day
    quantities: ``exceedance_count_7d`` is exceedance *day-equivalents* at
    any cadence rather than a raw sample count that would read 24x higher
    hourly. At one sample per day every such division is by 1.0, which is
    exact, so a daily run is bitwise unchanged - asserted directly in
    ``tests/unit/test_wind_cadence.py``.
    """

    samples_per_day: float | None = Field(
        default=None, gt=0,
        description=(
            "Input records per day: 1 for daily, 24 for hourly. None (the "
            "default) INFERS it from the data's own spacing."
        ),
    )
    #: Fractional tolerance when comparing the declared cadence against the
    #: spacing actually present on the panel's time axis.
    tolerance: float = Field(default=0.05, gt=0, le=0.5)
    #: Set False only to run a cadence the check would reject, which means
    #: accepting that the window names no longer describe the windows.
    verify_against_data: bool = Field(default=True)


class ExtremeEventConfig(BaseModel):
    """Extreme event thresholds (Section 9)."""

    t1_mps: float = Field(default=25.0, gt=0, description="Threshold 1 wind speed m/s")
    t2_mps: float = Field(default=35.0, gt=0, description="Threshold 2 wind speed m/s")

    @model_validator(mode="after")
    def validate_thresholds(self) -> ExtremeEventConfig:
        """Ensure t1 < t2."""
        if self.t1_mps >= self.t2_mps:
            raise ValueError(f"t1 ({self.t1_mps}) must be < t2 ({self.t2_mps})")
        return self


class SmoothingModelConfig(BaseModel):
    """Spatial smoothing parameters (Section 11)."""

    sigma_m: float = Field(default=500.0, gt=0, description="Gaussian kernel bandwidth")
    min_neighbors: int = Field(default=2, ge=1)
    self_weight: float = Field(default=0.5, ge=0, le=1)


class ClimatologyConfig(BaseModel):
    """Climatology parameters (Section 12)."""

    baseline_years: int = Field(default=30, ge=1)
    percentiles: list[int] = Field(default_factory=lambda: [50, 75, 90, 95, 99])


class FatigueConfig(BaseModel):
    """Fatigue functional parameters (Section 15)."""

    kappa: float = Field(default=2.0, ge=1.5, le=3.0, description="Fatigue exponent")


class HazardIndexConfig(BaseModel):
    """Hazard index weights (Section 16).

    **Refitting these weights does not help, measured.**
    ``examples/fit_composite_weights.py`` fits them to NOAA Storm Events with
    blocked cross-validation, against the bar that matters: the best SINGLE
    predictor available, counting the shipped index, every baseline and every
    individual component. Scoring a refit against the hand-chosen weights is
    the comfortable comparison and says nothing - a refit almost always wins
    that one.

    Over 637 events on 94 counties, 2012-2020: the shipped index scores 0.846
    by state, a refit reaches 0.873, and raw ``wind_speed_max`` scores
    **0.919**. The refit still loses by 0.047. A composite that cannot beat
    the wind speed it is computed from is not earning its five terms on this
    label - though note the label is a human report of wind DAMAGE, which
    tracks gust magnitude closely, so it may simply be the wrong outcome for
    a cumulative-exposure index to be judged on.

    **Measured again on hourly ASOS, with per-term attribution.**
    ``examples/validate_wind_asos.py`` runs this model three ways over one
    footprint - 54,224 county-days, 50 Oklahoma and Kansas counties, 39
    stations, 2015-2017 - and the result locates the loss precisely. On
    High and Strong Wind (43 event-days):

    ===========================  ======  ===================
    term                         alone   index WITHOUT it
    ===========================  ======  ===================
    ``dynamic_pressure_pa``      0.8763  0.6522
    ``exceedance_count_7d``      0.6566  0.7442
    ``variability_7d``           0.6855  0.7378
    ``windowed_cumulative_7d``   0.6732  0.7353
    ``fatigue_damage``           0.5663  **0.7664**
    all five                             0.7307
    ===========================  ======  ===================

    Read the right-hand column. Removing ANY of the four non-pressure terms
    IMPROVES the index, and removing ``fatigue_damage`` improves it most -
    0.7307 to 0.7664. Those four do not merely fail to help; each one
    subtracts. The index is a worse ranking than its own pressure term
    alone (0.8763), by 0.145.

    ``fatigue_damage`` is the clearest case. It is a running cumulative
    total, so after min-max normalisation it is close to "time since the
    record began", and it scores 0.5663 - barely above chance - while
    carrying 0.15 of the weight. A monotone accumulator cannot discriminate
    one day from another within a cell.

    So the earlier null was not about the forcing being too coarse. Given a
    measurably better input the composite transmits LESS of it: the
    pressure term faithfully carries the observed gust (0.8763 against the
    raw gust's 0.8766, as it must, being a monotone function of it) and the
    blend then discards a seventh of an AUC. The same subtraction happens
    on gridMET, just smaller - 0.8948 alone against 0.8408 blended.

    **THE FOUR TERMS ARE NOW DROPPED, and this is what decided it.**
    ``examples/measure_wind_term_subsets.py`` scores all 31 non-empty
    subsets of the five terms - keeping the shipped RELATIVE weights inside
    each subset, so nothing is fitted - across three forcings and two
    labels. ``pressure`` alone is the best subset in five of those six
    cells, and the out-of-fold selection picks it in every single fold of
    all five: the subset is chosen on two years and scored on the third,
    with the min-max bounds taken from the training years only so the test
    fold's own range cannot leak in.

    ===================  ============  =============  ===========
    arm / label          shipped five  pressure only  delta
    ===================  ============  =============  ===========
    gridmet, synoptic    0.8408        0.8948         **+0.0540**
    asos_daily, syn.     0.7204        0.8749         **+0.1546**
    asos_hourly, syn.    0.7307        0.8763         **+0.1456**
    gridmet, convective  0.6019        0.5936         -0.0083
    asos_daily, conv.    0.6291        0.7373         **+0.1082**
    asos_hourly, conv.   0.5999        0.7376         **+0.1377**
    ===================  ============  =============  ===========

    The one negative cell is the sixth, and it is the instructive one. On
    gridMET convective the best in-sample subset is
    ``pressure+cumulative+fatigue`` at 0.6133 against pressure's 0.5936 -
    a +0.020 that looks like a reason to keep two terms. It is not: the
    out-of-fold selection chooses a DIFFERENT subset in each of the three
    folds (``pressure+cumulative+fatigue``, then ``pressure+cumulative``,
    then ``pressure+fatigue``) and lands at 0.5977, +0.004 over pressure
    alone. A winner that changes every fold for a gain smaller than the
    fold spread is noise being selected, which is precisely the failure
    ``fit_composite_weights.py`` warns about. Rejected on stability.

    WHAT THIS DOES NOT CLAIM. Pressure alone still LOSES to a raw input on
    both labels - 0.8763 against ASOS peak sustained's 0.9058 on synoptic,
    and 0.7376 against gridMET precipitation's 0.9070 on convective. So
    this is not a model that has started earning its place; it is a model
    that has stopped actively destroying the signal it is handed. The
    index is now a monotone relabelling of ``dynamic_pressure_pa`` and
    carries no information that column does not, which is worth saying
    plainly rather than leaving for someone to discover.

    Two cautions for anyone re-running the weight fit. The fitted
    weights come out close to uniform at the default ridge and that is a
    regularisation artefact, not evidence the terms are equally informative:
    a rare-event log loss is tiny, so the penalty dominates. Unregularised
    they differentiate sharply and the across-fold spread blows up, i.e. they
    are then fitted to the folds. And the verdict is unchanged across three
    orders of magnitude of ridge, which is what makes this a robust null
    rather than an artefact.
    """

    #: DYNAMIC PRESSURE ONLY, at full weight. The four other terms are
    #: zeroed rather than deleted: the pipeline still computes and emits
    #: them as gold columns, because they are meaningful descriptions of
    #: the wind that downstream work and the dashboards read - they are
    #: simply not evidence about where damage occurs, and blending them
    #: into the index made it worse.
    #:
    #: Weight 1.0, not the 0.30 it carried as one of five. AUC would not
    #: notice the difference - a logistic of a positive multiple of one
    #: term is the same ranking - but the VALUE would: at 0.30 the index
    #: spans sigmoid(0)..sigmoid(0.3) = 0.500..0.574, a fourteenth of its
    #: nominal range, and every chart and threshold reading it would
    #: silently compress. At 1.0 it spans 0.500..0.731, exactly the range
    #: the five-term version spanned.
    a_pressure: float = Field(default=1.00, description="Dynamic pressure weight")
    b_exceedance: float = Field(default=0.0, description="Extreme exceedance weight (DROPPED)")
    c_variability: float = Field(default=0.0, description="Variability weight (DROPPED)")
    d_cumulative: float = Field(default=0.0, description="Cumulative exposure weight (DROPPED)")
    e_fatigue: float = Field(default=0.0, description="Fatigue weight (DROPPED)")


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
    """Fixed reference the index normalises against (Section 14).

    Replaces min-max against the run's own extremes, which made the index a
    statement about that run rather than about the world - not comparable
    between places, and depressing every pooled validation number. See
    :func:`foundation.numerics.kernels.normalize_to_reference`.

    THE REFERENCE IS THE DYNAMIC PRESSURE AT A DESIGN-LEVEL GUST.
    ``q = 0.5 * rho * V^2`` at V = 50 m/s and rho = 1.225 gives 1531 Pa.
    50 m/s is a round design-level 3-second gust: ASCE 7 basic wind speeds
    for Risk Category II reach roughly 40-50 m/s over most of CONUS and
    higher on the Gulf and Atlantic coasts. The index therefore reads as a
    FRACTION OF DESIGN PRESSURE, which is a sentence an engineer can act
    on, where "0.73 of whatever was in this run" is not.

    THE CAP BINDS, AND THE REASON IS THE AMPLIFICATION, NOT THE STANDARD.
    An earlier version of this docstring said 1531 Pa "never binds". That was
    wrong, and the guard in ``normalize_to_reference`` is what caught it.
    Measured on the 312,360-row storm-events sample, 773 county-days reach or
    pass the reference - 0.247 %, with a maximum of 3460 Pa. (A first reading
    of this quoted 15.264 %; that was the worst single PANEL of cells in the
    run, not the run, and the distinction matters because panels are batched
    by geography.)

    The cause is visible in the same sample. ``q`` is computed from the
    terrain- and coastal-AMPLIFIED gust (pipeline Section 5-6), and the
    implied speed at the maximum is 75.2 m/s against a raw gridMET
    ``gust_estimate`` whose maximum is 31.28 m/s. The ratio of amplified to
    raw speed runs at a median of 1.62 and reaches **5.99**. A sixfold
    exposure amplification is not a plausible terrain correction, so what
    puts ordinary days past a 50 m/s design level is the amplification
    chain - and raising the reference to cover it would hide that.

    So the reference stays at the value the standard gives, the guard keeps
    reporting the binding on every run, and the open work is upstream: bound
    the exposure amplification, and settle whether the index should normalise
    the amplified gust or the open-exposure gust ASCE 7 actually maps.

    Note this run is fed by gridMET, not ASOS. The ASOS gust series had a
    separate defect - an un-quality-controlled archive whose isolated 174,
    150 and 130 knot reports landed at the top of the distribution - and
    ``sources.asos.quality_control`` now rejects those at read time. It was
    never the cause of this binding, and an earlier draft of this docstring
    implied otherwise.

    What IS measured and does hold: the fixed reference beats min-max on
    comparability even while binding. Pooled Spearman against observed
    wind speed rises from 0.9226 to 0.9857 and pooled AUC from 0.9130 to
    0.9180, with per-county AUC unchanged at 0.8987 as the control.
    """

    pressure_reference_pa: float = Field(
        default=1531.25, gt=0,
        description="q at V=50 m/s, rho=1.225 - ASCE 7 design-gust scale",
    )


class WindHazardModelConfig(BaseModel):
    """Complete wind loading hazard model configuration."""

    model_version: str = "1.0.0"
    normalisation: NormalisationConfig = Field(default_factory=NormalisationConfig)
    terrain: TerrainAdjustmentConfig = Field(default_factory=TerrainAdjustmentConfig)
    coastal: CoastalAmplificationConfig = Field(default_factory=CoastalAmplificationConfig)
    gust: GustConfig = Field(default_factory=GustConfig)
    pressure: DynamicPressureConfig = Field(default_factory=DynamicPressureConfig)
    temporal: TemporalWindowConfig = Field(default_factory=TemporalWindowConfig)
    cadence: CadenceConfig = Field(default_factory=CadenceConfig)
    extreme: ExtremeEventConfig = Field(default_factory=ExtremeEventConfig)
    smoothing: SmoothingModelConfig = Field(default_factory=SmoothingModelConfig)
    climatology: ClimatologyConfig = Field(default_factory=ClimatologyConfig)
    fatigue: FatigueConfig = Field(default_factory=FatigueConfig)
    hazard_index: HazardIndexConfig = Field(default_factory=HazardIndexConfig)
    outlier_percentile_low: float = Field(default=1.0, ge=0, le=50)
    outlier_percentile_high: float = Field(default=99.0, ge=50, le=100)
    execution: ExecutionConfig = Field(default_factory=ExecutionConfig)
