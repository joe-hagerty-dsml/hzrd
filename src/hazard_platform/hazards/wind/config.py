"""Configuration for the wind loading hazard model."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator


class TerrainAdjustmentConfig(BaseModel):
    """Terrain and roughness adjustment parameters (Section 3).

    THE ROUGHNESS FACTOR USED TO BE A GAIN RATHER THAN A CORRECTION, and
    that was the largest error in this hazard. ``f_r = (z_ref/z0)**beta``
    has no reference roughness, so it never fell below 1.273 anywhere in
    the valid range: a dense forest AMPLIFIED the wind, and a cell with
    textbook open-country roughness - the exposure the ASOS and gridMET
    winds are both referenced to - was multiplied by 2.390. Combined with
    ``f_s`` the raw product reached 11.2 and only ``f_e_max`` hid it, which
    means the clip was doing the physics rather than bounding it.

    Measured consequence, before the fix, on 312,360 county-days - the
    ratio of the implied amplified speed to the raw gridMET
    ``gust_estimate``::

        median  1.616
        p99     3.536      <- one day in a hundred amplified over 3.5x
        max     5.989      <- 75.2 m/s from a 31.28 m/s raw gust

    A sixfold exposure correction is not a terrain effect, and the p99 is
    the number that shows it was not a rare edge case either. This is what
    pushed ordinary days past the ASCE design-level reference in
    :class:`NormalisationConfig`, which is where the guard caught it.

    ``beta`` is gone, replaced by ``z0_reference_m`` and
    ``blending_height_m``: see :func:`kernels.roughness_factor` for the
    two-step log-law conversion that replaces the power law.

    WHAT THE FIX CHANGED, MEASURED. On the 50-county footprint (54,201
    county-days, 43 synoptic and 493 convective event-days, identical
    before and after):

      - The hazard index's AUC is UNCHANGED to six decimals: -0.000001 on
        synoptic, -0.000001 on convective. The reason is geometric rather
        than reassuring - across 50 flat Oklahoma and Kansas counties the
        exposure factor is nearly uniform, so correcting it is nearly a
        global rescale, and AUC is invariant under any monotone transform.
        Expect this fix to MOVE the ranking where terrain actually varies -
        mountains, coastlines - and to do nothing on a plain.
      - The design reference in :class:`NormalisationConfig` stopped
        binding entirely: five warnings became zero. Before the fix it was
        exceeded on 0.478 % to 15.264 % of a panel's county-days with a
        maximum of 4468 Pa. A 50 m/s design gust should be a rare extreme,
        not an ordinary Tuesday, and now it is.
      - ``exceedance_count_7d`` went DEGENERATE on daily input: identically
        zero over all 54,201 rows for both the ASOS-daily and gridMET-daily
        arms, so the validation harness now returns NaN for it rather than
        a score - the "refuse to score a predictor that does not vary"
        guard firing correctly. The hourly arm fires on 170 rows. This
        costs the hazard nothing because the term carries weight 0.0, but
        it says plainly that the term's 0.6338 AUC was earned on inflated
        speeds: the 25 m/s threshold used to be reached by an ORDINARY
        6 m/s wind once a 2.75x gain was applied to it.

    AND IT EXPOSED A LARGER DEFECT, NOW ALSO FIXED. The adjusted gust was
    maxing at 24.70 m/s where the RAW observed gust reached 38.58 - the
    output smaller than its own input - because the 99th-percentile
    outlier clip in pipeline Section 2 flattened the windiest ~542 rows of
    54,201 into one tied value, 13x the 43 synoptic event-days. See
    ``outlier_percentile_low`` / ``_high`` below: it is off by default now,
    and the reason it had to go is that it made a day's value depend on
    weather that came AFTER it.

    WHERE THE AMPLIFICATION FIX SHOWED UP, AND WHY - CORRECTED. On the
    312,360-county-day storm-events footprint (637 wind event-days,
    identical before and after) the wind index gained AUC 0.9083 -> 0.9146
    and average precision 0.0477 -> 0.0559, with NO other hazard's score
    moving by so much as 1e-9. On the 50-county Oklahoma/Kansas footprint
    the same fix moved AUC by -0.000001.

    An earlier version of this note attributed that difference to TERRAIN
    VARIATION - the ranking moving where terrain varies and not on a
    plain. Checked afterwards, the evidence does not support it. The
    per-county median amplification on the storm-events footprint runs
    min 0.841, p25 0.843, median 0.844, p75 0.850, max 1.355: three
    quarters of those counties sit within one per cent of each other, so
    for the bulk of them the correction was a near-global rescale too -
    the same thing AUC cannot see in Oklahoma.

    The mechanism that IS evidenced is the normalisation cap. Before the
    fix 773 of 312,360 rows sat at or above the design reference and were
    clipped to 1.0, tying the windiest rows together; after it, zero. On
    the Oklahoma footprint only 0.012-0.195 % of rows were binding, so
    there were almost no ties to release and almost nothing to gain. That
    also explains the shape of the clip fix below, which moved average
    precision seven times more than AUC: BOTH of these fixes earn their
    gain by untying the top of the ranking, and the size of the gain
    tracks how many rows were tied there rather than how varied the
    terrain is.

    TWO SIBLINGS OF THAT DEFECT ARE STILL OPEN, both the same shape - an
    amplification applied unconditionally where the sign depends on
    something the model is not looking at. They are left alone here so
    this change stays attributable, and because each needs an input the
    pipeline does not currently pass:

    1. ``f_s`` takes the slope MAGNITUDE and nothing else, so a valley
       floor is amplified exactly like a ridge crest. ASCE 7's topographic
       factor applies at crests and escarpments; a lee slope sees reduced
       wind, not increased. The fix needs topographic POSITION, which the
       terrain foundation already computes as TPI. Bounded at ``f_s_max``,
       and about 1.26 at a 30 degree slope, so it is a smaller error than
       the roughness one was - but it has the same wrong sign in half the
       terrain it touches.
    2. ``f_c`` (see :class:`CoastalAmplificationConfig`) takes marine
       exposure and nothing else, so it amplifies a coastal cell
       regardless of WIND DIRECTION. An offshore wind there has a land
       fetch and should not be amplified at all. Reaches 1.3 at the
       shoreline. The direction is available - the pipeline already
       carries it for the vector decomposition - so this one is a wiring
       question rather than a missing input.
    """

    z_ref_m: float = Field(default=10.0, gt=0, description="Reference height in meters")

    #: Roughness the incoming wind is referenced TO, metres. 0.03 m is open
    #: country - the WMO standard exposure for a surface anemometer and
    #: ASCE 7's Exposure C. Both the ASOS observations and the gridMET
    #: field represent that exposure, so the factor is 1.0 for a cell that
    #: matches it and the correction only acts on the DIFFERENCE.
    z0_reference_m: float = Field(default=0.03, gt=0)

    #: Height, metres, at which the flow is taken to have forgotten the
    #: surface, so the two sites can be matched there. 60 m is the standard
    #: choice in ESDU 82026 and WAsP. Must exceed ``z_ref_m``.
    blending_height_m: float = Field(default=60.0, gt=0)

    gamma: float = Field(default=0.5, gt=0, description="Slope amplification coefficient")
    z0_min: float = Field(default=0.0001, gt=0)
    z0_max: float = Field(default=2.0, gt=0)
    f_s_max: float = Field(default=2.0, description="Max slope factor")

    #: Shelter credit floor for the slope factor. Was implicitly 1.0, which
    #: forbade any sheltering - so a hollow could only ever be as windy as
    #: flat ground, never less. 0.8 admits a modest credit, deliberately
    #: small because shelter is direction- and scale-dependent and only
    #: the topographic POSITION is modelled. A design code would refuse
    #: the credit entirely (ignoring shelter is the conservative error);
    #: this model is ranked against observed damage, where asserting a
    #: hollow is as windy as a crest throws away real discrimination.
    f_s_min: float = Field(default=0.8, gt=0, le=1.0)

    #: Which TPI radius gates the speed-up. ASCE 7's topographic factor is
    #: driven by a hill of horizontal extent Lh - hundreds of metres for
    #: the 20 m-scale hills that qualify - so 500 m is the matching scale.
    #: ``tpi_30m`` finds the ditch beside a road and ``tpi_2000m`` the
    #: whole range the hill belongs to; neither is the feature the flow
    #: accelerates over.
    tpi_column: str = Field(default="tpi_500m")

    #: Prominence, metres, at which the position weighting saturates. See
    #: :func:`kernels.topographic_position_weight` - 20 m is where ASCE 7's
    #: hill-height thresholds (4.5-18 m) and the measured 95th percentile
    #: of |tpi_500m| over 333 real cells (20.86 m) agree.
    tpi_reference_m: float = Field(default=20.0, gt=0)

    f_e_min: float = Field(default=0.5, description="Min exposure factor")

    #: 2.0, not the 3.0 it was. With the roughness factor corrected, f_r
    #: spans [0.619, 1.132] and f_s reaches 1.785 at a vertical slope, so
    #: the product cannot exceed 2.021 - the bound now sits just above what
    #: the physics can produce instead of three times the median. For
    #: reference ASCE 7's topographic speed-up, 1 + K1*K2*K3, maxes near
    #: 1.7 at a crest.
    #:
    #: A bound that BINDS is a signal, not a safety net: if this clips, the
    #: inputs are wrong, because nothing in the chain can legitimately
    #: reach it.
    f_e_max: float = Field(default=2.0, description="Max exposure factor")


class CoastalAmplificationConfig(BaseModel):
    """Coastal amplification parameters (Section 4).

    GATED ON WIND DIRECTION SINCE 2026-10-22. The amplification exists
    because an unobstructed sea fetch has no roughness to slow the flow -
    a statement about where the air came FROM. Applied without a direction
    term it gave an OFFSHORE gale, air that had crossed tens of kilometres
    of land, the same 1.3x marine bonus as an onshore one. That is the same
    shape of defect as the roughness factor in
    :class:`TerrainAdjustmentConfig`: an amplification applied
    unconditionally where the sign depends on something the model was not
    looking at.

    The alignment SCALES the bonus and never gates the wind: at zero
    alignment ``f_c`` is 1.0, not 0. An offshore gale is still a gale.
    Hard-zeroing a wind on a direction test is what destroyed the tropical
    cyclone surge term, which zeroed 36 % of its days.
    """

    alpha: float = Field(default=0.3, gt=0, description="Coastal amplification coefficient")

    #: Narrows the acceptance lobe of the onshore test. 1.0 is a plain
    #: cosine - a half-plane weighting, maximal cross-shore tolerance -
    #: which is the conservative choice for a FETCH effect: unlike salt
    #: aerosol, which salt_spray concentrates with an exponent above 1,
    #: boundary-layer flow over water is slowed over a broad upwind
    #: sector rather than a narrow beam. Raise it only with evidence.
    onshore_exponent: float = Field(default=1.0, gt=0)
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
    #: OFF BY DEFAULT (0 / 100 makes :func:`kernels.clip_outliers` a no-op,
    #: because the bounds become the series minimum and maximum). It used
    #: to be 1 / 99, and that was wrong for three separate reasons.
    #:
    #: 1. IT MADE THE HAZARD TIME-WINDOW DEPENDENT, which is the decisive
    #:    one and needs no reference to any score. The clip is per series,
    #:    so a cell's bound is its OWN 99th percentile. Scoring the same
    #:    300 days with and without a later storm in the record changed 7
    #:    of them, by up to 10.14 Pa: a January value moved because of
    #:    December weather. That is the same comparability violation as
    #:    per-run min-max normalisation - see
    #:    :class:`NormalisationConfig` - only in time rather than space,
    #:    and it is asserted against in
    #:    ``test_wind_cadence.py::TestTheClipDoesNotLookAhead``.
    #: 2. IT TIED THE TOP OF THE RANKING, WHERE THE LABEL LIVES. On the
    #:    54,201-county-day footprint the clip flattened the windiest ~542
    #:    rows into one value - 13x the 43 synoptic event-days. The
    #:    adjusted gust maxed at 24.70 m/s while the raw observed gust
    #:    reached 38.58, i.e. the output was smaller than its own input.
    #: 3. ITS APPARENT BENEFIT WAS AN ARTEFACT. With the clip, the synoptic
    #:    ``asos_hourly`` index scored AP 0.0320 against the raw gust's
    #:    0.0212 - the index beating the measurement it is derived from,
    #:    which is the same information-leak signature that exposed the
    #:    min-max normalisation. Removing the clip drops it to exactly
    #:    0.0212, the honest value.
    #:
    #: Measured on the better-powered convective arm (493 event-days),
    #: removing it GAINS average precision outright: ``asos_daily``
    #: 0.0389 -> 0.0511 and ``asos_hourly`` 0.0401 -> 0.0511, both landing
    #: exactly on raw ASOS peak gust. The clip was the only thing making
    #: the index worse than its own input.
    #:
    #: And on the 312,360-county-day storm-events footprint (637 wind
    #: event-days), removing it moved the index AUC 0.9146 -> 0.9163 but
    #: average precision 0.0559 -> 0.0683 - SEVEN TIMES the gain in AP
    #: than in AUC. That ratio is the point: average precision is
    #: dominated by the top of the ranking, which is exactly what a
    #: percentile clip ties, while AUC averages over every threshold pair
    #: and barely registers it. No other hazard's score moved.
    #:
    #: Cumulative effect of the wind work on that footprint, index against
    #: the ``wind_speed_max`` baseline's 0.9303 / 0.0782::
    #:
    #:                                        AUC       AP
    #:     fixed-reference normalisation   0.9083   0.0477
    #:     + corrected roughness factor    0.9146   0.0559
    #:     + percentile clip off           0.9163   0.0683
    #:     + measured terrain and coast    0.9261   0.0653
    #:     + measured z0 from land cover   0.9303   0.0806
    #:
    #: THE INDEX HAS DRAWN LEVEL WITH ITS BASELINE. NOT BEATEN IT. The
    #: final numbers read index 0.930323 / 0.080599 against baseline
    #: 0.930329 / 0.078187 - an AUC dead heat to six decimals and an AP
    #: lead of +0.0024 - and a paired cluster bootstrap says that lead is
    #: UNRESOLVED on all eight combinations tried (both rivals, clustered
    #: by county and by state, on AUC and on average precision). By county
    #: the AP interval is [-0.0155, +0.0268]: a half-width NINE TIMES the
    #: observed difference, with the model ahead in 67 % of resamples
    #: rather than 95 %.
    #:
    #: ``clusters_needed`` puts the sample required to resolve a gap that
    #: size at 13,063 counties - 138x the 95 here, and more than the
    #: roughly 3,100 counties the United States contains. So this is not
    #: a difference awaiting more data; on this design it is unresolvable,
    #: and chasing it further is not worth anyone's time.
    #:
    #: What IS large relative to the noise: the index's own movement.
    #: Average precision went 0.0477 -> 0.0806, a gain of +0.033 against a
    #: bootstrap half-width of 0.021, so the improvement sits above the
    #: scale at which this sample can see anything while the residual gap
    #: sits nine times below it. The composite stopped being held back by
    #: defects in its own exposure chain; it did not become better than
    #: reading the wind.
    #:
    #: What still catches bad data: :func:`kernels.validate_wind_speed`'s
    #: physical ceiling, which is cadence- and record-independent, and
    #: :func:`sources.asos.quality_control` at the reader. The percentile
    #: clip was never the instrument check - ``_outlier_percentiles`` says
    #: so explicitly - which is exactly why it should not have been
    #: destroying real extremes.
    #:
    #: The cadence rescaling in ``_outlier_percentiles`` is kept and still
    #: correct for anyone who sets these deliberately; it is simply not on
    #: by default.
    outlier_percentile_low: float = Field(default=0.0, ge=0, le=50)
    outlier_percentile_high: float = Field(default=100.0, ge=50, le=100)
    execution: ExecutionConfig = Field(default_factory=ExecutionConfig)
