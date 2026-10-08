"""Configuration for the Flood Support hazard model."""

from __future__ import annotations

from pydantic import BaseModel, Field


class ValidationConfig(BaseModel):
    """Input range guards before any physics is applied."""

    temp_min_c: float = -60.0
    temp_max_c: float = 60.0
    precip_max_mm: float = 500.0
    rh_min_pct: float = 0.0
    rh_max_pct: float = 100.0
    radiation_max_wm2: float = 1500.0


class PhaseConfig(BaseModel):
    """Precipitation-phase partition (foundation Phase engine).

    ``t_phase_c`` is the wet-bulb temperature at which the liquid
    fraction is 0.5; ``slope`` controls how sharply the partition
    transitions. Defaults match the foundation Phase engine so the flood
    model and the Ice / Wet Snow hazards agree on the same rain/snow
    split for the same day.
    """

    t_phase_c: float = 0.5
    slope: float = Field(default=2.0, gt=0.0)
    default_rh_pct: float = 80.0


class SnowpackConfig(BaseModel):
    """Snowpack bucket + melt energetics."""

    max_melt_rate_mm_day: float = Field(default=15.0, ge=0.0)
    melt_temp_scale_c: float = Field(default=5.0, gt=0.0)
    melt_rad_weight: float = Field(default=0.3, ge=0.0)
    initial_swe_mm: float = Field(default=0.0, ge=0.0)
    swe_reference_mm: float = Field(
        default=25.0, gt=0.0,
        description="SWE at which the snow-on-ground indicator saturates "
                    "to 1 for the rain-on-snow support.",
    )
    default_radiation_wm2: float = 200.0


class RunoffConfig(BaseModel):
    """Runoff generation (foundation Hydrology engine).

    HSG base coefficients follow the NRCS ordering A < B < C < D: sandy
    A soils shed least, clayey D soils shed most.
    """

    hsg_to_base: dict[str, float] = Field(
        default_factory=lambda: {"A": 0.10, "B": 0.25, "C": 0.40, "D": 0.55},
    )
    base_default: float = 0.30
    slope_factor: float = Field(default=0.01, ge=0.0)
    saturation_factor: float = Field(default=0.35, ge=0.0)
    hsg_to_infiltration_mm_day: dict[str, float] = Field(
        default_factory=lambda: {"A": 60.0, "B": 40.0, "C": 25.0, "D": 12.0},
    )
    infiltration_default_mm_day: float = 30.0
    default_awc_mm: float = Field(default=150.0, gt=0.0)
    # Local soil-store recovery, used only when no upstream foundation
    # hydrology frame is supplied. Without these the fallback store would
    # fill monotonically and never dry out, pinning the runoff coefficient
    # at its wet-soil maximum for the rest of the series.
    field_capacity_fraction: float = Field(default=0.65, gt=0.0, le=1.0)
    k_drain: float = Field(default=0.20, ge=0.0, le=1.0)
    default_ra_mj_m2_day: float = Field(default=25.0, gt=0.0)


class AntecedentConfig(BaseModel):
    """Antecedent wetness windows and blend."""

    short_window_days: int = Field(default=3, ge=1)
    medium_window_days: int = Field(default=7, ge=1)
    long_window_days: int = Field(default=30, ge=1)
    persistence_window_days: int = Field(default=14, ge=1)
    saturating_precip_mm: float = Field(
        default=75.0, gt=0.0,
        description="7-day antecedent precipitation at which the "
                    "precipitation half of the wetness index saturates.",
    )
    w_precip: float = 0.5
    w_saturation: float = 0.5


class BurstConfig(BaseModel):
    """Multi-duration storm-burst screening.

    ``window_days`` and ``threshold_mm`` are positionally paired: the
    Nth window is normalized against the Nth threshold. Defaults are
    order-of-magnitude Northeast-US flood-relevant accumulations, not
    calibrated NOAA Atlas 14 depths - see the model notes.
    """

    window_days: list[int] = Field(default_factory=lambda: [1, 3, 7])
    threshold_mm: list[float] = Field(default_factory=lambda: [50.0, 90.0, 140.0])
    peak_window_days: int = Field(default=7, ge=1)

    def model_post_init(self, __context: object) -> None:
        """Enforce the positional pairing of windows and thresholds."""
        if len(self.window_days) != len(self.threshold_mm):
            raise ValueError(
                "window_days and threshold_mm must have the same length",
            )
        if not self.window_days:
            raise ValueError("at least one burst window is required")


class TerrainConfig(BaseModel):
    """Terrain routing parameters (foundation Terrain + Hydrology)."""

    twi_epsilon: float = Field(default=0.01, gt=0.0)
    twi_reference: float = Field(
        default=12.0, gt=0.0,
        description="TWI at which the susceptibility TWI term saturates.",
    )
    slope_reference_deg: float = Field(
        default=15.0, gt=0.0,
        description="Slope at which the gentle-slope term reaches 0.",
    )
    relief_half_range_m: float = Field(default=100.0, gt=0.0)
    default_flow_accumulation: float = Field(default=10.0, gt=0.0)
    default_slope_deg: float = 3.0
    default_elevation_m: float = 50.0
    groundwater_alpha: float = Field(default=0.15, gt=0.0, le=1.0)
    initial_groundwater: float = Field(default=0.0, ge=0.0, le=1.0)


class SusceptibilityConfig(BaseModel):
    """Static inundation-susceptibility weights."""

    w_twi: float = 0.45
    w_relief: float = 0.35
    w_slope: float = 0.20


class FavorabilityConfig(BaseModel):
    """Daily flood-favorability composite weights."""

    w_burst: float = 0.45
    w_antecedent: float = 0.30
    w_susceptibility: float = 0.25


class RainOnSnowConfig(BaseModel):
    """Rain-on-snow infiltration-blocking amplification."""

    max_amplification: float = Field(default=0.35, ge=0.0)


class ChronicConfig(BaseModel):
    """Chronic flood-exposure functional exponent."""

    kappa: float = Field(default=1.5, gt=0.0)


class HazardIndexConfig(BaseModel):
    """Composite flood hazard index weights + sigmoid.

    Two terrain questions were measured against observed outcomes and neither
    changed these weights. Both are recorded here because both would otherwise
    look like obvious improvements left undone.

    **DEM terrain terms do not earn a place.** Scored against NOAA Storm Events
    flood reports over 94 counties and 951 events, blocked by state, with
    terrain measured on the micro-bbox and again on the county footprint. The
    strongest candidate initially read **+0.0103** AUC
    (``elevation x precipitation``) and collapsed to **+0.0008** once
    precipitation was put in the baseline - an interaction term *contains* its
    modulator, and the flood index carries only r = 0.63 of the precipitation
    the label responds to, so the apparent gain was the missing third of it.
    See ``examples/fit_terrain_v2.py``.

    **The measured TWI is now used where one exists.** This was deferred for
    a while on the grounds that switching would silently retune
    :attr:`TerrainConfig.twi_reference`. Measured rather than assumed, on
    6 959 Rhode Island res-8 cells, that worry turns out to be both smaller
    and stranger than it looked:

    ==========================  =======  =========================
    TWI source                  median   where 12.0 sits
    ==========================  =======  =========================
    proxy flow accumulation        5.58   100.0th pct - NEVER saturates
    1-D formula on routed counts   7.17    98.0th pct
    measured raster ln(a/tan b)    8.57    92.4th pct - 7.6 % saturate
    ==========================  =======  =========================

    So the shipped reference needs no retune: on the measured distribution it
    lands at the 92nd percentile, which is a sensible place for a saturating
    term. On the PROXY distribution it was unreachable - the TWI term could
    never express its top value, making it a linear rescaling of a quantity
    that carries no drainage information. ``sources.dem``'s routed D8 flow has
    a rank correlation of **-0.007** with that proxy over 37 762 cells.

    The pipeline therefore prefers a ``twi`` column from the support and falls
    back to deriving one from ``flow_accumulation``. ``sources.dem`` computes
    ln(a/tan b) with ``a`` as specific catchment area - area per unit contour
    width, in metres - which is the defined quantity; the fallback feeds raw
    cell counts to the same formula, dimensionally wrong though monotone in
    them. This is a correctness fix, not a calibration choice.

    **It buys no measured skill, and that is reported rather than hidden.**
    Against observed USGS high-flow exceedance on 31 Rhode Island gauges the
    pooled AUC moves 0.7642 -> 0.7649 and the per-gauge mean 0.7767 -> 0.7768.
    Two reasons, both structural. The term is one of three inside a static
    per-cell susceptibility carrying weight ``w_susceptibility``, so the index
    itself only reorders at Spearman 0.9997. And a static per-cell term cannot
    change a within-gauge ranking at all, while the label is each gauge's own
    95th percentile - so this validation is close to blind to the change by
    construction. Across cells the two TWIs rank at only rho = 0.50, which is
    where the difference actually lives; both divide by tan(slope), and that
    shared slope term is what keeps even that correlation as high as it is.

    ``flow_accumulation`` itself is still the proxy in a mock run, and
    ``use_routed_flow=True`` in ``orchestration.state_runner`` switches the
    column as well for the other terms that read it - flow concentration and
    ponding.

    **Refitting these weights does not help, measured.**
    ``examples/fit_composite_weights.py`` fits them to NOAA Storm Events with
    blocked cross-validation, against the bar that matters: the best SINGLE
    predictor available, counting the shipped index, every baseline and every
    individual component. Scoring a refit against the hand-chosen weights is
    the comfortable comparison and says nothing - a refit almost always wins
    that one.

    Over 951 events on 94 counties, 2012-2020 the result is sharper than the
    old "ties precipitation" summary. The shipped index scores 0.904 by
    state, a refit reaches 0.893 - and the best single predictor is one of the
    index's OWN components: ``burst_intensity`` at **0.911**, with
    ``total_runoff_mm`` at 0.899 by year. Both beat the composite that
    contains them. The composite is diluted by its weaker terms rather than
    beaten by an outside baseline, and the unregularised fit says the same
    thing from the other direction: runoff and burst take ~0.88 of the weight
    between them while ponding goes to exactly 0 and susceptibility to 0.03.
    That is consistent with the terrain work's finding that a static per-cell
    term cannot help a within-unit score.

    Nothing was shipped. Two cautions for anyone re-running it. The fitted
    weights come out close to uniform at the default ridge and that is a
    regularisation artefact, not evidence the terms are equally informative:
    a rare-event log loss is tiny, so the penalty dominates. Unregularised
    they differentiate sharply and the across-fold spread blows up, i.e. they
    are then fitted to the folds. And the verdict is unchanged across three
    orders of magnitude of ridge, which is what makes this a robust null
    rather than an artefact.
    """

    w_runoff: float = 0.25
    w_burst: float = 0.20
    w_antecedent: float = 0.15
    w_susceptibility: float = 0.20
    w_ponding: float = 0.10
    w_groundwater: float = 0.10
    sigmoid_scale: float = Field(default=6.0, gt=0.0)
    sigmoid_center: float = 0.5


class ClimatologyConfig(BaseModel):
    """Monthly climatology + anomaly parameters (local to the hazard)."""

    min_obs_for_std: int = Field(default=2, ge=1)


class ClippingConfig(BaseModel):
    """Output clipping bounds."""

    index_min: float = 0.0
    index_max: float = 1.0


class ExecutionConfig(BaseModel):
    """Panel batching. Affects run time and peak memory, never results.

    Cells sharing a date axis are processed as one ``(n_cells, n_days)``
    panel. Larger panels amortize per-step numpy overhead over more cells,
    but each panel's intermediates have to fit in cache to stay fast, and
    past roughly a thousand cells they no longer do - so throughput peaks
    in the middle rather than at the top. Measured on a year-long axis
    (rows/s, peak RSS), 4000 cells:

    ==========  =========  ========
    block        rows/s     peak
    ==========  =========  ========
    256          599k       1879 MB
    512          640k       1795 MB
    **1024**     **660k**   1851 MB
    2048          650k      2002 MB
    4096          547k      2987 MB
    ==========  =========  ========

    Hence the 1024 default: fastest measured, and 4096 is worse on both
    axes. The optimum is broad - anything in 512-2048 is within a few
    percent - so this is not worth tuning per domain.

    Note what this does *not* bound. Blocking caps the **panel working
    set**, not the run's footprint: the output frame is one row per
    cell-day across all blocks and dominates everything else, so peak RSS
    stays near 1 GB above whatever the panels use and scales with the
    full domain regardless of this setting. A domain large enough to
    worry about (a full state at res-9 is ~23M rows) needs the results
    written out in chunks; turning this knob down will not rescue it.
    """

    max_cells_per_block: int = Field(default=1024, ge=1)


class FloodHazardModelConfig(BaseModel):
    """Top-level Flood Support model configuration."""

    model_version: str = "1.0.0"
    config_version: str = "1.0.0"

    validation: ValidationConfig = Field(default_factory=ValidationConfig)
    phase: PhaseConfig = Field(default_factory=PhaseConfig)
    snowpack: SnowpackConfig = Field(default_factory=SnowpackConfig)
    runoff: RunoffConfig = Field(default_factory=RunoffConfig)
    antecedent: AntecedentConfig = Field(default_factory=AntecedentConfig)
    burst: BurstConfig = Field(default_factory=BurstConfig)
    terrain: TerrainConfig = Field(default_factory=TerrainConfig)
    susceptibility: SusceptibilityConfig = Field(
        default_factory=SusceptibilityConfig,
    )
    favorability: FavorabilityConfig = Field(default_factory=FavorabilityConfig)
    rain_on_snow: RainOnSnowConfig = Field(default_factory=RainOnSnowConfig)
    chronic: ChronicConfig = Field(default_factory=ChronicConfig)
    hazard_index: HazardIndexConfig = Field(default_factory=HazardIndexConfig)
    climatology: ClimatologyConfig = Field(default_factory=ClimatologyConfig)
    clipping: ClippingConfig = Field(default_factory=ClippingConfig)
    execution: ExecutionConfig = Field(default_factory=ExecutionConfig)
