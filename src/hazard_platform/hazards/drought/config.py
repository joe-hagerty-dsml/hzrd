"""Configuration for the Drought hazard model."""

from __future__ import annotations

from pydantic import BaseModel, Field


class ValidationConfig(BaseModel):
    """Input range guards before any physics is applied."""

    temp_min_c: float = -60.0
    temp_max_c: float = 60.0
    precip_max_mm: float = 500.0
    radiation_max_wm2: float = 1500.0
    rh_min_pct: float = 0.0
    rh_max_pct: float = 100.0


class ETConfig(BaseModel):
    """Reference-ET parameters consumed by foundation Hargreaves.

    The hazard does not override the foundation kernel's hardcoded
    Hargreaves coefficient (0.0023) or exponent (0.5). The only knob is
    the default ``ra_mj_m2_day`` used when no extraterrestrial-radiation
    column is present in the support frame.
    """

    default_ra_mj_m2_day: float = 25.0


class CWDConfig(BaseModel):
    """Climatic Water Deficit window aggregation."""

    short_window_days: int = 30
    medium_window_days: int = 90
    long_window_days: int = 180
    annual_window_days: int = 365


class SPEIConfig(BaseModel):
    """SPEI-style standardized P-PET anomaly windows.

    SPEI is z-score of the windowed deficit (``D_k = sum(P - PET, k)``)
    against a per-cell, per-calendar-month climatology computed from the
    input series itself. ``min_obs_for_std`` matches the convention in
    the other hazards' local climatology blocks.
    """

    short_window_days: int = 90
    long_window_days: int = 365
    min_obs_for_std: int = 2


class PersistenceConfig(BaseModel):
    """Soil-dryness persistence window."""

    window_days: int = 30


class ShrinkSwellConfig(BaseModel):
    """Clay shrink-swell static susceptibility thresholds."""

    clay_threshold: float = 0.18
    clay_scale: float = 0.45


class DesiccationConfig(BaseModel):
    """Weights of the desiccation-favorability composite (Section 7)."""

    w_cwd: float = 0.45
    w_dryness: float = 0.35
    w_precip_deficit: float = 0.20


class ChronicConfig(BaseModel):
    """Chronic drought functional exponent."""

    kappa: float = Field(default=1.5, gt=0.0)


class HazardIndexConfig(BaseModel):
    """Composite drought hazard index weights + sigmoid.

    **These weights are FITTED, not chosen.** They were optimised against
    observed D2+ drought onset in the US Drought Monitor over 50 counties in 10
    states, 2012-2020, 19,447 eligible county-weeks and 169 onsets, by
    minimising log loss over the simplex with the model's own functional form.
    See ``examples/fit_drought_weights.py``.

    Out-of-fold AUC against the previous hand-chosen values, scored within each
    held-out fold:

        by year    0.753 +- 0.101  ->  0.776 +- 0.082
        by state   0.797 +- 0.092  ->  0.828 +- 0.090

    The weights are stable across folds - every one moves by less than 0.09
    across the whole set, with standard deviations of 0.005 to 0.025 - which is
    the test that matters. A weight that swung between folds would be fitted to
    those folds rather than to the physics and should not ship whatever the mean
    AUC said.

    The substantive change is that **SPEI carries roughly double the weight it
    was given by hand** (0.385 against 0.20), at the expense of the medium-window
    CWD term (0.189 against 0.25). That is the direction the standard drought
    literature would predict, which is reassurance rather than evidence.

    ``sigmoid_scale`` and ``sigmoid_center`` are deliberately LEFT at their
    original values. They are a monotone transform of the weighted sum, so they
    cannot change any ranking and the fit cannot learn them from a
    discrimination objective; they would only matter for calibrated
    probabilities, which this index cannot produce while its terms are
    normalized against the domain rather than a fixed climatology.

    The feature set: tested, and left alone
    ---------------------------------------

    ``fit_drought_weights.py`` noted that changing *which* terms the composite
    uses had more headroom than re-weighting the ones it has, and did not
    attempt it. It has since been attempted, for the one class of new term the
    platform gained a reader for: the DEM terrain parameters measured by
    ``sources.dem``. See ``examples/fit_terrain_v2.py``.

    **No terrain term earned a place.** Measured against the same USDM onset
    label, blocked by state, over 50 counties and 169 onsets:

    ====================================  =========  =========
    footprint terrain measured on          best gain  floor
    ====================================  =========  =========
    0.1 deg micro-bbox (met-matched)        +0.0042    +0.0050
    county area (label-matched)             +0.0051    +0.0141
    ====================================  =========  =========

    The best candidates were relief and heterogeneity terms -
    ``slope_frac_gt_20``, ``vrm``, ``elevation_range_m`` and the between-cell
    spread of elevation - which is physically coherent, since a county with
    relief has more well-drained ground that dries first than a uniform plain
    does. They are simply too small: the baseline's fold standard error is
    0.0282, so a +0.005 gain is a fifth of the uncertainty on the number it
    improves.

    Two things are worth recording about *why*, because both would otherwise
    invite a retry:

    **The footprint was not the problem.** The label-matched footprint measures
    2.23x more within-county relief than the micro box (98.9 m of elevation
    spread against 44.3 m, over 23.5x more cells), so it genuinely measures
    more of what the near-miss candidates were made of. It changed the
    candidate ranking and not the verdict.

    **County aggregation is the problem.** Per H3 res-9 cell, hillslope
    position, direction and routed flow each carry over 99 % of their variance
    independently of elevation and slope. Averaged over a county they do not:
    ``heat_load_index`` comes out 97.9 % explained by centroid latitude, because
    McCune & Keon's index is a function of slope, folded aspect AND latitude and
    averaging over thousands of cells averages the first two away. The limit
    here is the resolution of the available label, not the terrain.

    Tested at **cell** scale too, on the 333 stream-gauge cells that are the
    only cell-scale outcome in this platform - against basin response lag and
    response magnitude rather than against the label directly, since a static
    per-cell term cannot change a within-gauge ranking at all. Every
    within-state correlation came out at or below 0.17, with signs as often
    against the pre-registered expectation as for it. See
    ``examples/analyse_gauge_terrain.py``.
    """

    #: Fitted 2026-09-29; see the class docstring for provenance and the
    #: out-of-fold gain. The five sum to 1.0 as fitted, and the kernel
    #: renormalizes regardless.
    w_cwd_medium: float = 0.189
    w_spei_long: float = 0.385
    w_dryness_persistence: float = 0.149
    w_chronic: float = 0.128
    w_shrink_swell: float = 0.150
    sigmoid_scale: float = Field(default=6.0, gt=0.0)
    sigmoid_center: float = 0.5


class ClimatologyConfig(BaseModel):
    """Monthly climatology + anomaly parameters (local to the hazard)."""

    min_obs_for_std: int = Field(default=2, ge=1)


class ClippingConfig(BaseModel):
    """Output clipping bounds."""

    spei_min: float = -5.0
    spei_max: float = 5.0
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


class DroughtHazardModelConfig(BaseModel):
    """Top-level Drought model configuration."""

    model_version: str = "1.0.0"
    config_version: str = "1.0.0"

    validation: ValidationConfig = Field(default_factory=ValidationConfig)
    et: ETConfig = Field(default_factory=ETConfig)
    cwd: CWDConfig = Field(default_factory=CWDConfig)
    spei: SPEIConfig = Field(default_factory=SPEIConfig)
    persistence: PersistenceConfig = Field(default_factory=PersistenceConfig)
    shrink_swell: ShrinkSwellConfig = Field(default_factory=ShrinkSwellConfig)
    desiccation: DesiccationConfig = Field(default_factory=DesiccationConfig)
    chronic: ChronicConfig = Field(default_factory=ChronicConfig)
    hazard_index: HazardIndexConfig = Field(default_factory=HazardIndexConfig)
    climatology: ClimatologyConfig = Field(default_factory=ClimatologyConfig)
    clipping: ClippingConfig = Field(default_factory=ClippingConfig)
    execution: ExecutionConfig = Field(default_factory=ExecutionConfig)
