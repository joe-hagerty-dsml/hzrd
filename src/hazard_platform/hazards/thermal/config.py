"""Configuration for the thermal stress hazard model."""

from __future__ import annotations

from pydantic import BaseModel, Field


class ValidationConfig(BaseModel):
    """Input data quality bounds."""

    temp_min_c: float = Field(default=-60.0)
    temp_max_c: float = Field(default=60.0)
    radiation_max_wm2: float = Field(default=500.0, gt=0)
    precip_max_mm: float = Field(default=500.0, gt=0)


class DegreeDayConfig(BaseModel):
    """Heating/cooling degree day parameters (Section 4)."""

    base_heat_c: float = Field(default=18.3, description="HDD base (65F)")
    base_cool_c: float = Field(default=18.3, description="CDD base (65F)")


class ThresholdConfig(BaseModel):
    """Hot/cold threshold parameters (Section 5)."""

    hot_day_c: float = Field(default=32.2, description="Hot day Tmax (90F)")
    extreme_hot_c: float = Field(default=37.8, description="Extreme heat Tmax (100F)")
    freeze_c: float = Field(default=0.0, description="Freeze Tmin (32F)")
    hard_freeze_c: float = Field(default=-6.7, description="Hard freeze Tmin (20F)")


class SolarLoadingConfig(BaseModel):
    """Solar thermal loading parameters (Section 6)."""

    w_rad: float = Field(default=0.50, ge=0, le=1.0)
    w_temp: float = Field(default=0.35, ge=0, le=1.0)
    w_vpd: float = Field(default=0.15, ge=0, le=1.0)


class ThermalCycleConfig(BaseModel):
    """Thermal cycle parameters (Section 7)."""

    kappa: float = Field(default=1.3, gt=0, description="Cycle emphasis exponent")
    freeze_thaw_threshold_c: float = Field(default=0.0)


class BaselineFavorabilityConfig(BaseModel):
    """Baseline thermal favorability weights (Section 8)."""

    b1_tmean: float = Field(default=0.25)
    b2_diurnal: float = Field(default=0.20)
    b3_solar: float = Field(default=0.20)
    b4_cdd: float = Field(default=0.20)
    b5_hdd: float = Field(default=0.15)


class TemporalConfig(BaseModel):
    """Temporal operator parameters (Section 9)."""

    rolling_windows_days: list[int] = Field(
        default_factory=lambda: [7, 30, 90, 365],
    )


class ClimatologyConfig(BaseModel):
    """Climatology parameters (Section 10)."""

    percentiles: list[int] = Field(
        default_factory=lambda: [50, 75, 90, 95, 99],
    )


class ChronicConfig(BaseModel):
    """Chronic thermal fatigue parameters (Section 12)."""

    kappa_baseline: float = Field(default=1.5, gt=0, description="Baseline fatigue exponent")
    kappa_cycle: float = Field(default=1.3, gt=0, description="Cycle fatigue exponent")


class HazardIndexConfig(BaseModel):
    """Hazard index component weights (Section 13)."""

    #: SPLIT ARM WEIGHTS. Heat and cold are opposite hazards: measured
    #: against NOAA Storm Events, ``mean_temperature`` scores 0.9783 on
    #: Excessive Heat and 0.0584 on Extreme Cold - the same column is a
    #: near-perfect predictor of one and a near-perfect ANTI-predictor of
    #: the other. A single scalar index must therefore rank both the
    #: hottest and the coldest days at its top, which is impossible, and
    #: the combined index below loses to BOTH specialised baselines: 0.886
    #: against ``temperature_max_c``'s 0.976, and 0.847 against
    #: ``-temperature_min_c``'s 0.947.
    #:
    #: MEASURED END TO END through the pipeline, which is the number that
    #: counts - 95 counties, 2012-2020, 118 heat and 108 cold events:
    #:
    #: ======  =========  =========  ========  ========  ========
    #: arm     arm AUC    base AUC   arm AP    base AP   combined
    #: ======  =========  =========  ========  ========  ========
    #: heat    0.959      0.976      **0.0242**  0.0150  0.886
    #: cold    0.936      0.947      **0.0561**  0.0217  0.847
    #: ======  =========  =========  ========  ========  ========
    #:
    #: So the split is worth **+0.073 and +0.089 of AUC over the combined
    #: index**, which was the point. Against the specialised baselines the
    #: arms are BEHIND on AUC by 0.017 and 0.011 and substantially AHEAD on
    #: average precision - by 61 % and 158 %. At a base rate near 0.0003,
    #: AP is the metric an alerting threshold cares about and AUC averages
    #: away; ice shows the same split verdict. Neither arm beats its
    #: baseline outright, and that is stated rather than rounded.
    #:
    #: A PROTOTYPE PREDICTED +0.0131 FOR HEAT AND WAS WRONG. It scored
    #: min-max of the county-MEAN temperature at 0.9783; the shipped arm
    #: reaches 0.9591, because the pipeline normalises and squashes PER
    #: CELL and the harness then averages to county-days -
    #: ``mean(sigmoid(x)) != sigmoid(mean(x))``. The same trap that
    #: invalidated a subset harness earlier the same day, fallen into
    #: again: a prototype on aggregated gold is a different model, and only
    #: a pipeline re-run settles it.
    #:
    #: WHERE THE REMAINING 0.017 PROBABLY SITS, measured but not yet
    #: pursued: ``sigmoid_scale`` 6.0 maps the top tenth of the input range
    #: into 0.036 of output (sigmoid(2.4)=0.917 to sigmoid(3)=0.953), so
    #: the hottest days are compressed almost flat and their ordering does
    #: not survive the cell average. A gentler scale would preserve it. The
    #: sigmoid's job is bounding, not compression, and that is the next
    #: thing to test.
    #:
    #: The selection chose the temperature term ALONE in every fold for
    #: both arms, so the other six terms earn nothing here and carry zero
    #: weight. They remain emitted as gold: diurnal range, solar loading
    #: and the 30-day counts are real descriptions of the thermal regime.
    #:
    #: THE COLD MAGNITUDE IS NOW NWS WIND CHILL, shipped after being
    #: measured both ways on one footprint. The pipeline reads wind for the
    #: first time to compute it; the label is "Extreme Cold/Wind Chill" and
    #: the arm had been scored on a quantity ignoring the wind half of its
    #: own name. Wind chill improves the arm on every statistic - AUC
    #: 0.874 -> 0.892, average precision 0.0422 -> 0.0550, by-state 0.939
    #: -> 0.943 - and gives it the BEST average precision of all six
    #: predictors scored.
    #:
    #: It does not change the verdict. On the blocked statistic the arm
    #: reaches 0.943 against the 0.954 of the wind chill it is built from,
    #: so thermal stays T0 and this is the sixth composite here to lose to
    #: its own best single input. See ``kernels.thermal_cold_index_score``.
    #:
    #: STILL OPEN: the only cold term besides the magnitude is a THIRTY-DAY
    #: freeze count, far too slow for a daily event label, so there is
    #: still no same-day cold term other than the magnitude itself. And
    #: both arms min-max over the run, the comparability defect fixed for
    #: seven other hazards and still live here.
    h1_heat_magnitude: float = Field(default=1.00)
    h2_solar: float = Field(default=0.0)
    h3_hot_days: float = Field(default=0.0)
    h4_cumulative: float = Field(default=0.0)
    k1_cold_magnitude: float = Field(default=1.00)
    k2_freeze_days: float = Field(default=0.0)

    c1_tmean: float = Field(default=0.15, description="Mean temperature weight")
    c2_diurnal: float = Field(default=0.10, description="Diurnal range weight")
    c3_solar: float = Field(default=0.10, description="Solar loading weight")
    c4_hot: float = Field(default=0.15, description="Hot day count weight")
    c5_freeze: float = Field(default=0.15, description="Freeze day count weight")
    c6_cumulative: float = Field(default=0.15, description="Cumulative exposure weight")
    c7_chronic: float = Field(default=0.10, description="Chronic fatigue weight")
    c8_anomaly: float = Field(default=0.10, description="Anomaly weight")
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


class ThermalHazardModelConfig(BaseModel):
    """Complete thermal stress hazard model configuration."""

    model_version: str = "1.0.0"
    validation: ValidationConfig = Field(default_factory=ValidationConfig)
    degree_day: DegreeDayConfig = Field(default_factory=DegreeDayConfig)
    threshold: ThresholdConfig = Field(default_factory=ThresholdConfig)
    solar: SolarLoadingConfig = Field(default_factory=SolarLoadingConfig)
    thermal_cycle: ThermalCycleConfig = Field(default_factory=ThermalCycleConfig)
    baseline: BaselineFavorabilityConfig = Field(default_factory=BaselineFavorabilityConfig)
    temporal: TemporalConfig = Field(default_factory=TemporalConfig)
    climatology: ClimatologyConfig = Field(default_factory=ClimatologyConfig)
    chronic: ChronicConfig = Field(default_factory=ChronicConfig)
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
