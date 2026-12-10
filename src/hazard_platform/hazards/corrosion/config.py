"""Configuration for the atmospheric corrosion hazard model."""

from __future__ import annotations

from pydantic import BaseModel, Field


class Iso9223Config(BaseModel):
    """ISO 9223:2012 dose-response for an absolute corrosion RATE.

    Distinct from the dimensionless loadings that feed the composite index. The
    standard's inputs are ANNUAL AVERAGES and its output is a FIRST-YEAR rate,
    so the window below is a year by definition - evaluating the function on a
    single day's humidity would return "the annual rate implied if today lasted
    a year", which is not a daily increment and is comparable to nothing.
    """

    #: Averaging window in days. 365 because the standard says so, not as a
    #: tunable smoothing choice.
    annual_window_days: int = Field(default=365, ge=28)
    #: Partial windows are used during spin-up so the rate ramps in rather than
    #: appearing as a step on day 365.
    enabled: bool = True


class ValidationConfig(BaseModel):
    """Data quality bounds for corrosion model inputs."""

    deposition_max_mg_m2_day: float = Field(default=500.0, gt=0)
    concentration_max_mg_l: float = Field(default=100.0, gt=0)
    humidity_min_pct: float = Field(default=0.0, ge=0)
    humidity_max_pct: float = Field(default=100.0, le=100)
    temp_min_c: float = Field(default=-60.0)
    temp_max_c: float = Field(default=60.0)
    precip_max_mm: float = Field(default=500.0, gt=0)


class TOWConfig(BaseModel):
    """Time-of-wetness estimation parameters."""

    rh_wet_threshold_pct: float = Field(default=80.0, ge=0, le=100)
    rh_dry_threshold_pct: float = Field(default=60.0, ge=0, le=100)
    precip_wet_threshold_mm: float = Field(default=0.5, ge=0)
    frozen_penalty: float = Field(default=0.5, ge=0, le=1.0)
    humidity_weight: float = Field(default=0.60, ge=0, le=1.0)
    dew_boost: float = Field(default=0.15, ge=0, le=1.0)
    max_precip_contribution: float = Field(default=0.30, ge=0, le=1.0)
    rolling_windows_days: list[int] = Field(
        default_factory=lambda: [7, 30, 90],
    )


class ChlorideConfig(BaseModel):
    """Chloride loading parameters."""

    w_dry: float = Field(default=0.35, ge=0, le=1.0)
    w_wet: float = Field(default=0.30, ge=0, le=1.0)
    w_total: float = Field(default=0.10, ge=0, le=1.0)
    w_conc: float = Field(default=0.25, ge=0, le=1.0)


class SulfurConfig(BaseModel):
    """Sulfur loading parameters."""

    w_dry: float = Field(default=0.60, ge=0, le=1.0)
    w_wet: float = Field(default=0.40, ge=0, le=1.0)


class MarineConfig(BaseModel):
    """Marine enhancement parameters."""

    alpha: float = Field(default=0.50, ge=0, le=5.0)


class WetDryConfig(BaseModel):
    """Wet-dry cycling parameters."""

    cycle_window_days: int = Field(default=30, ge=1)


class TemperatureConfig(BaseModel):
    """Temperature modulation parameters."""

    gamma: float = Field(default=0.03, ge=0)
    t_ref_c: float = Field(default=25.0)
    t_floor_c: float = Field(default=-10.0)
    t_ceiling_c: float = Field(default=45.0)


class CumulativeConfig(BaseModel):
    """Cumulative corrosive exposure parameters."""

    windows_days: list[int] = Field(
        default_factory=lambda: [30, 90, 365],
    )


class ChronicConfig(BaseModel):
    """Chronic corrosion functional parameters."""

    kappa: float = Field(default=1.5, gt=0)


class ClimatologyConfig(BaseModel):
    """Climatology parameters."""

    baseline_years: int = Field(default=30, ge=1)
    percentiles: list[int] = Field(
        default_factory=lambda: [50, 75, 90, 95, 99],
    )


class HazardIndexConfig(BaseModel):
    """Hazard index component weights (Section 14)."""

    #: UNCHANGED when chronic and anomaly were zeroed. The index now
    #: divides by the weight TOTAL - added in the same change, so it
    #: matches its siblings - which means removing a term renormalises
    #: the rest proportionally and preserves the declared balance. An
    #: earlier version bumped this to 0.45 to absorb the freed weight,
    #: which was gratuitous hand-weighting.
    c1_tow: float = Field(default=0.25, description="TOW weight")
    c2_chloride: float = Field(default=0.20, description="Chloride loading weight")
    c3_sulfur: float = Field(default=0.10, description="Sulfur loading weight")
    c4_wet_dry: float = Field(default=0.10, description="Wet-dry cycling weight")
    c5_cumulative: float = Field(default=0.15, description="Cumulative exposure weight")
    #: ZEROED, structurally: ``chronic_corrosion_functional`` is an
    #: unbounded running cumsum, monotone in the length of the record, with
    #: no fixed reference to divide by. Min-max hid that by rescaling it
    #: per run.
    c6_chronic: float = Field(default=0.0, description="Chronic functional weight")
    #: ZEROED: an anomaly is a value minus its own climatology, so a
    #: permanently severe cell scores zero while a mild cell having a
    #: less-mild day scores positive - against an absolute-severity index.
    c7_anomaly: float = Field(default=0.0, description="Anomaly weight")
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


class CorrosionHazardModelConfig(BaseModel):
    """Complete atmospheric corrosion hazard model configuration."""

    model_version: str = "1.0.0"
    validation: ValidationConfig = Field(default_factory=ValidationConfig)
    tow: TOWConfig = Field(default_factory=TOWConfig)
    chloride: ChlorideConfig = Field(default_factory=ChlorideConfig)
    sulfur: SulfurConfig = Field(default_factory=SulfurConfig)
    iso9223: Iso9223Config = Field(default_factory=Iso9223Config)
    marine: MarineConfig = Field(default_factory=MarineConfig)
    wet_dry: WetDryConfig = Field(default_factory=WetDryConfig)
    temperature: TemperatureConfig = Field(default_factory=TemperatureConfig)
    cumulative: CumulativeConfig = Field(default_factory=CumulativeConfig)
    chronic: ChronicConfig = Field(default_factory=ChronicConfig)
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
