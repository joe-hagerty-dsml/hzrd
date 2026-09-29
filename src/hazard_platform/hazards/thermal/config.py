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
    outlier_percentile_low: float = Field(default=1.0, ge=0, le=50)
    outlier_percentile_high: float = Field(default=99.0, ge=50, le=100)
    execution: ExecutionConfig = Field(default_factory=ExecutionConfig)
