"""Configuration models for thermal stress precursor data."""

from __future__ import annotations

from pydantic import BaseModel, Field


class ThermalUnitsConfig(BaseModel):
    """Unit conventions for thermal support tables."""

    temperature: str = "celsius"
    radiation: str = "W/m2"
    humidity: str = "percent"
    vpd: str = "kPa"
    degree_days: str = "degree-days"
    diurnal_range: str = "celsius"
    solar_loading: str = "dimensionless"


class ThermalMockConfig(BaseModel):
    """Mock data generation parameters for thermal support."""

    seed: int = Field(default=300, ge=0)
    temp_min_range_c: tuple[float, float] = (-20.0, 25.0)
    temp_max_range_c: tuple[float, float] = (-10.0, 38.0)
    temp_mean_annual_c: float = 10.5
    temp_seasonal_amplitude_c: float = 13.0
    radiation_range_wm2: tuple[float, float] = (20.0, 350.0)
    humidity_range_pct: tuple[float, float] = (30.0, 100.0)
    min_humidity_range_pct: tuple[float, float] = (20.0, 85.0)
    max_humidity_range_pct: tuple[float, float] = (50.0, 100.0)
    vpd_range_kpa: tuple[float, float] = (0.0, 4.5)
    min_diurnal_range_c: float = 3.0
    max_diurnal_range_c: float = 18.0


class ThermalThresholdsConfig(BaseModel):
    """Temperature threshold parameters."""

    hot_day_threshold_c: float = Field(default=32.2, description="Hot day Tmax threshold (90F)")
    extreme_hot_threshold_c: float = Field(default=37.8, description="Extreme heat Tmax (100F)")
    freeze_threshold_c: float = Field(default=0.0, description="Freeze Tmin threshold")
    hard_freeze_threshold_c: float = Field(default=-6.7, description="Hard freeze Tmin (20F)")
    base_heat_c: float = Field(default=18.3, description="HDD base temperature (65F)")
    base_cool_c: float = Field(default=18.3, description="CDD base temperature (65F)")


class ThermalCycleConfig(BaseModel):
    """Thermal cycling parameters."""

    diurnal_range_clip_min_c: float = 0.0
    diurnal_range_clip_max_c: float = 40.0
    freeze_thaw_threshold_c: float = Field(default=0.0, description="Temperature for freeze-thaw cycling")


class ThermalClimatologyConfig(BaseModel):
    """Climatology computation parameters."""

    percentiles: list[int] = Field(
        default_factory=lambda: [1, 5, 10, 25, 50, 75, 90, 95, 99],
    )
    seasons: dict[str, list[int]] = Field(
        default_factory=lambda: {
            "winter": [12, 1, 2],
            "spring": [3, 4, 5],
            "summer": [6, 7, 8],
            "fall": [9, 10, 11],
        }
    )


class ThermalClippingConfig(BaseModel):
    """Clipping bounds for derived thermal quantities."""

    temp_min_c: float = -60.0
    temp_max_c: float = 60.0
    hdd_max: float = 50.0
    cdd_max: float = 50.0
    solar_loading_min: float = 0.0
    solar_loading_max: float = 1.0
    thermal_baseline_min: float = 0.0
    thermal_baseline_max: float = 1.0


class ThermalForecastConfig(BaseModel):
    """Forecast interface parameters."""

    horizons_hours: list[int] = Field(
        default_factory=lambda: [6, 12, 24, 48, 72, 120, 168],
    )
    issue_frequency_hours: int = Field(default=6, ge=1)


class ThermalSupportConfig(BaseModel):
    """Top-level thermal stress precursor configuration."""

    units: ThermalUnitsConfig = Field(default_factory=ThermalUnitsConfig)
    mock: ThermalMockConfig = Field(default_factory=ThermalMockConfig)
    thresholds: ThermalThresholdsConfig = Field(
        default_factory=ThermalThresholdsConfig
    )
    cycle: ThermalCycleConfig = Field(default_factory=ThermalCycleConfig)
    climatology: ThermalClimatologyConfig = Field(
        default_factory=ThermalClimatologyConfig
    )
    clipping: ThermalClippingConfig = Field(
        default_factory=ThermalClippingConfig
    )
    forecast: ThermalForecastConfig = Field(
        default_factory=ThermalForecastConfig
    )
