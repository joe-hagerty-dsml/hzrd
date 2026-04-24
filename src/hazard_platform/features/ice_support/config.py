"""Configuration models for ice accretion precursor data."""

from __future__ import annotations

from pydantic import BaseModel, Field


class IcingUnitsConfig(BaseModel):
    """Unit conventions for icing support tables."""

    temperature: str = "celsius"
    precipitation: str = "mm"
    humidity: str = "percent"
    specific_humidity: str = "g/kg"
    wind_speed: str = "m/s"
    wind_direction: str = "degrees"
    icing_efficiency: str = "dimensionless"
    liquid_equivalent: str = "mm"


class IcingMockConfig(BaseModel):
    """Mock data generation parameters for icing support."""

    seed: int = Field(default=400, ge=0)
    temp_min_range_c: tuple[float, float] = (-25.0, 20.0)
    temp_max_range_c: tuple[float, float] = (-15.0, 30.0)
    temp_mean_annual_c: float = 10.5
    temp_seasonal_amplitude_c: float = 13.0
    precip_daily_range_mm: tuple[float, float] = (0.0, 60.0)
    humidity_range_pct: tuple[float, float] = (30.0, 100.0)
    min_humidity_range_pct: tuple[float, float] = (20.0, 85.0)
    max_humidity_range_pct: tuple[float, float] = (50.0, 100.0)
    specific_humidity_range_g_kg: tuple[float, float] = (1.0, 15.0)
    wind_speed_range_mps: tuple[float, float] = (0.5, 25.0)
    wind_direction_range_deg: tuple[float, float] = (0.0, 360.0)
    gust_factor_range: tuple[float, float] = (1.2, 2.0)


class FreezingThresholdsConfig(BaseModel):
    """Freezing and near-freezing threshold parameters."""

    freeze_threshold_c: float = Field(default=0.0, description="Freezing point")
    near_freeze_lower_c: float = Field(default=-3.0, description="Lower bound of near-freeze band")
    near_freeze_upper_c: float = Field(default=1.0, description="Upper bound of near-freeze band")
    hard_freeze_c: float = Field(default=-10.0, description="Hard freeze threshold")
    glaze_ice_optimal_min_c: float = Field(default=-5.0, description="Optimal glaze-ice lower bound")
    glaze_ice_optimal_max_c: float = Field(default=0.0, description="Optimal glaze-ice upper bound")


class PrecipPhaseConfig(BaseModel):
    """Precipitation phase partition parameters."""

    rain_threshold_c: float = Field(default=2.0, description="All-rain above this T")
    snow_threshold_c: float = Field(default=-2.0, description="All-snow below this T")
    mixed_band_width_c: float = Field(default=4.0, description="Width of mixed-phase band")
    freezing_rain_min_c: float = Field(default=-3.0)
    freezing_rain_max_c: float = Field(default=1.0)


class IcingEfficiencyConfig(BaseModel):
    """Icing efficiency parameters."""

    optimal_temp_c: float = Field(default=-1.0, description="Peak efficiency temperature")
    temp_sigma_c: float = Field(default=2.0, description="Temperature sensitivity width")
    rh_threshold_pct: float = Field(default=70.0, description="Minimum RH for efficient icing")
    wind_optimal_mps: float = Field(default=5.0, description="Optimal wind for retention")
    wind_max_mps: float = Field(default=20.0, description="Wind above which shedding dominates")


class IcingClimatologyConfig(BaseModel):
    """Climatology computation parameters."""

    percentiles: list[int] = Field(
        default_factory=lambda: [10, 25, 50, 75, 90, 95, 99],
    )
    seasons: dict[str, list[int]] = Field(
        default_factory=lambda: {
            "winter": [12, 1, 2],
            "spring": [3, 4, 5],
            "summer": [6, 7, 8],
            "fall": [9, 10, 11],
        }
    )


class IcingClippingConfig(BaseModel):
    """Clipping bounds for derived icing quantities."""

    freezing_opportunity_min: float = 0.0
    freezing_opportunity_max: float = 1.0
    icing_efficiency_min: float = 0.0
    icing_efficiency_max: float = 1.0
    wetness_retention_min: float = 0.0
    wetness_retention_max: float = 1.0
    icing_baseline_min: float = 0.0
    icing_baseline_max: float = 1.0
    liquid_equivalent_min: float = 0.0
    liquid_equivalent_max: float = 200.0


class IcingForecastConfig(BaseModel):
    """Forecast interface parameters."""

    horizons_hours: list[int] = Field(
        default_factory=lambda: [6, 12, 24, 48, 72, 120, 168],
    )
    issue_frequency_hours: int = Field(default=6, ge=1)


class IcingSupportConfig(BaseModel):
    """Top-level ice accretion precursor configuration."""

    units: IcingUnitsConfig = Field(default_factory=IcingUnitsConfig)
    mock: IcingMockConfig = Field(default_factory=IcingMockConfig)
    freezing: FreezingThresholdsConfig = Field(default_factory=FreezingThresholdsConfig)
    precip_phase: PrecipPhaseConfig = Field(default_factory=PrecipPhaseConfig)
    efficiency: IcingEfficiencyConfig = Field(default_factory=IcingEfficiencyConfig)
    climatology: IcingClimatologyConfig = Field(default_factory=IcingClimatologyConfig)
    clipping: IcingClippingConfig = Field(default_factory=IcingClippingConfig)
    forecast: IcingForecastConfig = Field(default_factory=IcingForecastConfig)
