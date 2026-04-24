"""Configuration models for wet snow accretion precursor data."""

from __future__ import annotations

from pydantic import BaseModel, Field


class SnowUnitsConfig(BaseModel):
    """Unit conventions for snow support tables."""
    temperature: str = "celsius"
    precipitation: str = "mm"
    humidity: str = "percent"
    specific_humidity: str = "g/kg"
    wind_speed: str = "m/s"
    wind_direction: str = "degrees"
    radiation: str = "W/m2"
    density: str = "kg/m3"
    sticking_efficiency: str = "dimensionless"


class SnowMockConfig(BaseModel):
    """Mock data generation parameters."""
    seed: int = Field(default=500, ge=0)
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
    radiation_range_wm2: tuple[float, float] = (20.0, 350.0)


class WetSnowTempConfig(BaseModel):
    """Wet snow temperature band parameters."""
    t_wet_c: float = Field(default=0.5, description="Center of wet-snow band (C)")
    sigma_c: float = Field(default=1.5, gt=0, description="Width of Gaussian band")


class PrecipPhaseConfig(BaseModel):
    """Precipitation phase partition parameters."""
    rain_threshold_c: float = Field(default=2.0)
    snow_threshold_c: float = Field(default=-2.0)


class StickingEfficiencyConfig(BaseModel):
    """Snow sticking efficiency parameters."""
    rh_threshold_pct: float = Field(default=70.0, ge=0, le=100)
    wind_optimal_mps: float = Field(default=4.0, ge=0)
    wind_max_mps: float = Field(default=20.0, gt=0)


class SnowDensityConfig(BaseModel):
    """Snow density proxy parameters."""
    rho_min_kg_m3: float = Field(default=50.0, ge=0)
    rho_max_kg_m3: float = Field(default=400.0, gt=0)
    t_ref_c: float = Field(default=0.0)
    t_sigma_c: float = Field(default=5.0, gt=0)


class SnowClimatologyConfig(BaseModel):
    """Climatology computation parameters."""
    percentiles: list[int] = Field(default_factory=lambda: [10, 25, 50, 75, 90, 95, 99])
    seasons: dict[str, list[int]] = Field(default_factory=lambda: {
        "winter": [12, 1, 2], "spring": [3, 4, 5],
        "summer": [6, 7, 8], "fall": [9, 10, 11],
    })


class SnowClippingConfig(BaseModel):
    """Clipping bounds for derived snow quantities."""
    wet_band_min: float = 0.0
    wet_band_max: float = 1.0
    sticking_min: float = 0.0
    sticking_max: float = 1.0
    retention_min: float = 0.0
    retention_max: float = 1.0
    baseline_min: float = 0.0
    baseline_max: float = 1.0


class SnowForecastConfig(BaseModel):
    """Forecast interface parameters."""
    horizons_hours: list[int] = Field(default_factory=lambda: [6, 12, 24, 48, 72, 120, 168])
    issue_frequency_hours: int = Field(default=6, ge=1)


class SnowSupportConfig(BaseModel):
    """Top-level wet snow precursor configuration."""
    units: SnowUnitsConfig = Field(default_factory=SnowUnitsConfig)
    mock: SnowMockConfig = Field(default_factory=SnowMockConfig)
    wet_temp: WetSnowTempConfig = Field(default_factory=WetSnowTempConfig)
    precip_phase: PrecipPhaseConfig = Field(default_factory=PrecipPhaseConfig)
    sticking: StickingEfficiencyConfig = Field(default_factory=StickingEfficiencyConfig)
    density: SnowDensityConfig = Field(default_factory=SnowDensityConfig)
    climatology: SnowClimatologyConfig = Field(default_factory=SnowClimatologyConfig)
    clipping: SnowClippingConfig = Field(default_factory=SnowClippingConfig)
    forecast: SnowForecastConfig = Field(default_factory=SnowForecastConfig)
