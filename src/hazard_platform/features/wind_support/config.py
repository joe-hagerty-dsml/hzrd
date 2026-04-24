"""Configuration models for wind support precursor data."""

from __future__ import annotations

from pydantic import BaseModel, Field


class WindUnitsConfig(BaseModel):
    """Unit conventions for wind support tables."""

    wind_speed: str = "m/s"
    wind_direction: str = "degrees"
    gust_speed: str = "m/s"
    roughness_length: str = "m"
    distance: str = "km"
    pressure: str = "Pa"


class WindMockConfig(BaseModel):
    """Mock data generation parameters."""

    seed: int = Field(default=100, ge=0)
    speed_range_mps: tuple[float, float] = (0.5, 45.0)
    dominant_direction_deg: float = 225.0
    direction_spread_deg: float = 90.0
    seasonal_amplitude: float = 0.4
    hourly_records_per_day: int = 24


class WindClimatologyConfig(BaseModel):
    """Climatology computation parameters."""

    percentiles: list[int] = Field(
        default_factory=lambda: [50, 75, 90, 95, 99]
    )
    seasons: dict[str, list[int]] = Field(
        default_factory=lambda: {
            "winter": [12, 1, 2],
            "spring": [3, 4, 5],
            "summer": [6, 7, 8],
            "fall": [9, 10, 11],
        }
    )


class WindClippingConfig(BaseModel):
    """Clipping bounds for derived wind quantities."""

    z0_min: float = 0.001
    z0_max: float = 3.0
    marine_exposure_min: float = 0.0
    marine_exposure_max: float = 1.0
    gust_factor_min: float = 1.0
    gust_factor_max: float = 3.0


class WindForecastConfig(BaseModel):
    """Forecast interface parameters."""

    horizons_hours: list[int] = Field(
        default_factory=lambda: [6, 12, 24, 48, 72, 120, 168]
    )
    issue_frequency_hours: int = Field(default=6, ge=1)


class WindSupportConfig(BaseModel):
    """Top-level wind support configuration."""

    units: WindUnitsConfig = Field(default_factory=WindUnitsConfig)
    mock: WindMockConfig = Field(default_factory=WindMockConfig)
    climatology: WindClimatologyConfig = Field(
        default_factory=WindClimatologyConfig
    )
    clipping: WindClippingConfig = Field(default_factory=WindClippingConfig)
    forecast: WindForecastConfig = Field(default_factory=WindForecastConfig)
