"""Configuration models for soil saturation precursor data."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator


class SoilUnitsConfig(BaseModel):
    """Unit conventions for soil support tables."""

    precipitation: str = "mm"
    temperature: str = "celsius"
    vpd: str = "kPa"
    radiation: str = "W/m2"
    humidity: str = "percent"
    permeability: str = "um/s"
    awc: str = "cm/cm"
    slope: str = "radians"
    elevation: str = "meters"
    flow_accumulation: str = "cells"
    storage_capacity: str = "mm"
    infiltration_capacity: str = "mm/hr"


class SoilMockConfig(BaseModel):
    """Mock data generation parameters for soil support."""

    seed: int = Field(default=100, ge=0)
    precip_daily_range_mm: tuple[float, float] = (0.0, 80.0)
    precip_mean_annual_mm: float = 1200.0
    temp_range_c: tuple[float, float] = (-15.0, 35.0)
    temp_mean_annual_c: float = 10.5
    vpd_range_kpa: tuple[float, float] = (0.0, 4.0)
    radiation_range_wm2: tuple[float, float] = (50.0, 350.0)
    humidity_range_pct: tuple[float, float] = (30.0, 100.0)
    soil_depth_range_cm: tuple[float, float] = (30.0, 200.0)
    restrictive_depth_range_cm: tuple[float, float] = (50.0, 300.0)
    awc_range_cm_cm: tuple[float, float] = (0.05, 0.25)
    permeability_range_um_s: tuple[float, float] = (0.1, 50.0)


class SoilClimatologyConfig(BaseModel):
    """Climatology computation parameters."""

    percentiles: list[int] = Field(default_factory=lambda: [10, 25, 50, 75, 90, 95, 99])
    seasons: dict[str, list[int]] = Field(
        default_factory=lambda: {
            "winter": [12, 1, 2], "spring": [3, 4, 5],
            "summer": [6, 7, 8], "fall": [9, 10, 11],
        }
    )


class SoilClippingConfig(BaseModel):
    """Clipping bounds for derived hydrologic quantities."""

    twi_min: float = 0.0
    twi_max: float = 25.0
    runoff_coeff_min: float = 0.0
    runoff_coeff_max: float = 1.0
    infiltration_cap_min: float = 0.0
    infiltration_cap_max: float = 500.0
    drainage_factor_min: float = 0.0
    drainage_factor_max: float = 1.0
    storage_cap_min: float = 0.0
    storage_cap_max: float = 500.0


class SoilForecastConfig(BaseModel):
    """Forecast interface parameters."""

    horizons_hours: list[int] = Field(
        default_factory=lambda: [6, 12, 24, 48, 72, 120, 168]
    )
    issue_frequency_hours: int = Field(default=6, ge=1)


class SoilThresholdsConfig(BaseModel):
    """Soil moisture threshold fractions, as the support frame uses them.

    THESE WERE HARDCODED. ``compute_saturation_thresholds`` multiplied
    storage capacity by the literals 0.95, 0.65 and 0.20 while
    :class:`hazards.soil.config.ThresholdConfig` declared the same three
    fractions and ``configs/hazards/soil_model.yaml`` set them. The
    hazard pipeline honours its config; the support builder did not, so
    retuning ``field_capacity_fraction`` to 0.70 gave a pipeline working
    to 0.70 against a ``field_capacity_mm`` column still built on 0.65 -
    a divergence with no error and no test.

    The defaults MIRROR the hazard's and a test asserts they still do,
    so the two cannot drift apart silently.
    """

    saturation_fraction: float = Field(default=0.95, gt=0, le=1.0)
    field_capacity_fraction: float = Field(default=0.65, gt=0, lt=1.0)
    wilting_point_fraction: float = Field(default=0.20, ge=0, lt=1.0)

    @model_validator(mode="after")
    def validate_ordering(self) -> SoilThresholdsConfig:
        """Reject a threshold triple that is not physically ordered."""
        if not (
            self.wilting_point_fraction
            < self.field_capacity_fraction
            < self.saturation_fraction
        ):
            raise ValueError(
                "Must have wilting_point < field_capacity < saturation",
            )
        return self


class SoilSupportConfig(BaseModel):
    """Top-level soil saturation precursor configuration."""

    thresholds: SoilThresholdsConfig = Field(
        default_factory=SoilThresholdsConfig,
    )
    units: SoilUnitsConfig = Field(default_factory=SoilUnitsConfig)
    mock: SoilMockConfig = Field(default_factory=SoilMockConfig)
    climatology: SoilClimatologyConfig = Field(default_factory=SoilClimatologyConfig)
    clipping: SoilClippingConfig = Field(default_factory=SoilClippingConfig)
    forecast: SoilForecastConfig = Field(default_factory=SoilForecastConfig)


class SoilMappingsConfig(BaseModel):
    """Categorical-to-numeric mapping tables for soil properties."""

    hydrologic_group_runoff: dict[str, float] = Field(
        default_factory=lambda: {"A": 0.15, "B": 0.30, "C": 0.50, "D": 0.70}
    )
    hydrologic_group_infiltration: dict[str, float] = Field(
        default_factory=lambda: {"A": 25.0, "B": 13.0, "C": 6.5, "D": 2.5}
    )
    drainage_class_coefficient: dict[str, float] = Field(
        default_factory=lambda: {
            "excessively_drained": 0.95, "well_drained": 0.80,
            "moderately_well": 0.60, "somewhat_poorly": 0.40,
            "poorly": 0.20, "very_poorly": 0.10,
        }
    )
    texture_infiltration_factor: dict[str, float] = Field(
        default_factory=lambda: {
            "sand": 1.0, "loamy_sand": 0.85, "sandy_loam": 0.70,
            "loam": 0.55, "silt_loam": 0.45, "silt": 0.40,
            "sandy_clay_loam": 0.35, "clay_loam": 0.25,
            "silty_clay_loam": 0.20, "sandy_clay": 0.15,
            "silty_clay": 0.10, "clay": 0.08,
        }
    )
    texture_storage_factor: dict[str, float] = Field(
        default_factory=lambda: {
            "sand": 0.35, "loamy_sand": 0.45, "sandy_loam": 0.55,
            "loam": 0.70, "silt_loam": 0.80, "silt": 0.75,
            "sandy_clay_loam": 0.60, "clay_loam": 0.65,
            "silty_clay_loam": 0.70, "sandy_clay": 0.50,
            "silty_clay": 0.55, "clay": 0.45,
        }
    )
