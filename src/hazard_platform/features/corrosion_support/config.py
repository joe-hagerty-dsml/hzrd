"""Configuration models for atmospheric corrosion precursor data."""

from __future__ import annotations

from pydantic import BaseModel, Field


class CorrosionUnitsConfig(BaseModel):
    """Unit conventions for corrosion support tables."""

    chloride_deposition: str = "mg/m2/day"
    chloride_concentration: str = "mg/L"
    sulfur_deposition: str = "mg/m2/day"
    humidity: str = "percent"
    specific_humidity: str = "g/kg"
    precipitation: str = "mm"
    temperature: str = "celsius"
    radiation: str = "W/m2"
    distance: str = "km"
    time_of_wetness: str = "fraction"
    loading_index: str = "dimensionless"


class CorrosionMockConfig(BaseModel):
    """Mock data generation parameters for corrosion support."""

    seed: int = Field(default=200, ge=0)
    chloride_dry_range_mg_m2_day: tuple[float, float] = (0.5, 50.0)
    chloride_wet_range_mg_m2_day: tuple[float, float] = (0.2, 30.0)
    chloride_concentration_range_mg_l: tuple[float, float] = (0.1, 15.0)
    sulfur_dry_range_mg_m2_day: tuple[float, float] = (0.1, 20.0)
    sulfur_nitrogen_wet_range_mg_m2_day: tuple[float, float] = (0.05, 10.0)
    humidity_range_pct: tuple[float, float] = (30.0, 100.0)
    min_humidity_range_pct: tuple[float, float] = (20.0, 85.0)
    max_humidity_range_pct: tuple[float, float] = (50.0, 100.0)
    specific_humidity_range_g_kg: tuple[float, float] = (2.0, 18.0)
    precip_daily_range_mm: tuple[float, float] = (0.0, 80.0)
    temp_range_c: tuple[float, float] = (-15.0, 35.0)
    temp_mean_annual_c: float = 10.5
    radiation_range_wm2: tuple[float, float] = (50.0, 350.0)
    max_coast_distance_km: float = 60.0


class CorrosionClimatologyConfig(BaseModel):
    """Climatology computation parameters for corrosion support."""

    percentiles: list[int] = Field(
        default_factory=lambda: [10, 25, 50, 75, 90, 95, 99]
    )
    seasons: dict[str, list[int]] = Field(
        default_factory=lambda: {
            "winter": [12, 1, 2],
            "spring": [3, 4, 5],
            "summer": [6, 7, 8],
            "fall": [9, 10, 11],
        }
    )


class CorrosionClippingConfig(BaseModel):
    """Clipping bounds for derived corrosion quantities."""

    tow_min: float = 0.0
    tow_max: float = 1.0
    chloride_loading_min: float = 0.0
    chloride_loading_max: float = 200.0
    sulfur_loading_min: float = 0.0
    sulfur_loading_max: float = 100.0
    marine_chloride_min: float = 0.0
    marine_chloride_max: float = 500.0
    wet_dry_cycle_min: int = 0
    wet_dry_cycle_max: int = 365
    corrosion_baseline_min: float = 0.0
    corrosion_baseline_max: float = 1.0
    marine_exposure_min: float = 0.0
    marine_exposure_max: float = 1.0
    salt_spray_min: float = 0.0
    salt_spray_max: float = 1.0


class CorrosionForecastConfig(BaseModel):
    """Forecast interface parameters for corrosion support."""

    horizons_hours: list[int] = Field(
        default_factory=lambda: [6, 12, 24, 48, 72, 120, 168]
    )
    issue_frequency_hours: int = Field(default=6, ge=1)


class WetnessThresholdConfig(BaseModel):
    """Thresholds for wetness-state derivation."""

    humidity_wet_threshold_pct: float = Field(default=80.0, ge=0, le=100)
    humidity_dry_threshold_pct: float = Field(default=60.0, ge=0, le=100)
    precipitation_wet_threshold_mm: float = Field(default=0.5, ge=0)
    temperature_dew_offset_c: float = Field(default=2.0, ge=0)


class MarineExposureConfig(BaseModel):
    """Marine and coastal exposure parameters."""

    lambda_decay_km: float = Field(default=0.15, gt=0)
    salt_spray_decay_km: float = Field(default=0.3, gt=0)
    open_water_influence_km: float = Field(default=5.0, gt=0)
    marine_amplification_factor: float = Field(default=1.5, ge=1.0)


class ChemistryWeightsConfig(BaseModel):
    """Weights for combining chemistry deposition into loading indices."""

    chloride_dry_weight: float = Field(default=0.4, ge=0, le=1)
    chloride_wet_weight: float = Field(default=0.35, ge=0, le=1)
    chloride_concentration_weight: float = Field(default=0.25, ge=0, le=1)
    sulfur_dry_weight: float = Field(default=0.6, ge=0, le=1)
    sulfur_nitrogen_wet_weight: float = Field(default=0.4, ge=0, le=1)


class CorrosionSupportConfig(BaseModel):
    """Top-level atmospheric corrosion precursor configuration."""

    units: CorrosionUnitsConfig = Field(default_factory=CorrosionUnitsConfig)
    mock: CorrosionMockConfig = Field(default_factory=CorrosionMockConfig)
    climatology: CorrosionClimatologyConfig = Field(
        default_factory=CorrosionClimatologyConfig
    )
    clipping: CorrosionClippingConfig = Field(
        default_factory=CorrosionClippingConfig
    )
    forecast: CorrosionForecastConfig = Field(
        default_factory=CorrosionForecastConfig
    )
    wetness: WetnessThresholdConfig = Field(
        default_factory=WetnessThresholdConfig
    )
    marine: MarineExposureConfig = Field(default_factory=MarineExposureConfig)
    chemistry_weights: ChemistryWeightsConfig = Field(
        default_factory=ChemistryWeightsConfig
    )


class ChemistryMappingsConfig(BaseModel):
    """Categorical mappings for chemistry exposure regimes."""

    chloride_exposure_regime: dict[str, tuple[float, float]] = Field(
        default_factory=lambda: {
            "low": (0.0, 10.0),
            "moderate": (10.0, 30.0),
            "high": (30.0, 60.0),
            "severe": (60.0, 200.0),
        }
    )
    sulfur_exposure_regime: dict[str, tuple[float, float]] = Field(
        default_factory=lambda: {
            "low": (0.0, 5.0),
            "moderate": (5.0, 15.0),
            "high": (15.0, 40.0),
            "severe": (40.0, 100.0),
        }
    )
    corrosivity_category: dict[str, tuple[float, float]] = Field(
        default_factory=lambda: {
            "C1": (0.0, 0.1),
            "C2": (0.1, 0.25),
            "C3": (0.25, 0.45),
            "C4": (0.45, 0.65),
            "C5": (0.65, 0.85),
            "CX": (0.85, 1.0),
        }
    )
    tow_class: dict[str, tuple[float, float]] = Field(
        default_factory=lambda: {
            "tau1": (0.0, 0.1),
            "tau2": (0.1, 0.25),
            "tau3": (0.25, 0.5),
            "tau4": (0.5, 0.75),
            "tau5": (0.75, 1.0),
        }
    )
