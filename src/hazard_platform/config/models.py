"""Pydantic configuration models for the hazard platform."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator


class BoundingBox(BaseModel):
    """Geographic bounding box in WGS84 coordinates."""

    min_lon: float = Field(..., ge=-180, le=180)
    max_lon: float = Field(..., ge=-180, le=180)
    min_lat: float = Field(..., ge=-90, le=90)
    max_lat: float = Field(..., ge=-90, le=90)

    @model_validator(mode="after")
    def validate_bounds(self) -> BoundingBox:
        """Ensure min < max for both axes."""
        if self.min_lon >= self.max_lon:
            raise ValueError(f"min_lon ({self.min_lon}) must be < max_lon ({self.max_lon})")
        if self.min_lat >= self.max_lat:
            raise ValueError(f"min_lat ({self.min_lat}) must be < max_lat ({self.max_lat})")
        return self


class TerrainMockConfig(BaseModel):
    """Configuration for terrain mock data generation."""

    elevation_range_m: tuple[float, float]
    mean_elevation_m: float

    @field_validator("elevation_range_m")
    @classmethod
    def validate_elevation_range(cls, v: tuple[float, float]) -> tuple[float, float]:
        """Validate that elevation range min < max."""
        if v[0] >= v[1]:
            raise ValueError(f"elevation_range_m min ({v[0]}) must be < max ({v[1]})")
        return v


class SoilsMockConfig(BaseModel):
    """Configuration for soils mock data generation."""

    dominant_textures: list[str]
    drainage_classes: list[str]

    @field_validator("dominant_textures", "drainage_classes")
    @classmethod
    def validate_non_empty(cls, v: list[str]) -> list[str]:
        """Validate that list is not empty."""
        if not v:
            raise ValueError("List must not be empty")
        return v


class LandcoverMockConfig(BaseModel):
    """Configuration for land cover mock data generation."""

    nlcd_classes: list[int]

    @field_validator("nlcd_classes")
    @classmethod
    def validate_nlcd(cls, v: list[int]) -> list[int]:
        """Validate that NLCD class list is not empty."""
        if not v:
            raise ValueError("nlcd_classes must not be empty")
        return v


class CoastMockConfig(BaseModel):
    """Configuration for coast distance mock data generation."""

    max_distance_km: float = Field(..., gt=0)


class MarineMockConfig(BaseModel):
    """Configuration for marine exposure mock data generation."""

    wave_height_range_m: tuple[float, float]
    surge_height_range_m: tuple[float, float]


class WindMockConfig(BaseModel):
    """Configuration for wind mock data generation."""

    speed_range_mps: tuple[float, float]
    dominant_direction_deg: float = Field(default=225, ge=0, le=360)
    direction_spread_deg: float = Field(default=90, gt=0)
    seasonal_amplitude: float = Field(default=0.4, ge=0, le=1)
    hourly_records_per_day: int = Field(default=24, ge=1, le=24)

    @field_validator("speed_range_mps")
    @classmethod
    def validate_speed_range(cls, v: tuple[float, float]) -> tuple[float, float]:
        """Validate that speed range min < max."""
        if v[0] >= v[1]:
            raise ValueError(f"speed_range_mps min ({v[0]}) must be < max ({v[1]})")
        return v


class MockConfig(BaseModel):
    """Top-level mock data configuration."""

    seed: int = Field(..., ge=0)
    terrain: TerrainMockConfig
    soils: SoilsMockConfig
    landcover: LandcoverMockConfig
    coast: CoastMockConfig
    marine: MarineMockConfig
    wind: WindMockConfig | None = None


# ---------------------------------------------------------------------------
# Wind support configuration models
# ---------------------------------------------------------------------------


class RoughnessClassConfig(BaseModel):
    """A single roughness class range definition."""

    name: str
    z0_min: float = Field(..., ge=0)
    z0_max: float = Field(..., gt=0)

    @model_validator(mode="after")
    def validate_range(self) -> RoughnessClassConfig:
        """Ensure z0_min < z0_max."""
        if self.z0_min >= self.z0_max:
            raise ValueError(f"z0_min ({self.z0_min}) must be < z0_max ({self.z0_max})")
        return self


class RoughnessConfig(BaseModel):
    """Roughness length mapping and classification."""

    nlcd_z0_mapping: dict[int, float]
    roughness_classes: list[RoughnessClassConfig]


class CoastalExposureConfig(BaseModel):
    """Coastal exposure decay parameters."""

    lambda_decay: float = Field(default=0.1, gt=0)


class GustFactorsConfig(BaseModel):
    """Gust factor by roughness class."""

    smooth: float = Field(default=1.45, gt=1)
    open: float = Field(default=1.55, gt=1)
    rough: float = Field(default=1.70, gt=1)
    very_rough: float = Field(default=1.85, gt=1)
    urban: float = Field(default=2.00, gt=1)

    def get_factor(self, roughness_class: str) -> float:
        """Get gust factor for a roughness class name.

        Args:
            roughness_class: Name of the roughness class.

        Returns:
            Gust factor value.
        """
        mapping = {
            "smooth": self.smooth,
            "open": self.open,
            "rough": self.rough,
            "very_rough": self.very_rough,
            "urban": self.urban,
        }
        return mapping.get(roughness_class, self.open)


class CanonicalGridConfig(BaseModel):
    """Canonical grid resolution settings."""

    fine_resolution: int = Field(default=10, ge=0, le=15)
    coarse_resolution: int = Field(default=9, ge=0, le=15)
    parent_resolutions: list[int] = Field(default_factory=lambda: [7, 8])


class TemporalClimatologyConfig(BaseModel):
    """Climatology computation parameters."""

    percentiles: list[int] = Field(default_factory=lambda: [50, 75, 90, 95, 99])
    seasons: dict[str, list[int]] = Field(
        default_factory=lambda: {
            "winter": [12, 1, 2],
            "spring": [3, 4, 5],
            "summer": [6, 7, 8],
            "fall": [9, 10, 11],
        }
    )


class SmoothingConfig(BaseModel):
    """Spatial smoothing parameters."""

    kernel_type: Literal["gaussian", "inverse_distance"] = "gaussian"
    bandwidth_m: float = Field(default=500.0, gt=0)
    k_neighbors: int = Field(default=6, ge=1)
    min_weight: float = Field(default=0.01, ge=0)


class CumulativeExposureConfig(BaseModel):
    """Cumulative wind exposure parameters."""

    rolling_window_hours: int = Field(default=72, ge=1)
    dynamic_pressure_rho_kg_m3: float = Field(default=1.225, gt=0)


class WindQualityConfig(BaseModel):
    """Wind-specific quality check thresholds."""

    wind_speed_range_mps: tuple[float, float] = (0.0, 80.0)
    wind_direction_range_deg: tuple[float, float] = (0.0, 360.0)
    gust_factor_range: tuple[float, float] = (1.0, 3.0)
    z0_range_m: tuple[float, float] = (0.0001, 5.0)
    max_null_fraction: float = Field(default=0.05, ge=0, le=1)


class ForecastConfig(BaseModel):
    """Forecast interface parameters."""

    horizons_hours: list[int] = Field(default_factory=lambda: [6, 12, 24, 48, 72])
    issue_frequency_hours: int = Field(default=6, ge=1)


class WindSupportConfig(BaseModel):
    """Top-level wind support configuration."""

    canonical_grid: CanonicalGridConfig = Field(default_factory=CanonicalGridConfig)
    roughness: RoughnessConfig
    coastal_exposure: CoastalExposureConfig = Field(default_factory=CoastalExposureConfig)
    gust_factors: GustFactorsConfig = Field(default_factory=GustFactorsConfig)
    wind_mock: WindMockConfig | None = None
    temporal_climatology: TemporalClimatologyConfig = Field(
        default_factory=TemporalClimatologyConfig
    )
    smoothing: SmoothingConfig = Field(default_factory=SmoothingConfig)
    cumulative_exposure: CumulativeExposureConfig = Field(
        default_factory=CumulativeExposureConfig
    )
    quality: WindQualityConfig = Field(default_factory=WindQualityConfig)
    forecast: ForecastConfig = Field(default_factory=ForecastConfig)


class DomainConfig(BaseModel):
    """Spatial domain configuration."""

    name: str
    state_fips: str
    bounding_box: BoundingBox
    storage_crs: str = "EPSG:4326"
    computation_crs: str = "EPSG:32619"
    h3_resolution: int = Field(default=9, ge=0, le=15)
    h3_parent_resolutions: list[int] = Field(default_factory=lambda: [7, 8])
    coastline_buffer_km: float = Field(default=5.0, gt=0)
    mock: MockConfig

    @field_validator("h3_parent_resolutions")
    @classmethod
    def validate_parent_resolutions(cls, v: list[int]) -> list[int]:
        """Validate and sort parent H3 resolutions."""
        for r in v:
            if not 0 <= r <= 15:
                raise ValueError(f"H3 resolution {r} out of range [0, 15]")
        return sorted(v)

    @model_validator(mode="after")
    def validate_parents_less_than_child(self) -> DomainConfig:
        """Ensure all parent resolutions are strictly less than h3_resolution."""
        for r in self.h3_parent_resolutions:
            if r >= self.h3_resolution:
                raise ValueError(
                    f"Parent resolution {r} must be less than "
                    f"h3_resolution {self.h3_resolution}"
                )
        return self


class BronzeSourceConfig(BaseModel):
    """Configuration for a single bronze source."""

    input_path: str
    file_format: Literal["parquet", "csv", "geojson", "delta"] = "parquet"
    partition_by: list[str] = Field(default_factory=lambda: ["ingestion_date"])
    write_mode: Literal["append", "overwrite"] = "append"
    schema_name: str


class BronzePipelineConfig(BaseModel):
    """Bronze layer pipeline configuration."""

    sources: dict[str, BronzeSourceConfig]


class SilverSourceConfig(BaseModel):
    """Configuration for a single silver source."""

    bronze_table: str
    h3_resolution: int = Field(default=9, ge=0, le=15)
    temporal_strategy: Literal["snapshot", "time_series"] = "snapshot"
    interpolation_method: Literal["nearest", "bilinear", "idw"] = "nearest"
    unit_conversions: dict[str, str] = Field(default_factory=dict)


class SilverPipelineConfig(BaseModel):
    """Silver layer pipeline configuration."""

    sources: dict[str, SilverSourceConfig]


class GoldTableConfig(BaseModel):
    """Configuration for a single gold table."""

    source_tables: list[str]
    join_keys: list[str] = Field(default_factory=lambda: ["h3_index_res9"])
    partition_by: list[str] = Field(default_factory=list)
    description: str = ""


class GoldPipelineConfig(BaseModel):
    """Gold layer pipeline configuration."""

    tables: dict[str, GoldTableConfig]


class CatalogConfig(BaseModel):
    """Catalog / publishing configuration."""

    backend: Literal["local", "unity_catalog"] = "local"
    root_path: str | None = None
    catalog_name: str | None = None
    schema_prefix: str | None = None
    layers: dict[str, str] = Field(
        default_factory=lambda: {
            "raw": "raw",
            "bronze": "bronze",
            "silver": "silver",
            "foundation": "foundation",
            "hazards": "hazards",
            "assets": "assets",
            "metadata": "metadata",
            "qa": "qa",
            "forecast": "forecast",
            "reference": "reference",
        }
    )

    @model_validator(mode="after")
    def validate_backend_fields(self) -> CatalogConfig:
        """Ensure required fields are set based on backend type."""
        if self.backend == "local" and not self.root_path:
            raise ValueError("root_path is required for local backend")
        if self.backend == "unity_catalog" and not self.catalog_name:
            raise ValueError("catalog_name is required for unity_catalog backend")
        return self
