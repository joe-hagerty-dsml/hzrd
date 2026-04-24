"""Silver layer schema definitions.

All silver schemas share:
- h3_index_res9: Canonical H3 hex index at resolution 9
- h3_res7, h3_res8: Parent resolution indices for efficient filtering
- valid_from, valid_to: Temporal validity range
- _is_mock: Boolean flag indicating synthetic data
"""

from __future__ import annotations

from pyspark.sql.types import (
    BooleanType,
    DateType,
    DoubleType,
    IntegerType,
    StringType,
    StructField,
    StructType,
    TimestampType,
)

from hazard_platform.schemas._registry import register

_SPATIAL_KEYS = [
    StructField("h3_index_res9", StringType(), False),
    StructField("grid_cell_id", StringType(), False),
    StructField("h3_res7", StringType(), False),
    StructField("h3_res8", StringType(), False),
    StructField("centroid_lat", DoubleType(), False),
    StructField("centroid_lon", DoubleType(), False),
]

_TEMPORAL_KEYS = [
    StructField("valid_from", DateType(), False),
    StructField("valid_to", DateType(), True),
]

_PROVENANCE = [
    StructField("_is_mock", BooleanType(), False),
    StructField("_harmonized_at", TimestampType(), False),
]

SILVER_TERRAIN = register(
    "silver",
    "terrain",
    StructType([
        *_SPATIAL_KEYS,
        *_TEMPORAL_KEYS,
        StructField("elevation_m", DoubleType(), True),
        StructField("slope_deg", DoubleType(), True),
        StructField("aspect_deg", DoubleType(), True),
        *_PROVENANCE,
    ]),
)

SILVER_SOILS = register(
    "silver",
    "soils",
    StructType([
        *_SPATIAL_KEYS,
        *_TEMPORAL_KEYS,
        StructField("texture_class", StringType(), True),
        StructField("drainage_class", StringType(), True),
        StructField("ksat_um_per_s", DoubleType(), True),
        StructField("depth_cm", DoubleType(), True),
        StructField("clay_pct", DoubleType(), True),
        StructField("sand_pct", DoubleType(), True),
        StructField("silt_pct", DoubleType(), True),
        StructField("organic_matter_pct", DoubleType(), True),
        *_PROVENANCE,
    ]),
)

SILVER_LANDCOVER = register(
    "silver",
    "landcover",
    StructType([
        *_SPATIAL_KEYS,
        *_TEMPORAL_KEYS,
        StructField("nlcd_class", IntegerType(), True),
        StructField("canopy_height_m", DoubleType(), True),
        StructField("canopy_cover_pct", DoubleType(), True),
        StructField("vegetation_density", DoubleType(), True),
        *_PROVENANCE,
    ]),
)

SILVER_COAST = register(
    "silver",
    "coast",
    StructType([
        *_SPATIAL_KEYS,
        *_TEMPORAL_KEYS,
        StructField("distance_to_coast_km", DoubleType(), True),
        StructField("nearest_coast_bearing_deg", DoubleType(), True),
        StructField("coastal_exposure_index", DoubleType(), True),
        *_PROVENANCE,
    ]),
)

SILVER_WIND = register(
    "silver",
    "wind",
    StructType([
        *_SPATIAL_KEYS,
        *_TEMPORAL_KEYS,
        StructField("timestamp", TimestampType(), False),
        StructField("wind_speed_mps", DoubleType(), True),
        StructField("wind_direction_deg", DoubleType(), True),
        StructField("gust_speed_mps", DoubleType(), True),
        StructField("measurement_height_m", DoubleType(), True),
        *_PROVENANCE,
    ]),
)

SILVER_ROUGHNESS = register(
    "silver",
    "roughness",
    StructType([
        *_SPATIAL_KEYS,
        *_TEMPORAL_KEYS,
        StructField("z0_m", DoubleType(), True),
        StructField("roughness_class", StringType(), True),
        StructField("nlcd_class", IntegerType(), True),
        *_PROVENANCE,
    ]),
)

SILVER_COASTAL_EXPOSURE = register(
    "silver",
    "coastal_exposure",
    StructType([
        *_SPATIAL_KEYS,
        *_TEMPORAL_KEYS,
        StructField("distance_to_coast_km", DoubleType(), True),
        StructField("marine_exposure", DoubleType(), True),
        *_PROVENANCE,
    ]),
)

SILVER_GUST_FACTOR = register(
    "silver",
    "gust_factor",
    StructType([
        *_SPATIAL_KEYS,
        *_TEMPORAL_KEYS,
        StructField("roughness_class", StringType(), True),
        StructField("gust_factor", DoubleType(), True),
        *_PROVENANCE,
    ]),
)

SILVER_WIND_CLIMATOLOGY = register(
    "silver",
    "wind_climatology",
    StructType([
        *_SPATIAL_KEYS,
        StructField("period_type", StringType(), False),
        StructField("period_value", StringType(), False),
        StructField("mean_speed_mps", DoubleType(), True),
        StructField("p50_speed_mps", DoubleType(), True),
        StructField("p75_speed_mps", DoubleType(), True),
        StructField("p90_speed_mps", DoubleType(), True),
        StructField("p95_speed_mps", DoubleType(), True),
        StructField("p99_speed_mps", DoubleType(), True),
        StructField("dominant_direction_deg", DoubleType(), True),
        StructField("direction_std_deg", DoubleType(), True),
        *_PROVENANCE,
    ]),
)

SILVER_WIND_FORECAST = register(
    "silver",
    "wind_forecast",
    StructType([
        *_SPATIAL_KEYS,
        StructField("forecast_issue_time", TimestampType(), False),
        StructField("forecast_valid_time", TimestampType(), False),
        StructField("forecast_horizon_hours", IntegerType(), False),
        StructField("forecast_speed_mps", DoubleType(), True),
        StructField("forecast_direction_deg", DoubleType(), True),
        StructField("forecast_gust_mps", DoubleType(), True),
        *_PROVENANCE,
    ]),
)

SILVER_MARINE = register(
    "silver",
    "marine",
    StructType([
        *_SPATIAL_KEYS,
        *_TEMPORAL_KEYS,
        StructField("significant_wave_height_m", DoubleType(), True),
        StructField("max_wave_height_m", DoubleType(), True),
        StructField("storm_surge_m", DoubleType(), True),
        StructField("sea_surface_temp_c", DoubleType(), True),
        StructField("wind_speed_10m_mps", DoubleType(), True),
        *_PROVENANCE,
    ]),
)

SILVER_OBS_TEMPERATURE = register(
    "silver",
    "obs_temperature",
    StructType([
        *_SPATIAL_KEYS,
        *_TEMPORAL_KEYS,
        StructField("date", DateType(), False),
        StructField("temperature_min_c", DoubleType(), True),
        StructField("temperature_max_c", DoubleType(), True),
        StructField("temperature_mean_c", DoubleType(), True),
        *_PROVENANCE,
    ]),
)

SILVER_OBS_PRECIPITATION = register(
    "silver",
    "obs_precipitation",
    StructType([
        *_SPATIAL_KEYS,
        *_TEMPORAL_KEYS,
        StructField("date", DateType(), False),
        StructField("precipitation_mm", DoubleType(), True),
        StructField("precipitation_type", StringType(), True),
        *_PROVENANCE,
    ]),
)

SILVER_OBS_HUMIDITY = register(
    "silver",
    "obs_humidity",
    StructType([
        *_SPATIAL_KEYS,
        *_TEMPORAL_KEYS,
        StructField("date", DateType(), False),
        StructField("relative_humidity_mean_pct", DoubleType(), True),
        StructField("relative_humidity_min_pct", DoubleType(), True),
        StructField("relative_humidity_max_pct", DoubleType(), True),
        StructField("specific_humidity_g_kg", DoubleType(), True),
        *_PROVENANCE,
    ]),
)

SILVER_OBS_CHEMISTRY = register(
    "silver",
    "obs_chemistry",
    StructType([
        *_SPATIAL_KEYS,
        *_TEMPORAL_KEYS,
        StructField("date", DateType(), False),
        StructField("chloride_dry_mg_m2_day", DoubleType(), True),
        StructField("chloride_wet_mg_m2_day", DoubleType(), True),
        StructField("chloride_concentration_mg_l", DoubleType(), True),
        StructField("sulfur_dry_mg_m2_day", DoubleType(), True),
        StructField("sulfur_wet_mg_m2_day", DoubleType(), True),
        *_PROVENANCE,
    ]),
)
