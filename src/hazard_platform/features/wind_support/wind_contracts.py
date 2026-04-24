"""Schema contracts for wind support precursor tables.

Registers all silver-level wind observation, roughness, coastal, gust,
climatology, and forecast schemas, plus the gold QA summary.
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

_SPATIAL = [
    StructField("h3_index_res9", StringType(), False),
    StructField("grid_cell_id", StringType(), False),
    StructField("h3_res7", StringType(), False),
    StructField("h3_res8", StringType(), False),
    StructField("centroid_lat", DoubleType(), False),
    StructField("centroid_lon", DoubleType(), False),
]
_TEMPORAL = [
    StructField("valid_from", DateType(), False),
    StructField("valid_to", DateType(), True),
]
_PROV = [
    StructField("_is_mock", BooleanType(), False),
    StructField("_harmonized_at", TimestampType(), False),
]

# -- Wind speed observations ------------------------------------------------

SILVER_WIND_SPEED_SUPPORT = register(
    "silver", "wind_speed_support", StructType([
        *_SPATIAL, *_TEMPORAL,
        StructField("date", DateType(), False),
        StructField("wind_speed_mps", DoubleType(), True),
        StructField("wind_direction_deg", DoubleType(), True),
        StructField("gust_speed_mps", DoubleType(), True),
        StructField("measurement_height_m", DoubleType(), True),
        *_PROV,
    ])
)

# -- Surface roughness ------------------------------------------------------

SILVER_ROUGHNESS_SUPPORT = register(
    "silver", "roughness_support", StructType([
        *_SPATIAL, *_TEMPORAL,
        StructField("z0_m", DoubleType(), True),
        StructField("roughness_class", StringType(), True),
        StructField("nlcd_class", IntegerType(), True),
        *_PROV,
    ])
)

# -- Coastal / marine exposure ----------------------------------------------

SILVER_COASTAL_EXPOSURE_SUPPORT = register(
    "silver", "coastal_exposure_support", StructType([
        *_SPATIAL, *_TEMPORAL,
        StructField("distance_to_coast_km", DoubleType(), True),
        StructField("marine_exposure", DoubleType(), True),
        *_PROV,
    ])
)

# -- Gust factor -------------------------------------------------------------

SILVER_GUST_FACTOR_SUPPORT = register(
    "silver", "gust_factor_support", StructType([
        *_SPATIAL, *_TEMPORAL,
        StructField("roughness_class", StringType(), True),
        StructField("gust_factor", DoubleType(), True),
        *_PROV,
    ])
)

# -- Wind climatology --------------------------------------------------------

SILVER_WIND_CLIMATOLOGY_SUPPORT = register(
    "silver", "wind_climatology_support", StructType([
        *_SPATIAL,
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
        *_PROV,
    ])
)

# -- Forecast wind speed -----------------------------------------------------

SILVER_FORECAST_WIND_SPEED = register(
    "silver", "forecast_wind_speed", StructType([
        *_SPATIAL,
        StructField("forecast_issue_time", TimestampType(), False),
        StructField("forecast_valid_time", TimestampType(), False),
        StructField("forecast_horizon_hours", IntegerType(), False),
        StructField("forecast_speed_mps", DoubleType(), True),
        StructField("forecast_direction_deg", DoubleType(), True),
        StructField("forecast_gust_mps", DoubleType(), True),
        *_PROV,
    ])
)

# -- QA / metadata -----------------------------------------------------------

GOLD_WIND_SUPPORT_QUALITY = register(
    "gold", "wind_support_quality_summary", StructType([
        StructField("table_name", StringType(), False),
        StructField("check_name", StringType(), False),
        StructField("passed", BooleanType(), False),
        StructField("message", StringType(), True),
        StructField("row_count", IntegerType(), True),
        StructField("run_timestamp", TimestampType(), False),
    ])
)
