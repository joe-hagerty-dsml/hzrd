"""Output schemas for the thermal stress hazard model."""

from __future__ import annotations

from pyspark.sql.types import (
    BooleanType,
    DoubleType,
    StringType,
    StructField,
    StructType,
    TimestampType,
)

from hazard_platform.schemas._registry import register

HAZARD_DAILY_THERMAL = register(
    "gold",
    "grid_daily_thermal",
    StructType([
        # Spatial keys
        StructField("h3_index_res9", StringType(), False),
        StructField("grid_cell_id", StringType(), False),
        StructField("h3_res7", StringType(), False),
        StructField("h3_res8", StringType(), False),
        StructField("centroid_lat", DoubleType(), False),
        StructField("centroid_lon", DoubleType(), False),
        # Temporal
        StructField("date", StringType(), False),
        StructField("timestamp", TimestampType(), False),
        # Core thermal forcings
        StructField("min_temperature", DoubleType(), True),
        StructField("max_temperature", DoubleType(), True),
        StructField("mean_temperature", DoubleType(), True),
        StructField("diurnal_temperature_range", DoubleType(), True),
        StructField("wind_speed", DoubleType(), True),
        StructField("wind_chill_c", DoubleType(), True),
        StructField("heating_degree_support", DoubleType(), True),
        StructField("cooling_degree_support", DoubleType(), True),
        StructField("hot_day_indicator", BooleanType(), True),
        StructField("freeze_indicator", BooleanType(), True),
        StructField("solar_thermal_loading", DoubleType(), True),
        StructField("thermal_baseline", DoubleType(), True),
        # Temporal features
        StructField("rolling_mean_temp_30d", DoubleType(), True),
        StructField("cumulative_thermal_exposure_30d", DoubleType(), True),
        StructField("cumulative_thermal_exposure_90d", DoubleType(), True),
        StructField("cumulative_thermal_exposure_365d", DoubleType(), True),
        StructField("chronic_thermal_functional", DoubleType(), True),
        StructField("hot_day_count_30d", DoubleType(), True),
        StructField("freeze_day_count_30d", DoubleType(), True),
        # Climatology / anomaly
        StructField("temperature_climatology_mean", DoubleType(), True),
        StructField("temperature_anomaly", DoubleType(), True),
        StructField("temperature_anomaly_normalized", DoubleType(), True),
        StructField("temperature_percentile", DoubleType(), True),
        # Final
        StructField("thermal_hazard_index", DoubleType(), True),
        StructField("thermal_heat_hazard_index", DoubleType(), True),
        StructField("thermal_cold_hazard_index", DoubleType(), True),
        StructField("thermal_cold_hazard_index_tmean", DoubleType(), True),
        # Coverage
        StructField("coverage_flag", BooleanType(), True),
        # Metadata
        StructField("source_forcing", StringType(), True),
        StructField("model_version", StringType(), False),
        StructField("config_version", StringType(), True),
        StructField("run_id", StringType(), False),
        StructField("confidence_score", DoubleType(), True),
        StructField("processing_timestamp", TimestampType(), False),
    ]),
)
