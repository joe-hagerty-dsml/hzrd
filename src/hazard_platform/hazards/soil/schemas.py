"""Output schemas for the soil saturation hazard model."""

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

HAZARD_DAILY_SOIL = register(
    "gold",
    "grid_daily_soil_saturation",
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
        # Meteorological inputs
        StructField("precipitation_mm", DoubleType(), True),
        StructField("temperature_mean_c", DoubleType(), True),
        StructField("et_mm", DoubleType(), True),
        # Effective precipitation
        StructField("effective_precipitation_mm", DoubleType(), True),
        # Water balance
        StructField("soil_moisture_mm", DoubleType(), True),
        StructField("saturation_ratio", DoubleType(), True),
        StructField("drainage_mm", DoubleType(), True),
        # Lateral adjustment
        StructField("saturation_ratio_adjusted", DoubleType(), True),
        StructField("lateral_redistribution_factor", DoubleType(), True),
        # Support factors
        StructField("runoff_coefficient", DoubleType(), True),
        StructField("infiltration_capacity_mm_hr", DoubleType(), True),
        StructField("drainage_factor", DoubleType(), True),
        StructField("storage_capacity_mm", DoubleType(), True),
        StructField("surface_wetness_index", DoubleType(), True),
        # Temporal aggregates (7-day window)
        StructField("saturation_rolling_mean_7d", DoubleType(), True),
        StructField("saturation_rolling_max_7d", DoubleType(), True),
        StructField("saturation_rolling_std_7d", DoubleType(), True),
        # Cumulative surplus
        StructField("cumulative_surplus_fc", DoubleType(), True),
        # Precipitation persistence
        StructField("wet_day_count_7d", DoubleType(), True),
        # Threshold exceedance
        StructField("exceeds_field_capacity", BooleanType(), True),
        StructField("exceeds_saturation", BooleanType(), True),
        StructField("exceedance_count_7d", DoubleType(), True),
        # Climatology + anomaly
        StructField("climatology_mean_theta", DoubleType(), True),
        StructField("anomaly_theta", DoubleType(), True),
        StructField("anomaly_normalized", DoubleType(), True),
        StructField("percentile_rank", DoubleType(), True),
        # Hazard index
        StructField("hazard_index", DoubleType(), True),
        # Coverage
        StructField("coverage_flag", BooleanType(), True),
        # Metadata
        StructField("model_version", StringType(), False),
        StructField("config_version", StringType(), True),
        StructField("run_id", StringType(), False),
        StructField("confidence_score", DoubleType(), True),
        StructField("processing_timestamp", TimestampType(), False),
    ]),
)
