"""Output schemas for the snow accretion hazard model."""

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

HAZARD_DAILY_SNOW = register(
    "gold", "grid_daily_snow", StructType([
        StructField("h3_index_res9", StringType(), False),
        StructField("grid_cell_id", StringType(), False),
        StructField("h3_res7", StringType(), False),
        StructField("h3_res8", StringType(), False),
        StructField("centroid_lat", DoubleType(), False),
        StructField("centroid_lon", DoubleType(), False),
        StructField("date", StringType(), False),
        StructField("timestamp", TimestampType(), False),
        # Core forcings
        StructField("min_temperature", DoubleType(), True),
        StructField("max_temperature", DoubleType(), True),
        StructField("mean_temperature", DoubleType(), True),
        StructField("precipitation", DoubleType(), True),
        StructField("humidity", DoubleType(), True),
        StructField("wind_speed", DoubleType(), True),
        # Derived snow fields
        StructField("wet_snow_temp_band", DoubleType(), True),
        StructField("snow_fraction", DoubleType(), True),
        StructField("liquid_equivalent_precipitation", DoubleType(), True),
        StructField("snow_fraction_occurrence", DoubleType(), True),
        StructField("snow_water_equivalent_mm", DoubleType(), True),
        StructField("wet_snow_precipitation", DoubleType(), True),
        StructField("sticking_efficiency", DoubleType(), True),
        StructField("wetness_retention", DoubleType(), True),
        StructField("snow_density_factor", DoubleType(), True),
        StructField("snow_baseline", DoubleType(), True),
        # Temporal aggregates
        StructField("cumulative_snow_exposure_3d", DoubleType(), True),
        StructField("cumulative_snow_exposure_7d", DoubleType(), True),
        StructField("cumulative_snow_exposure_30d", DoubleType(), True),
        StructField("chronic_snow_functional", DoubleType(), True),
        StructField("snow_exceedance_count_7d", DoubleType(), True),
        # Climatology
        StructField("snow_climatology_mean", DoubleType(), True),
        StructField("snow_anomaly", DoubleType(), True),
        StructField("snow_anomaly_normalized", DoubleType(), True),
        StructField("snow_percentile", DoubleType(), True),
        # Final
        StructField("snow_hazard_index", DoubleType(), True),
        # Coverage + metadata
        StructField("coverage_flag", BooleanType(), True),
        StructField("source_forcing", StringType(), True),
        StructField("model_version", StringType(), False),
        StructField("config_version", StringType(), True),
        StructField("run_id", StringType(), False),
        StructField("confidence_score", DoubleType(), True),
        StructField("processing_timestamp", TimestampType(), False),
    ]),
)
