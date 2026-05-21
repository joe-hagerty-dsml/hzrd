"""Output schemas for the wind loading hazard model."""

from __future__ import annotations

from pyspark.sql.types import (
    BooleanType,
    DoubleType,
    IntegerType,
    StringType,
    StructField,
    StructType,
    TimestampType,
)

from hazard_platform.schemas._registry import register

HAZARD_DAILY_WIND = register(
    "gold",
    "grid_daily_wind",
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
        # Raw + adjusted + gust wind
        StructField("wind_speed_raw_mps", DoubleType(), True),
        StructField("wind_direction_deg", DoubleType(), True),
        StructField("wind_speed_terrain_adj_mps", DoubleType(), True),
        StructField("wind_speed_coastal_adj_mps", DoubleType(), True),
        StructField("wind_speed_gust_mps", DoubleType(), True),
        # Vector components
        StructField("wind_u_mps", DoubleType(), True),
        StructField("wind_v_mps", DoubleType(), True),
        # Dynamic pressure
        StructField("dynamic_pressure_pa", DoubleType(), True),
        StructField("dynamic_pressure_smoothed_pa", DoubleType(), True),
        # Terrain / exposure factors
        StructField("exposure_factor", DoubleType(), True),
        StructField("coastal_factor", DoubleType(), True),
        StructField("gust_factor", DoubleType(), True),
        # Temporal aggregates (7-day window)
        StructField("pressure_rolling_mean_7d", DoubleType(), True),
        StructField("pressure_rolling_max_7d", DoubleType(), True),
        StructField("pressure_rolling_std_7d", DoubleType(), True),
        # Cumulative exposure
        StructField("cumulative_exposure", DoubleType(), True),
        StructField("windowed_cumulative_7d", DoubleType(), True),
        # Variability + persistence
        StructField("variability_7d", DoubleType(), True),
        StructField("directional_persistence_7d", DoubleType(), True),
        # Extreme events
        StructField("extreme_t1_indicator", BooleanType(), True),
        StructField("extreme_t2_indicator", BooleanType(), True),
        StructField("exceedance_count_7d", DoubleType(), True),
        # Climatology + anomaly
        StructField("climatology_mean_pa", DoubleType(), True),
        StructField("anomaly_pa", DoubleType(), True),
        StructField("anomaly_normalized", DoubleType(), True),
        StructField("percentile_rank", DoubleType(), True),
        # Fatigue
        StructField("fatigue_damage", DoubleType(), True),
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
