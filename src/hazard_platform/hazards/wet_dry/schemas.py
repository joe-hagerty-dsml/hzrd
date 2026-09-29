"""Output schema for the Wet-Dry Cycling hazard model.

Registered key: ``gold.grid_daily_wet_dry``. Mirrors the
``grid_daily_<hazard>`` naming used across the platform.
"""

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

HAZARD_DAILY_WET_DRY = register(
    "gold",
    "grid_daily_wet_dry",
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
        StructField("forecast_issue_time", TimestampType(), True),
        StructField("forecast_valid_time", TimestampType(), True),
        StructField("forecast_horizon_hours", IntegerType(), True),
        # Met inputs
        StructField("min_temperature", DoubleType(), True),
        StructField("max_temperature", DoubleType(), True),
        StructField("mean_temperature", DoubleType(), True),
        StructField("precipitation", DoubleType(), True),
        StructField("relative_humidity_pct", DoubleType(), True),
        # Soil water
        StructField("et0_mm", DoubleType(), True),
        StructField("effective_precipitation_mm", DoubleType(), True),
        StructField("infiltration_mm", DoubleType(), True),
        StructField("soil_moisture_mm", DoubleType(), True),
        StructField("soil_saturation", DoubleType(), True),
        StructField("drainage_mm", DoubleType(), True),
        # Amplitude-resolved cycling
        StructField("half_cycle_range", DoubleType(), True),
        StructField("half_cycle_count", DoubleType(), True),
        StructField("swell_strain", DoubleType(), True),
        StructField("cycle_damage_increment", DoubleType(), True),
        StructField("cumulative_cycle_damage", DoubleType(), True),
        StructField("moisture_cycle_amplitude", DoubleType(), True),
        # Naive baseline, kept for comparison
        StructField("surface_wet_dry_cycles", DoubleType(), True),
        # Desiccation cracking + feedback
        StructField("desiccation_crack_depth", DoubleType(), True),
        StructField("crack_enhanced_infiltration_mm_day", DoubleType(), True),
        # Surface / material
        StructField("surface_wetness", DoubleType(), True),
        StructField("time_of_wetness", DoubleType(), True),
        StructField("drying_rate", DoubleType(), True),
        StructField("surface_retention", DoubleType(), True),
        StructField("material_cycling_damage", DoubleType(), True),
        # Composite + temporal
        StructField("shrink_swell_susceptibility", DoubleType(), True),
        StructField("wet_dry_favorability", DoubleType(), True),
        StructField("chronic_wet_dry_functional", DoubleType(), True),
        # Climatology
        StructField("wet_dry_climatology_mean", DoubleType(), True),
        StructField("wet_dry_anomaly", DoubleType(), True),
        StructField("wet_dry_anomaly_normalized", DoubleType(), True),
        StructField("wet_dry_percentile", DoubleType(), True),
        # Support passthrough
        StructField("clay_fraction", DoubleType(), True),
        StructField("awc_mm", DoubleType(), True),
        # Hazard index
        StructField("wet_dry_hazard_index", DoubleType(), True),
        # Provenance
        StructField("source_forcing", StringType(), True),
        StructField("model_version", StringType(), True),
        StructField("config_version", StringType(), True),
        StructField("run_id", StringType(), True),
        StructField("processing_timestamp", TimestampType(), True),
        StructField("coverage_flag", BooleanType(), True),
        StructField("confidence_score", DoubleType(), True),
    ]),
)

__all__ = ["HAZARD_DAILY_WET_DRY"]
