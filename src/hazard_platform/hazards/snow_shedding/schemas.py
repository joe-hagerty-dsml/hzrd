"""Gold output schema for the Snow Shedding Support Model.

Registered key: ``gold.grid_daily_snow_shedding_support``.
Maps to the Unity Catalog target
``adanexpr_glade_p.hazards.grid_daily_snow_shedding_support``.
"""

from __future__ import annotations

from pyspark.sql.types import (
    BooleanType, DoubleType, IntegerType, StringType,
    StructField, StructType, TimestampType,
)

from hazard_platform.schemas._registry import register


HAZARD_DAILY_SNOW_SHEDDING_SUPPORT = register(
    "gold", "grid_daily_snow_shedding_support",
    StructType([
        # ── Spatial ────────────────────────────────────────────────────────
        StructField("h3_index_res9", StringType(), False),
        StructField("grid_cell_id", StringType(), False),
        StructField("h3_res7", StringType(), False),
        StructField("h3_res8", StringType(), False),
        StructField("centroid_lat", DoubleType(), False),
        StructField("centroid_lon", DoubleType(), False),

        # ── Temporal ───────────────────────────────────────────────────────
        StructField("date", StringType(), False),
        StructField("timestamp", TimestampType(), False),
        StructField("forecast_issue_time", TimestampType(), True),
        StructField("forecast_valid_time", TimestampType(), True),
        StructField("forecast_horizon_hours", IntegerType(), True),

        # ── Core supports (spec Section 16) ────────────────────────────────
        StructField("antecedent_radial_snow", DoubleType(), True),
        StructField("antecedent_snow_load", DoubleType(), True),
        StructField("temperature_trigger", DoubleType(), True),
        StructField("radiation_trigger", DoubleType(), True),
        StructField("wind_trigger", DoubleType(), True),
        StructField("load_instability", DoubleType(), True),
        StructField("retention_loss", DoubleType(), True),
        StructField("shedding_baseline", DoubleType(), True),
        StructField("shedding_probability", DoubleType(), True),
        StructField("shedding_intensity", DoubleType(), True),

        # ── Temporal features ──────────────────────────────────────────────
        StructField("cumulative_shedding_opportunity_3d", DoubleType(), True),
        StructField("cumulative_shedding_opportunity_7d", DoubleType(), True),
        StructField("cumulative_shedding_opportunity_30d", DoubleType(), True),
        StructField("chronic_shedding_functional", DoubleType(), True),
        StructField("shedding_exceedance_count_7d", DoubleType(), True),

        # ── Climatology / anomaly ──────────────────────────────────────────
        StructField("shedding_anomaly", DoubleType(), True),
        StructField("shedding_percentile", DoubleType(), True),

        # ── Final index ────────────────────────────────────────────────────
        StructField("snow_shedding_support_index", DoubleType(), True),

        # ── Metadata ───────────────────────────────────────────────────────
        StructField("source_forcing", StringType(), False),
        StructField("quality_flag", BooleanType(), True),
        StructField("model_version", StringType(), False),
        StructField("config_version", StringType(), True),
        StructField("run_id", StringType(), False),
        StructField("confidence_score", DoubleType(), True),
        StructField("processing_timestamp", TimestampType(), False),
    ]),
)
