"""Gold output schema for the Line Slap Support Model (Section 5H).

Registered key: ``gold.grid_daily_line_slap_support``.
Delta target: ``adanexpr_glade_p.hazards.grid_daily_line_slap_support``.
"""

from __future__ import annotations

from pyspark.sql.types import (
    BooleanType, DoubleType, IntegerType, StringType,
    StructField, StructType, TimestampType,
)

from hazard_platform.schemas._registry import register


HAZARD_DAILY_LINE_SLAP_SUPPORT = register(
    "gold", "grid_daily_line_slap_support",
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
        StructField("antecedent_ice_state", DoubleType(), True),
        StructField("antecedent_snow_state", DoubleType(), True),
        StructField("recent_release_support", DoubleType(), True),
        StructField("release_transition_support", DoubleType(), True),
        StructField("asymmetric_loading_support", DoubleType(), True),
        StructField("dynamic_excitation_support", DoubleType(), True),
        StructField("rebound_opportunity_support", DoubleType(), True),
        StructField("line_slap_baseline", DoubleType(), True),
        StructField("line_slap_probability", DoubleType(), True),
        StructField("line_slap_intensity", DoubleType(), True),

        # ── Temporal features ──────────────────────────────────────────────
        StructField("cumulative_line_slap_opportunity_3d", DoubleType(), True),
        StructField("cumulative_line_slap_opportunity_7d", DoubleType(), True),
        StructField("cumulative_line_slap_opportunity_30d", DoubleType(), True),
        StructField("chronic_line_slap_functional", DoubleType(), True),
        StructField("line_slap_exceedance_count_7d", DoubleType(), True),

        # ── Climatology / anomaly ──────────────────────────────────────────
        StructField("line_slap_anomaly", DoubleType(), True),
        StructField("line_slap_percentile", DoubleType(), True),

        # ── Final index ────────────────────────────────────────────────────
        StructField("line_slap_support_index", DoubleType(), True),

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
