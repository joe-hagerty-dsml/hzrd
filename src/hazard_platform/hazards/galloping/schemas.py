"""Output schema for the Galloping Support hazard model.

Registered key: ``gold.grid_daily_galloping``. Mirrors the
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

HAZARD_DAILY_GALLOPING = register(
    "gold",
    "grid_daily_galloping",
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
        # Inputs
        StructField("mean_temperature", DoubleType(), True),
        StructField("wind_speed_mps", DoubleType(), True),
        StructField("wind_direction_deg", DoubleType(), True),
        StructField("ice_load_proxy", DoubleType(), True),
        # Ice deposit shape
        StructField("near_freezing_support", DoubleType(), True),
        StructField("ice_eccentricity", DoubleType(), True),
        StructField("den_hartog_margin", DoubleType(), True),
        StructField("aerodynamic_instability", DoubleType(), True),
        StructField("ice_presence", DoubleType(), True),
        # Wind excitation
        StructField("crosswind_mps", DoubleType(), True),
        StructField("galloping_wind_window", DoubleType(), True),
        StructField("wind_shelter", DoubleType(), True),
        # Onset, amplitude, contact
        StructField("galloping_onset", DoubleType(), True),
        StructField("galloping_amplitude_m", DoubleType(), True),
        StructField("phase_contact_risk", DoubleType(), True),
        StructField("galloping_episode_days_30d", DoubleType(), True),
        # Composite + temporal
        StructField("galloping_favorability", DoubleType(), True),
        StructField("chronic_galloping_functional", DoubleType(), True),
        # Climatology
        StructField("galloping_climatology_mean", DoubleType(), True),
        StructField("galloping_anomaly", DoubleType(), True),
        StructField("galloping_anomaly_normalized", DoubleType(), True),
        StructField("galloping_percentile", DoubleType(), True),
        # Support passthrough
        StructField("span_m", DoubleType(), True),
        StructField("sag_fraction", DoubleType(), True),
        StructField("phase_spacing_m", DoubleType(), True),
        StructField("line_bearing_deg", DoubleType(), True),
        # Hazard index
        StructField("galloping_hazard_index", DoubleType(), True),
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

__all__ = ["HAZARD_DAILY_GALLOPING"]
