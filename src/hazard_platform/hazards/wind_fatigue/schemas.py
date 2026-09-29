"""Output schema for the Wind-Induced Fatigue Support hazard model.

Registered key: ``gold.grid_daily_wind_fatigue``. Mirrors the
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

HAZARD_DAILY_WIND_FATIGUE = register(
    "gold",
    "grid_daily_wind_fatigue",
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
        StructField("wind_speed_std_3d", DoubleType(), True),
        # Flow character
        StructField("turbulence_intensity", DoubleType(), True),
        StructField("turbulence_suppression", DoubleType(), True),
        StructField("aeolian_wind_window", DoubleType(), True),
        StructField("steadiness", DoubleType(), True),
        # Conductor response
        StructField("vortex_shedding_frequency_hz", DoubleType(), True),
        StructField("tension_factor", DoubleType(), True),
        StructField("vibration_amplitude_ratio", DoubleType(), True),
        StructField("bending_strain_ue", DoubleType(), True),
        StructField("cycles_per_day", DoubleType(), True),
        StructField("above_endurance_limit", BooleanType(), True),
        StructField("endurance_exceedance_days_30d", DoubleType(), True),
        # Damage
        StructField("daily_damage_increment", DoubleType(), True),
        StructField("cumulative_fatigue_damage", DoubleType(), True),
        StructField("remaining_life_fraction", DoubleType(), True),
        # Composite + temporal
        StructField("wind_fatigue_favorability", DoubleType(), True),
        StructField("chronic_fatigue_functional", DoubleType(), True),
        # Climatology
        StructField("wind_fatigue_climatology_mean", DoubleType(), True),
        StructField("wind_fatigue_anomaly", DoubleType(), True),
        StructField("wind_fatigue_anomaly_normalized", DoubleType(), True),
        StructField("wind_fatigue_percentile", DoubleType(), True),
        # Support passthrough
        StructField("conductor_diameter_m", DoubleType(), True),
        StructField("damping_index", DoubleType(), True),
        StructField("z0_m", DoubleType(), True),
        # Hazard index
        StructField("wind_fatigue_hazard_index", DoubleType(), True),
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

__all__ = ["HAZARD_DAILY_WIND_FATIGUE"]
