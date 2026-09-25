"""Output schema for the Thermal Sag Support hazard model.

Registered key: ``gold.grid_daily_thermal_sag``. Mirrors the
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

HAZARD_DAILY_THERMAL_SAG = register(
    "gold",
    "grid_daily_thermal_sag",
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
        StructField("max_temperature", DoubleType(), True),
        StructField("mean_temperature", DoubleType(), True),
        StructField("wind_speed_mps", DoubleType(), True),
        StructField("wind_direction_deg", DoubleType(), True),
        StructField("radiation_wm2", DoubleType(), True),
        StructField("current_a", DoubleType(), True),
        # Heat balance
        StructField("wind_direction_factor", DoubleType(), True),
        StructField("calm_index", DoubleType(), True),
        StructField("conductor_temperature_c", DoubleType(), True),
        StructField("conductor_temperature_rise_c", DoubleType(), True),
        StructField("heat_balance_residual_w_m", DoubleType(), True),
        StructField("convective_cooling_w_m", DoubleType(), True),
        StructField("radiative_cooling_w_m", DoubleType(), True),
        StructField("solar_heat_gain_w_m", DoubleType(), True),
        StructField("joule_heating_w_m", DoubleType(), True),
        # Sag and clearance
        StructField("thermal_elongation", DoubleType(), True),
        StructField("sag_m", DoubleType(), True),
        StructField("sag_increase_m", DoubleType(), True),
        StructField("ground_clearance_m", DoubleType(), True),
        StructField("clearance_margin_m", DoubleType(), True),
        StructField("clearance_violation_risk", DoubleType(), True),
        StructField("sag_exceedance_days_30d", DoubleType(), True),
        # Composite + temporal
        StructField("thermal_sag_favorability", DoubleType(), True),
        StructField("chronic_sag_functional", DoubleType(), True),
        # Climatology
        StructField("thermal_sag_climatology_mean", DoubleType(), True),
        StructField("thermal_sag_anomaly", DoubleType(), True),
        StructField("thermal_sag_anomaly_normalized", DoubleType(), True),
        StructField("thermal_sag_percentile", DoubleType(), True),
        # Support passthrough
        StructField("span_m", DoubleType(), True),
        StructField("attachment_height_m", DoubleType(), True),
        StructField("design_clearance_m", DoubleType(), True),
        StructField("conductor_diameter_m", DoubleType(), True),
        StructField("line_bearing_deg", DoubleType(), True),
        # Hazard index
        StructField("thermal_sag_hazard_index", DoubleType(), True),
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

__all__ = ["HAZARD_DAILY_THERMAL_SAG"]
