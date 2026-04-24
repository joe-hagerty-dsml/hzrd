"""Schema contracts for wet snow accretion precursor tables."""

from __future__ import annotations

from pyspark.sql.types import (
    BooleanType, DateType, DoubleType, IntegerType, StringType,
    StructField, StructType, TimestampType,
)
from hazard_platform.schemas._registry import register

_S = [
    StructField("h3_index_res9", StringType(), False),
    StructField("grid_cell_id", StringType(), False),
    StructField("h3_res7", StringType(), False),
    StructField("h3_res8", StringType(), False),
    StructField("centroid_lat", DoubleType(), False),
    StructField("centroid_lon", DoubleType(), False),
]
_T = [StructField("valid_from", DateType(), False), StructField("valid_to", DateType(), True)]
_P = [StructField("_is_mock", BooleanType(), False), StructField("_harmonized_at", TimestampType(), False)]

# ── Source forcing ──────────────────────────────────────────────────────────
SILVER_SNOW_MIN_TEMP = register("silver", "snow_min_temperature", StructType([*_S, *_T, StructField("date", DateType(), False), StructField("temperature_min_c", DoubleType(), True), *_P]))
SILVER_SNOW_MAX_TEMP = register("silver", "snow_max_temperature", StructType([*_S, *_T, StructField("date", DateType(), False), StructField("temperature_max_c", DoubleType(), True), *_P]))
SILVER_SNOW_MEAN_TEMP = register("silver", "snow_mean_temperature", StructType([*_S, *_T, StructField("date", DateType(), False), StructField("temperature_mean_c", DoubleType(), True), *_P]))
SILVER_SNOW_PRECIP = register("silver", "snow_precipitation", StructType([*_S, *_T, StructField("date", DateType(), False), StructField("precipitation_mm", DoubleType(), True), *_P]))
SILVER_SNOW_HUMIDITY = register("silver", "snow_humidity_support", StructType([*_S, *_T, StructField("date", DateType(), False), StructField("relative_humidity_mean_pct", DoubleType(), True), StructField("relative_humidity_min_pct", DoubleType(), True), StructField("relative_humidity_max_pct", DoubleType(), True), *_P]))
SILVER_SNOW_SPEC_HUM = register("silver", "snow_specific_humidity", StructType([*_S, *_T, StructField("date", DateType(), False), StructField("specific_humidity_g_kg", DoubleType(), True), *_P]))
SILVER_SNOW_WIND_SPD = register("silver", "snow_wind_speed", StructType([*_S, *_T, StructField("date", DateType(), False), StructField("wind_speed_mps", DoubleType(), True), *_P]))
SILVER_SNOW_WIND_DIR = register("silver", "snow_wind_direction", StructType([*_S, *_T, StructField("date", DateType(), False), StructField("wind_direction_deg", DoubleType(), True), *_P]))
SILVER_SNOW_RADIATION = register("silver", "snow_radiation", StructType([*_S, *_T, StructField("date", DateType(), False), StructField("radiation_wm2", DoubleType(), True), *_P]))

# ── Derived snow support ────────────────────────────────────────────────────
SILVER_WET_SNOW_TEMP = register("silver", "wet_snow_temperature_support", StructType([*_S, *_T, StructField("date", DateType(), False), StructField("wet_snow_temp_band", DoubleType(), True), *_P]))
SILVER_PRECIP_PHASE = register("silver", "snow_precip_phase_support", StructType([*_S, *_T, StructField("date", DateType(), False), StructField("snow_fraction", DoubleType(), True), StructField("rain_fraction", DoubleType(), True), *_P]))
SILVER_WET_SNOW_PRECIP = register("silver", "wet_snow_precip_support", StructType([*_S, *_T, StructField("date", DateType(), False), StructField("wet_snow_precip_mm", DoubleType(), True), *_P]))
SILVER_STICKING_EFF = register("silver", "snow_sticking_efficiency_support", StructType([*_S, *_T, StructField("date", DateType(), False), StructField("sticking_efficiency", DoubleType(), True), *_P]))
SILVER_SNOW_WETNESS_RET = register("silver", "snow_wetness_retention_support", StructType([*_S, *_T, StructField("date", DateType(), False), StructField("wetness_retention", DoubleType(), True), *_P]))
SILVER_RADIAL_BASELINE = register("silver", "radial_snow_baseline_support", StructType([*_S, *_T, StructField("date", DateType(), False), StructField("radial_snow_baseline", DoubleType(), True), *_P]))
SILVER_SNOW_DENSITY = register("silver", "snow_density_support", StructType([*_S, *_T, StructField("date", DateType(), False), StructField("snow_density_kg_m3", DoubleType(), True), *_P]))

# ── Climatology ─────────────────────────────────────────────────────────────
SILVER_SNOW_CLIM = register("silver", "snow_climatology", StructType([*_S, StructField("period_type", StringType(), False), StructField("period_value", StringType(), False), StructField("mean_radial_baseline", DoubleType(), True), StructField("mean_wet_snow_precip_mm", DoubleType(), True), *_P]))
SILVER_SNOW_PCTILES = register("silver", "snow_percentiles", StructType([*_S, StructField("period_type", StringType(), False), StructField("period_value", StringType(), False), StructField("p50_radial_baseline", DoubleType(), True), StructField("p90_radial_baseline", DoubleType(), True), StructField("p95_radial_baseline", DoubleType(), True), *_P]))
SILVER_SNOW_THRESH = register("silver", "snow_threshold_support", StructType([*_S, StructField("exposure_regime", StringType(), False), StructField("sticking_threshold", DoubleType(), True), StructField("baseline_threshold", DoubleType(), True), *_P]))

# ── Forecast ────────────────────────────────────────────────────────────────
SILVER_FC_SNOW_TEMP = register("silver", "forecast_snow_temperature", StructType([*_S, StructField("forecast_issue_time", TimestampType(), False), StructField("forecast_valid_time", TimestampType(), False), StructField("forecast_horizon_hours", IntegerType(), False), StructField("forecast_temperature_mean_c", DoubleType(), True), *_P]))
SILVER_FC_SNOW_PRECIP = register("silver", "forecast_snow_precipitation", StructType([*_S, StructField("forecast_issue_time", TimestampType(), False), StructField("forecast_valid_time", TimestampType(), False), StructField("forecast_horizon_hours", IntegerType(), False), StructField("forecast_precipitation_mm", DoubleType(), True), *_P]))
SILVER_FC_SNOW_HUM = register("silver", "forecast_snow_humidity", StructType([*_S, StructField("forecast_issue_time", TimestampType(), False), StructField("forecast_valid_time", TimestampType(), False), StructField("forecast_horizon_hours", IntegerType(), False), StructField("forecast_humidity_pct", DoubleType(), True), *_P]))
SILVER_FC_SNOW_WIND = register("silver", "forecast_snow_wind", StructType([*_S, StructField("forecast_issue_time", TimestampType(), False), StructField("forecast_valid_time", TimestampType(), False), StructField("forecast_horizon_hours", IntegerType(), False), StructField("forecast_wind_speed_mps", DoubleType(), True), *_P]))
SILVER_FC_SNOW_RAD = register("silver", "forecast_snow_radiation", StructType([*_S, StructField("forecast_issue_time", TimestampType(), False), StructField("forecast_valid_time", TimestampType(), False), StructField("forecast_horizon_hours", IntegerType(), False), StructField("forecast_radiation_wm2", DoubleType(), True), *_P]))

# ── QA ──────────────────────────────────────────────────────────────────────
GOLD_SNOW_QA = register("gold", "snow_support_quality_summary", StructType([
    StructField("table_name", StringType(), False), StructField("check_name", StringType(), False),
    StructField("passed", BooleanType(), False), StructField("message", StringType(), True),
    StructField("row_count", IntegerType(), True), StructField("run_timestamp", TimestampType(), False),
]))
