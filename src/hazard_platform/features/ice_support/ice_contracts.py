"""Schema contracts for ice accretion precursor tables."""

from __future__ import annotations

from pyspark.sql.types import (
    BooleanType,
    DateType,
    DoubleType,
    IntegerType,
    StringType,
    StructField,
    StructType,
    TimestampType,
)

from hazard_platform.schemas._registry import register

_SPATIAL = [
    StructField("h3_index_res9", StringType(), False),
    StructField("grid_cell_id", StringType(), False),
    StructField("h3_res7", StringType(), False),
    StructField("h3_res8", StringType(), False),
    StructField("centroid_lat", DoubleType(), False),
    StructField("centroid_lon", DoubleType(), False),
]
_TEMPORAL = [
    StructField("valid_from", DateType(), False),
    StructField("valid_to", DateType(), True),
]
_PROV = [
    StructField("_is_mock", BooleanType(), False),
    StructField("_harmonized_at", TimestampType(), False),
]

# ── Temperature forcing ─────────────────────────────────────────────────────

SILVER_ICE_MIN_TEMP = register("silver", "ice_min_temperature", StructType([
    *_SPATIAL, *_TEMPORAL, StructField("date", DateType(), False),
    StructField("temperature_min_c", DoubleType(), True), *_PROV,
]))

SILVER_ICE_MAX_TEMP = register("silver", "ice_max_temperature", StructType([
    *_SPATIAL, *_TEMPORAL, StructField("date", DateType(), False),
    StructField("temperature_max_c", DoubleType(), True), *_PROV,
]))

SILVER_ICE_MEAN_TEMP = register("silver", "ice_mean_temperature", StructType([
    *_SPATIAL, *_TEMPORAL, StructField("date", DateType(), False),
    StructField("temperature_mean_c", DoubleType(), True), *_PROV,
]))

# ── Precipitation / humidity / wetness ──────────────────────────────────────

SILVER_ICE_PRECIP = register("silver", "ice_precipitation", StructType([
    *_SPATIAL, *_TEMPORAL, StructField("date", DateType(), False),
    StructField("precipitation_mm", DoubleType(), True), *_PROV,
]))

SILVER_ICE_HUMIDITY = register("silver", "ice_humidity_support", StructType([
    *_SPATIAL, *_TEMPORAL, StructField("date", DateType(), False),
    StructField("relative_humidity_mean_pct", DoubleType(), True),
    StructField("relative_humidity_min_pct", DoubleType(), True),
    StructField("relative_humidity_max_pct", DoubleType(), True), *_PROV,
]))

SILVER_ICE_MIN_HUM = register("silver", "ice_min_humidity", StructType([
    *_SPATIAL, *_TEMPORAL, StructField("date", DateType(), False),
    StructField("relative_humidity_min_pct", DoubleType(), True), *_PROV,
]))

SILVER_ICE_MAX_HUM = register("silver", "ice_max_humidity", StructType([
    *_SPATIAL, *_TEMPORAL, StructField("date", DateType(), False),
    StructField("relative_humidity_max_pct", DoubleType(), True), *_PROV,
]))

SILVER_ICE_SPEC_HUM = register("silver", "ice_specific_humidity", StructType([
    *_SPATIAL, *_TEMPORAL, StructField("date", DateType(), False),
    StructField("specific_humidity_g_kg", DoubleType(), True), *_PROV,
]))

# ── Wind support ────────────────────────────────────────────────────────────

SILVER_ICE_WIND_SPEED = register("silver", "ice_wind_speed", StructType([
    *_SPATIAL, *_TEMPORAL, StructField("date", DateType(), False),
    StructField("wind_speed_mps", DoubleType(), True), *_PROV,
]))

SILVER_ICE_WIND_DIR = register("silver", "ice_wind_direction", StructType([
    *_SPATIAL, *_TEMPORAL, StructField("date", DateType(), False),
    StructField("wind_direction_deg", DoubleType(), True), *_PROV,
]))

SILVER_ICE_GUST = register("silver", "ice_gust_factor", StructType([
    *_SPATIAL, *_TEMPORAL, StructField("date", DateType(), False),
    StructField("gust_factor", DoubleType(), True), *_PROV,
]))

# ── Derived icing support ───────────────────────────────────────────────────

SILVER_FREEZING_OPP = register("silver", "freezing_opportunity", StructType([
    *_SPATIAL, *_TEMPORAL, StructField("date", DateType(), False),
    StructField("freezing_opportunity", DoubleType(), True),
    StructField("near_freezing_flag", BooleanType(), True), *_PROV,
]))

SILVER_NF_PRECIP = register("silver", "near_freezing_precipitation", StructType([
    *_SPATIAL, *_TEMPORAL, StructField("date", DateType(), False),
    StructField("near_freezing_precip_mm", DoubleType(), True), *_PROV,
]))

SILVER_WETNESS_RET = register("silver", "wetness_retention", StructType([
    *_SPATIAL, *_TEMPORAL, StructField("date", DateType(), False),
    StructField("wetness_retention_index", DoubleType(), True), *_PROV,
]))

SILVER_ICING_EFF = register("silver", "icing_efficiency", StructType([
    *_SPATIAL, *_TEMPORAL, StructField("date", DateType(), False),
    StructField("icing_efficiency", DoubleType(), True), *_PROV,
]))

SILVER_PRECIP_LIQ = register("silver", "precip_liquid_equivalent", StructType([
    *_SPATIAL, *_TEMPORAL, StructField("date", DateType(), False),
    StructField("liquid_equivalent_mm", DoubleType(), True),
    StructField("rain_fraction", DoubleType(), True),
    StructField("snow_fraction", DoubleType(), True),
    StructField("freezing_rain_fraction", DoubleType(), True), *_PROV,
]))

SILVER_ICING_BASELINE = register("silver", "icing_favorability_baseline", StructType([
    *_SPATIAL, *_TEMPORAL, StructField("date", DateType(), False),
    StructField("icing_baseline_index", DoubleType(), True), *_PROV,
]))

# ── Climatology / baseline ──────────────────────────────────────────────────

SILVER_ICING_CLIM = register("silver", "icing_climatology", StructType([
    *_SPATIAL, StructField("period_type", StringType(), False),
    StructField("period_value", StringType(), False),
    StructField("mean_icing_baseline", DoubleType(), True),
    StructField("mean_freezing_days", DoubleType(), True),
    StructField("mean_icing_precip_mm", DoubleType(), True), *_PROV,
]))

SILVER_ICING_PCTILES = register("silver", "icing_percentiles", StructType([
    *_SPATIAL, StructField("period_type", StringType(), False),
    StructField("period_value", StringType(), False),
    StructField("p10_icing_baseline", DoubleType(), True),
    StructField("p50_icing_baseline", DoubleType(), True),
    StructField("p90_icing_baseline", DoubleType(), True),
    StructField("p95_icing_baseline", DoubleType(), True),
    StructField("p99_icing_baseline", DoubleType(), True), *_PROV,
]))

SILVER_FREEZING_BASE = register("silver", "freezing_baseline", StructType([
    *_SPATIAL, StructField("period_type", StringType(), False),
    StructField("period_value", StringType(), False),
    StructField("mean_freeze_opportunity", DoubleType(), True),
    StructField("mean_near_freeze_precip_mm", DoubleType(), True), *_PROV,
]))

SILVER_PHASE_THRESH = register("silver", "precipitation_phase_threshold", StructType([
    *_SPATIAL, StructField("rain_threshold_c", DoubleType(), True),
    StructField("snow_threshold_c", DoubleType(), True),
    StructField("mixed_band_width_c", DoubleType(), True), *_PROV,
]))

SILVER_ICING_THRESH = register("silver", "icing_threshold", StructType([
    *_SPATIAL, StructField("exposure_regime", StringType(), False),
    StructField("icing_efficiency_threshold", DoubleType(), True),
    StructField("freezing_opportunity_threshold", DoubleType(), True),
    StructField("icing_baseline_threshold", DoubleType(), True), *_PROV,
]))

# ── Forecast interfaces ─────────────────────────────────────────────────────

SILVER_FC_ICE_TEMP = register("silver", "forecast_ice_temperature", StructType([
    *_SPATIAL, StructField("forecast_issue_time", TimestampType(), False),
    StructField("forecast_valid_time", TimestampType(), False),
    StructField("forecast_horizon_hours", IntegerType(), False),
    StructField("forecast_temperature_mean_c", DoubleType(), True), *_PROV,
]))

SILVER_FC_ICE_PRECIP = register("silver", "forecast_ice_precipitation", StructType([
    *_SPATIAL, StructField("forecast_issue_time", TimestampType(), False),
    StructField("forecast_valid_time", TimestampType(), False),
    StructField("forecast_horizon_hours", IntegerType(), False),
    StructField("forecast_precipitation_mm", DoubleType(), True), *_PROV,
]))

SILVER_FC_ICE_HUM = register("silver", "forecast_ice_humidity", StructType([
    *_SPATIAL, StructField("forecast_issue_time", TimestampType(), False),
    StructField("forecast_valid_time", TimestampType(), False),
    StructField("forecast_horizon_hours", IntegerType(), False),
    StructField("forecast_humidity_pct", DoubleType(), True), *_PROV,
]))

SILVER_FC_ICE_WIND = register("silver", "forecast_ice_wind", StructType([
    *_SPATIAL, StructField("forecast_issue_time", TimestampType(), False),
    StructField("forecast_valid_time", TimestampType(), False),
    StructField("forecast_horizon_hours", IntegerType(), False),
    StructField("forecast_wind_speed_mps", DoubleType(), True), *_PROV,
]))

# ── QA / metadata ───────────────────────────────────────────────────────────

GOLD_ICING_QA = register("gold", "icing_support_quality_summary", StructType([
    StructField("table_name", StringType(), False),
    StructField("check_name", StringType(), False),
    StructField("passed", BooleanType(), False),
    StructField("message", StringType(), True),
    StructField("row_count", IntegerType(), True),
    StructField("run_timestamp", TimestampType(), False),
]))

GOLD_ICE_TEMP_QA = register("gold", "ice_temperature_support_quality_summary", StructType([
    StructField("table_name", StringType(), False),
    StructField("check_name", StringType(), False),
    StructField("passed", BooleanType(), False),
    StructField("message", StringType(), True),
    StructField("row_count", IntegerType(), True),
    StructField("run_timestamp", TimestampType(), False),
]))

GOLD_ICE_PRECIP_QA = register("gold", "ice_precipitation_support_quality_summary", StructType([
    StructField("table_name", StringType(), False),
    StructField("check_name", StringType(), False),
    StructField("passed", BooleanType(), False),
    StructField("message", StringType(), True),
    StructField("row_count", IntegerType(), True),
    StructField("run_timestamp", TimestampType(), False),
]))
