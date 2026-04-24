"""Schema contracts for thermal stress precursor tables."""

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

# ── Temperature forcing support ─────────────────────────────────────────────

SILVER_MIN_TEMPERATURE = register(
    "silver", "min_temperature", StructType([
        *_SPATIAL, *_TEMPORAL,
        StructField("date", DateType(), False),
        StructField("temperature_min_c", DoubleType(), True),
        *_PROV,
    ])
)

SILVER_MAX_TEMPERATURE = register(
    "silver", "max_temperature", StructType([
        *_SPATIAL, *_TEMPORAL,
        StructField("date", DateType(), False),
        StructField("temperature_max_c", DoubleType(), True),
        *_PROV,
    ])
)

SILVER_MEAN_TEMPERATURE = register(
    "silver", "mean_temperature", StructType([
        *_SPATIAL, *_TEMPORAL,
        StructField("date", DateType(), False),
        StructField("temperature_mean_c", DoubleType(), True),
        *_PROV,
    ])
)

# ── Radiation / atmospheric support ─────────────────────────────────────────

SILVER_THERMAL_RADIATION = register(
    "silver", "thermal_radiation", StructType([
        *_SPATIAL, *_TEMPORAL,
        StructField("date", DateType(), False),
        StructField("radiation_wm2", DoubleType(), True),
        *_PROV,
    ])
)

SILVER_THERMAL_HUMIDITY = register(
    "silver", "thermal_humidity_support", StructType([
        *_SPATIAL, *_TEMPORAL,
        StructField("date", DateType(), False),
        StructField("relative_humidity_mean_pct", DoubleType(), True),
        StructField("relative_humidity_min_pct", DoubleType(), True),
        StructField("relative_humidity_max_pct", DoubleType(), True),
        *_PROV,
    ])
)

SILVER_THERMAL_MIN_HUMIDITY = register(
    "silver", "thermal_min_humidity", StructType([
        *_SPATIAL, *_TEMPORAL,
        StructField("date", DateType(), False),
        StructField("relative_humidity_min_pct", DoubleType(), True),
        *_PROV,
    ])
)

SILVER_THERMAL_MAX_HUMIDITY = register(
    "silver", "thermal_max_humidity", StructType([
        *_SPATIAL, *_TEMPORAL,
        StructField("date", DateType(), False),
        StructField("relative_humidity_max_pct", DoubleType(), True),
        *_PROV,
    ])
)

SILVER_THERMAL_VPD = register(
    "silver", "thermal_vpd", StructType([
        *_SPATIAL, *_TEMPORAL,
        StructField("date", DateType(), False),
        StructField("vpd_kpa", DoubleType(), True),
        *_PROV,
    ])
)

# ── Derived thermal support ─────────────────────────────────────────────────

SILVER_DIURNAL_RANGE = register(
    "silver", "diurnal_temperature_range", StructType([
        *_SPATIAL, *_TEMPORAL,
        StructField("date", DateType(), False),
        StructField("diurnal_range_c", DoubleType(), True),
        *_PROV,
    ])
)

SILVER_HOT_DAY_THRESHOLD = register(
    "silver", "hot_day_threshold", StructType([
        *_SPATIAL, *_TEMPORAL,
        StructField("date", DateType(), False),
        StructField("is_hot_day", BooleanType(), True),
        StructField("is_extreme_hot_day", BooleanType(), True),
        *_PROV,
    ])
)

SILVER_FREEZE_THRESHOLD = register(
    "silver", "freeze_threshold", StructType([
        *_SPATIAL, *_TEMPORAL,
        StructField("date", DateType(), False),
        StructField("is_freeze_day", BooleanType(), True),
        StructField("is_hard_freeze_day", BooleanType(), True),
        *_PROV,
    ])
)

SILVER_THERMAL_CYCLE = register(
    "silver", "thermal_cycle", StructType([
        *_SPATIAL, *_TEMPORAL,
        StructField("date", DateType(), False),
        StructField("freeze_thaw_cycle", BooleanType(), True),
        StructField("diurnal_range_c", DoubleType(), True),
        *_PROV,
    ])
)

SILVER_HEATING_DEGREE = register(
    "silver", "heating_degree", StructType([
        *_SPATIAL, *_TEMPORAL,
        StructField("date", DateType(), False),
        StructField("hdd", DoubleType(), True),
        *_PROV,
    ])
)

SILVER_COOLING_DEGREE = register(
    "silver", "cooling_degree", StructType([
        *_SPATIAL, *_TEMPORAL,
        StructField("date", DateType(), False),
        StructField("cdd", DoubleType(), True),
        *_PROV,
    ])
)

SILVER_SOLAR_THERMAL_LOADING = register(
    "silver", "solar_thermal_loading", StructType([
        *_SPATIAL, *_TEMPORAL,
        StructField("date", DateType(), False),
        StructField("solar_thermal_loading_index", DoubleType(), True),
        *_PROV,
    ])
)

SILVER_THERMAL_FAVORABILITY_BASELINE = register(
    "silver", "thermal_favorability_baseline", StructType([
        *_SPATIAL, *_TEMPORAL,
        StructField("date", DateType(), False),
        StructField("thermal_favorability_index", DoubleType(), True),
        *_PROV,
    ])
)

# ── Climatology / baseline support ──────────────────────────────────────────

SILVER_TEMPERATURE_CLIMATOLOGY = register(
    "silver", "temperature_climatology", StructType([
        *_SPATIAL,
        StructField("period_type", StringType(), False),
        StructField("period_value", StringType(), False),
        StructField("mean_temperature_c", DoubleType(), True),
        StructField("mean_tmin_c", DoubleType(), True),
        StructField("mean_tmax_c", DoubleType(), True),
        StructField("mean_diurnal_range_c", DoubleType(), True),
        *_PROV,
    ])
)

SILVER_TEMPERATURE_PERCENTILES = register(
    "silver", "temperature_percentiles", StructType([
        *_SPATIAL,
        StructField("period_type", StringType(), False),
        StructField("period_value", StringType(), False),
        StructField("p1_tmean_c", DoubleType(), True),
        StructField("p5_tmean_c", DoubleType(), True),
        StructField("p10_tmean_c", DoubleType(), True),
        StructField("p25_tmean_c", DoubleType(), True),
        StructField("p50_tmean_c", DoubleType(), True),
        StructField("p75_tmean_c", DoubleType(), True),
        StructField("p90_tmean_c", DoubleType(), True),
        StructField("p95_tmean_c", DoubleType(), True),
        StructField("p99_tmean_c", DoubleType(), True),
        *_PROV,
    ])
)

SILVER_HEAT_THRESHOLD_BASELINE = register(
    "silver", "heat_threshold_baseline", StructType([
        *_SPATIAL,
        StructField("period_type", StringType(), False),
        StructField("period_value", StringType(), False),
        StructField("mean_hot_day_count", DoubleType(), True),
        StructField("mean_extreme_hot_count", DoubleType(), True),
        StructField("mean_cdd", DoubleType(), True),
        *_PROV,
    ])
)

SILVER_COLD_THRESHOLD_BASELINE = register(
    "silver", "cold_threshold_baseline", StructType([
        *_SPATIAL,
        StructField("period_type", StringType(), False),
        StructField("period_value", StringType(), False),
        StructField("mean_freeze_day_count", DoubleType(), True),
        StructField("mean_hard_freeze_count", DoubleType(), True),
        StructField("mean_hdd", DoubleType(), True),
        *_PROV,
    ])
)

SILVER_THERMAL_CYCLE_CLIMATOLOGY = register(
    "silver", "thermal_cycle_climatology", StructType([
        *_SPATIAL,
        StructField("period_type", StringType(), False),
        StructField("period_value", StringType(), False),
        StructField("mean_freeze_thaw_cycles", DoubleType(), True),
        StructField("mean_diurnal_range_c", DoubleType(), True),
        *_PROV,
    ])
)

# ── Forecast interfaces ─────────────────────────────────────────────────────

SILVER_FORECAST_THERMAL_TEMP = register(
    "silver", "forecast_thermal_temperature", StructType([
        *_SPATIAL,
        StructField("forecast_issue_time", TimestampType(), False),
        StructField("forecast_valid_time", TimestampType(), False),
        StructField("forecast_horizon_hours", IntegerType(), False),
        StructField("forecast_temperature_min_c", DoubleType(), True),
        StructField("forecast_temperature_max_c", DoubleType(), True),
        StructField("forecast_temperature_mean_c", DoubleType(), True),
        *_PROV,
    ])
)

SILVER_FORECAST_THERMAL_RAD = register(
    "silver", "forecast_thermal_radiation", StructType([
        *_SPATIAL,
        StructField("forecast_issue_time", TimestampType(), False),
        StructField("forecast_valid_time", TimestampType(), False),
        StructField("forecast_horizon_hours", IntegerType(), False),
        StructField("forecast_radiation_wm2", DoubleType(), True),
        *_PROV,
    ])
)

SILVER_FORECAST_THERMAL_HUM = register(
    "silver", "forecast_thermal_humidity", StructType([
        *_SPATIAL,
        StructField("forecast_issue_time", TimestampType(), False),
        StructField("forecast_valid_time", TimestampType(), False),
        StructField("forecast_horizon_hours", IntegerType(), False),
        StructField("forecast_humidity_pct", DoubleType(), True),
        *_PROV,
    ])
)

SILVER_FORECAST_THERMAL_VPD = register(
    "silver", "forecast_thermal_vpd", StructType([
        *_SPATIAL,
        StructField("forecast_issue_time", TimestampType(), False),
        StructField("forecast_valid_time", TimestampType(), False),
        StructField("forecast_horizon_hours", IntegerType(), False),
        StructField("forecast_vpd_kpa", DoubleType(), True),
        *_PROV,
    ])
)

# ── QA / metadata ───────────────────────────────────────────────────────────

GOLD_THERMAL_SUPPORT_QUALITY = register(
    "gold", "thermal_support_quality_summary", StructType([
        StructField("table_name", StringType(), False),
        StructField("check_name", StringType(), False),
        StructField("passed", BooleanType(), False),
        StructField("message", StringType(), True),
        StructField("row_count", IntegerType(), True),
        StructField("run_timestamp", TimestampType(), False),
    ])
)

GOLD_TEMPERATURE_SUPPORT_QUALITY = register(
    "gold", "temperature_support_quality_summary", StructType([
        StructField("table_name", StringType(), False),
        StructField("check_name", StringType(), False),
        StructField("passed", BooleanType(), False),
        StructField("message", StringType(), True),
        StructField("row_count", IntegerType(), True),
        StructField("run_timestamp", TimestampType(), False),
    ])
)

GOLD_RADIATION_SUPPORT_QUALITY = register(
    "gold", "radiation_support_quality_summary", StructType([
        StructField("table_name", StringType(), False),
        StructField("check_name", StringType(), False),
        StructField("passed", BooleanType(), False),
        StructField("message", StringType(), True),
        StructField("row_count", IntegerType(), True),
        StructField("run_timestamp", TimestampType(), False),
    ])
)
