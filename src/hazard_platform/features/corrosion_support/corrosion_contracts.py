"""Schema contracts for atmospheric corrosion precursor tables.

Registers all silver-level source-support and derived corrosion support schemas.
"""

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

# ── Chemistry / deposition support ──────────────────────────────────────────

SILVER_CHLORIDE_DRY_DEPOSITION = register(
    "silver", "chloride_dry_deposition", StructType([
        *_SPATIAL, *_TEMPORAL,
        StructField("date", DateType(), False),
        StructField("chloride_dry_mg_m2_day", DoubleType(), True),
        *_PROV,
    ])
)

SILVER_CHLORIDE_WET_DEPOSITION = register(
    "silver", "chloride_wet_deposition", StructType([
        *_SPATIAL, *_TEMPORAL,
        StructField("date", DateType(), False),
        StructField("chloride_wet_mg_m2_day", DoubleType(), True),
        *_PROV,
    ])
)

SILVER_CHLORIDE_TOTAL_DEPOSITION = register(
    "silver", "chloride_total_deposition", StructType([
        *_SPATIAL, *_TEMPORAL,
        StructField("date", DateType(), False),
        StructField("chloride_total_mg_m2_day", DoubleType(), True),
        *_PROV,
    ])
)

SILVER_CHLORIDE_CONCENTRATION = register(
    "silver", "chloride_concentration", StructType([
        *_SPATIAL, *_TEMPORAL,
        StructField("date", DateType(), False),
        StructField("chloride_concentration_mg_l", DoubleType(), True),
        *_PROV,
    ])
)

SILVER_SULFUR_DIOXIDE_DRY_DEPOSITION = register(
    "silver", "sulfur_dioxide_dry_deposition", StructType([
        *_SPATIAL, *_TEMPORAL,
        StructField("date", DateType(), False),
        StructField("sulfur_dry_mg_m2_day", DoubleType(), True),
        *_PROV,
    ])
)

SILVER_SULFUR_NITROGEN_WET_DEPOSITION = register(
    "silver", "sulfur_nitrogen_wet_deposition", StructType([
        *_SPATIAL, *_TEMPORAL,
        StructField("date", DateType(), False),
        StructField("sulfur_nitrogen_wet_mg_m2_day", DoubleType(), True),
        *_PROV,
    ])
)

# ── Meteorological wetness support ──────────────────────────────────────────

SILVER_HUMIDITY_SUPPORT = register(
    "silver", "humidity_support", StructType([
        *_SPATIAL, *_TEMPORAL,
        StructField("date", DateType(), False),
        StructField("relative_humidity_mean_pct", DoubleType(), True),
        StructField("relative_humidity_min_pct", DoubleType(), True),
        StructField("relative_humidity_max_pct", DoubleType(), True),
        *_PROV,
    ])
)

SILVER_MIN_HUMIDITY = register(
    "silver", "min_humidity", StructType([
        *_SPATIAL, *_TEMPORAL,
        StructField("date", DateType(), False),
        StructField("relative_humidity_min_pct", DoubleType(), True),
        *_PROV,
    ])
)

SILVER_MAX_HUMIDITY = register(
    "silver", "max_humidity", StructType([
        *_SPATIAL, *_TEMPORAL,
        StructField("date", DateType(), False),
        StructField("relative_humidity_max_pct", DoubleType(), True),
        *_PROV,
    ])
)

SILVER_SPECIFIC_HUMIDITY = register(
    "silver", "specific_humidity", StructType([
        *_SPATIAL, *_TEMPORAL,
        StructField("date", DateType(), False),
        StructField("specific_humidity_g_kg", DoubleType(), True),
        *_PROV,
    ])
)

SILVER_CORROSION_PRECIPITATION = register(
    "silver", "corrosion_precipitation", StructType([
        *_SPATIAL, *_TEMPORAL,
        StructField("date", DateType(), False),
        StructField("precipitation_mm", DoubleType(), True),
        *_PROV,
    ])
)

SILVER_CORROSION_TEMPERATURE = register(
    "silver", "corrosion_temperature", StructType([
        *_SPATIAL, *_TEMPORAL,
        StructField("date", DateType(), False),
        StructField("temperature_min_c", DoubleType(), True),
        StructField("temperature_max_c", DoubleType(), True),
        StructField("temperature_mean_c", DoubleType(), True),
        *_PROV,
    ])
)

SILVER_CORROSION_RADIATION = register(
    "silver", "corrosion_radiation", StructType([
        *_SPATIAL, *_TEMPORAL,
        StructField("date", DateType(), False),
        StructField("radiation_wm2", DoubleType(), True),
        *_PROV,
    ])
)

# ── Coastal / marine support ────────────────────────────────────────────────

SILVER_DISTANCE_TO_COAST = register(
    "silver", "distance_to_coast", StructType([
        *_SPATIAL, *_TEMPORAL,
        StructField("distance_to_coast_km", DoubleType(), True),
        *_PROV,
    ])
)

SILVER_MARINE_EXPOSURE_SUPPORT = register(
    "silver", "marine_exposure_support", StructType([
        *_SPATIAL, *_TEMPORAL,
        StructField("marine_exposure_index", DoubleType(), True),
        *_PROV,
    ])
)

SILVER_SALT_SPRAY_SUPPORT = register(
    "silver", "salt_spray_support", StructType([
        *_SPATIAL, *_TEMPORAL,
        StructField("salt_spray_index", DoubleType(), True),
        *_PROV,
    ])
)

SILVER_OPEN_WATER_ADJACENCY = register(
    "silver", "open_water_adjacency", StructType([
        *_SPATIAL, *_TEMPORAL,
        StructField("open_water_adjacency_index", DoubleType(), True),
        *_PROV,
    ])
)

# ── Derived corrosion support ───────────────────────────────────────────────

SILVER_TIME_OF_WETNESS_SUPPORT = register(
    "silver", "time_of_wetness_support", StructType([
        *_SPATIAL, *_TEMPORAL,
        StructField("date", DateType(), False),
        StructField("tow_fraction", DoubleType(), True),
        StructField("tow_class", StringType(), True),
        *_PROV,
    ])
)

SILVER_WET_DRY_CYCLE_SUPPORT = register(
    "silver", "wet_dry_cycle_support", StructType([
        *_SPATIAL, *_TEMPORAL,
        StructField("date", DateType(), False),
        StructField("wet_dry_cycle_count_30d", IntegerType(), True),
        StructField("wet_state", BooleanType(), True),
        *_PROV,
    ])
)

SILVER_CHLORIDE_LOADING_INDEX = register(
    "silver", "chloride_loading_index", StructType([
        *_SPATIAL, *_TEMPORAL,
        StructField("date", DateType(), False),
        StructField("chloride_loading_index", DoubleType(), True),
        StructField("chloride_exposure_regime", StringType(), True),
        *_PROV,
    ])
)

SILVER_SULFUR_LOADING_INDEX = register(
    "silver", "sulfur_loading_index", StructType([
        *_SPATIAL, *_TEMPORAL,
        StructField("date", DateType(), False),
        StructField("sulfur_loading_index", DoubleType(), True),
        StructField("sulfur_exposure_regime", StringType(), True),
        *_PROV,
    ])
)

SILVER_MARINE_CHLORIDE_SUPPORT = register(
    "silver", "marine_chloride_support", StructType([
        *_SPATIAL, *_TEMPORAL,
        StructField("date", DateType(), False),
        StructField("marine_chloride_index", DoubleType(), True),
        *_PROV,
    ])
)

SILVER_CORROSION_POTENTIAL_BASELINE = register(
    "silver", "corrosion_potential_baseline", StructType([
        *_SPATIAL, *_TEMPORAL,
        StructField("date", DateType(), False),
        StructField("corrosion_baseline_index", DoubleType(), True),
        StructField("corrosivity_category", StringType(), True),
        *_PROV,
    ])
)

# ── Climatology / baseline support ──────────────────────────────────────────

SILVER_CHLORIDE_CLIMATOLOGY = register(
    "silver", "chloride_climatology", StructType([
        *_SPATIAL,
        StructField("period_type", StringType(), False),
        StructField("period_value", StringType(), False),
        StructField("mean_chloride_loading", DoubleType(), True),
        StructField("p10_chloride_loading", DoubleType(), True),
        StructField("p25_chloride_loading", DoubleType(), True),
        StructField("p50_chloride_loading", DoubleType(), True),
        StructField("p75_chloride_loading", DoubleType(), True),
        StructField("p90_chloride_loading", DoubleType(), True),
        StructField("p95_chloride_loading", DoubleType(), True),
        StructField("p99_chloride_loading", DoubleType(), True),
        *_PROV,
    ])
)

SILVER_SULFUR_CLIMATOLOGY = register(
    "silver", "sulfur_climatology", StructType([
        *_SPATIAL,
        StructField("period_type", StringType(), False),
        StructField("period_value", StringType(), False),
        StructField("mean_sulfur_loading", DoubleType(), True),
        StructField("p50_sulfur_loading", DoubleType(), True),
        StructField("p90_sulfur_loading", DoubleType(), True),
        StructField("p95_sulfur_loading", DoubleType(), True),
        *_PROV,
    ])
)

SILVER_WETNESS_CLIMATOLOGY = register(
    "silver", "wetness_climatology", StructType([
        *_SPATIAL,
        StructField("period_type", StringType(), False),
        StructField("period_value", StringType(), False),
        StructField("mean_tow_fraction", DoubleType(), True),
        StructField("p50_tow_fraction", DoubleType(), True),
        StructField("p90_tow_fraction", DoubleType(), True),
        StructField("mean_wet_dry_cycles", DoubleType(), True),
        *_PROV,
    ])
)

SILVER_CORROSION_PERCENTILES = register(
    "silver", "corrosion_percentiles", StructType([
        *_SPATIAL,
        StructField("period_type", StringType(), False),
        StructField("period_value", StringType(), False),
        StructField("mean_corrosion_baseline", DoubleType(), True),
        StructField("p50_corrosion_baseline", DoubleType(), True),
        StructField("p75_corrosion_baseline", DoubleType(), True),
        StructField("p90_corrosion_baseline", DoubleType(), True),
        StructField("p95_corrosion_baseline", DoubleType(), True),
        StructField("p99_corrosion_baseline", DoubleType(), True),
        *_PROV,
    ])
)

SILVER_CORROSION_THRESHOLD_SUPPORT = register(
    "silver", "corrosion_threshold_support", StructType([
        *_SPATIAL,
        StructField("exposure_regime", StringType(), False),
        StructField("tow_threshold", DoubleType(), True),
        StructField("chloride_threshold", DoubleType(), True),
        StructField("sulfur_threshold", DoubleType(), True),
        StructField("corrosion_baseline_threshold", DoubleType(), True),
        *_PROV,
    ])
)

# ── Forecast interfaces ─────────────────────────────────────────────────────

SILVER_FORECAST_CORROSION_PRECIP = register(
    "silver", "forecast_corrosion_precipitation", StructType([
        *_SPATIAL,
        StructField("forecast_issue_time", TimestampType(), False),
        StructField("forecast_valid_time", TimestampType(), False),
        StructField("forecast_horizon_hours", IntegerType(), False),
        StructField("forecast_precipitation_mm", DoubleType(), True),
        *_PROV,
    ])
)

SILVER_FORECAST_CORROSION_TEMP = register(
    "silver", "forecast_corrosion_temperature", StructType([
        *_SPATIAL,
        StructField("forecast_issue_time", TimestampType(), False),
        StructField("forecast_valid_time", TimestampType(), False),
        StructField("forecast_horizon_hours", IntegerType(), False),
        StructField("forecast_temperature_mean_c", DoubleType(), True),
        *_PROV,
    ])
)

SILVER_FORECAST_CORROSION_HUMIDITY = register(
    "silver", "forecast_corrosion_humidity", StructType([
        *_SPATIAL,
        StructField("forecast_issue_time", TimestampType(), False),
        StructField("forecast_valid_time", TimestampType(), False),
        StructField("forecast_horizon_hours", IntegerType(), False),
        StructField("forecast_humidity_pct", DoubleType(), True),
        *_PROV,
    ])
)

SILVER_FORECAST_CORROSION_RADIATION = register(
    "silver", "forecast_corrosion_radiation", StructType([
        *_SPATIAL,
        StructField("forecast_issue_time", TimestampType(), False),
        StructField("forecast_valid_time", TimestampType(), False),
        StructField("forecast_horizon_hours", IntegerType(), False),
        StructField("forecast_radiation_wm2", DoubleType(), True),
        *_PROV,
    ])
)

# ── QA / metadata ───────────────────────────────────────────────────────────

GOLD_CORROSION_SUPPORT_QUALITY = register(
    "gold", "corrosion_support_quality_summary", StructType([
        StructField("table_name", StringType(), False),
        StructField("check_name", StringType(), False),
        StructField("passed", BooleanType(), False),
        StructField("message", StringType(), True),
        StructField("row_count", IntegerType(), True),
        StructField("run_timestamp", TimestampType(), False),
    ])
)

GOLD_CHEMISTRY_SUPPORT_QUALITY = register(
    "gold", "chemistry_support_quality_summary", StructType([
        StructField("table_name", StringType(), False),
        StructField("check_name", StringType(), False),
        StructField("passed", BooleanType(), False),
        StructField("message", StringType(), True),
        StructField("row_count", IntegerType(), True),
        StructField("run_timestamp", TimestampType(), False),
    ])
)

GOLD_WETNESS_SUPPORT_QUALITY = register(
    "gold", "wetness_support_quality_summary", StructType([
        StructField("table_name", StringType(), False),
        StructField("check_name", StringType(), False),
        StructField("passed", BooleanType(), False),
        StructField("message", StringType(), True),
        StructField("row_count", IntegerType(), True),
        StructField("run_timestamp", TimestampType(), False),
    ])
)
