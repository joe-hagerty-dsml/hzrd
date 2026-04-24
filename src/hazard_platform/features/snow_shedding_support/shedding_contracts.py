"""Schema contracts for snow shedding support precursor tables.

Registers all PySpark StructType schemas for the shedding support framework
in the platform schema registry. Every output table listed in Section O of
the spec is represented here.

Naming convention maps spec names → registry keys:
    climatic.ri_<name>         →  silver.<name>
    hazards.grid_daily_wet_snow →  (already registered by snow hazard module)
    forecast.ri_<name>         →  silver.forecast_<name>
    metadata.<name>            →  gold.<name>
"""

from __future__ import annotations

from pyspark.sql.types import (
    BooleanType, DateType, DoubleType, IntegerType, StringType,
    StructField, StructType, TimestampType,
)

from hazard_platform.schemas._registry import register

# ── Shared field groups ─────────────────────────────────────────────────────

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


def _daily(*fields: StructField) -> StructType:
    """Build a silver daily table schema with the conventional key set."""
    return StructType([
        *_SPATIAL, *_TEMPORAL,
        StructField("date", DateType(), False),
        *fields,
        *_PROV,
    ])


# ═══════════════════════════════════════════════════════════════════════════
# Antecedent snow/load support
# ═══════════════════════════════════════════════════════════════════════════

SILVER_RADIAL_SNOW_BASELINE = register(
    "silver", "ri_radial_snow_baseline_support",
    _daily(
        StructField("radial_snow_baseline", DoubleType(), True),
        StructField("antecedent_persistence_days", IntegerType(), True),
    ),
)

SILVER_SNOW_DENSITY = register(
    "silver", "ri_snow_density_support",
    _daily(StructField("snow_density_kg_m3", DoubleType(), True)),
)

SILVER_ANTECEDENT_SNOW_LOAD = register(
    "silver", "ri_antecedent_snow_load_support",
    _daily(
        StructField("antecedent_snow_load_kg_m2", DoubleType(), True),
        StructField("antecedent_persistence_days", IntegerType(), True),
    ),
)


# ═══════════════════════════════════════════════════════════════════════════
# Temperature transition support
# ═══════════════════════════════════════════════════════════════════════════

SILVER_MIN_TEMPERATURE = register(
    "silver", "ri_min_temperature_harmonized",
    _daily(StructField("temperature_min_c", DoubleType(), True)),
)
SILVER_MAX_TEMPERATURE = register(
    "silver", "ri_max_temperature_harmonized",
    _daily(StructField("temperature_max_c", DoubleType(), True)),
)
SILVER_MEAN_TEMPERATURE = register(
    "silver", "ri_mean_temperature_harmonized",
    _daily(StructField("temperature_mean_c", DoubleType(), True)),
)

SILVER_TEMPERATURE_TRANSITION = register(
    "silver", "ri_temperature_transition_support",
    _daily(
        StructField("delta_t_mean_c", DoubleType(), True),
        StructField("warming_rate_c_per_day", DoubleType(), True),
        StructField("rapid_warming_flag", BooleanType(), True),
        StructField("transition_magnitude", DoubleType(), True),
    ),
)

SILVER_ABOVE_FREEZING_TRANSITION = register(
    "silver", "ri_above_freezing_transition_support",
    _daily(
        StructField("crossed_freezing", BooleanType(), True),
        StructField("above_freezing_flag", BooleanType(), True),
        StructField("above_freezing_margin_c", DoubleType(), True),
    ),
)

SILVER_FREEZING_EXIT = register(
    "silver", "ri_freezing_exit_support",
    _daily(
        StructField("exited_wet_snow_band", BooleanType(), True),
        StructField("exit_direction", StringType(), True),  # "warming" | "cooling" | "none"
        StructField("wet_band_exit_support", DoubleType(), True),
    ),
)


# ═══════════════════════════════════════════════════════════════════════════
# Radiation support
# ═══════════════════════════════════════════════════════════════════════════

SILVER_RADIATION_HARMONIZED = register(
    "silver", "ri_radiation_harmonized",
    _daily(StructField("radiation_wm2", DoubleType(), True)),
)

SILVER_SURFACE_WARMING = register(
    "silver", "ri_surface_warming_support",
    _daily(StructField("surface_warming_support", DoubleType(), True)),
)

SILVER_SOLAR_RELEASE = register(
    "silver", "ri_solar_release_support",
    _daily(StructField("solar_release_support", DoubleType(), True)),
)


# ═══════════════════════════════════════════════════════════════════════════
# Wind support
# ═══════════════════════════════════════════════════════════════════════════

SILVER_WIND_SPEED_HARMONIZED = register(
    "silver", "ri_wind_speed_harmonized",
    _daily(StructField("wind_speed_mps", DoubleType(), True)),
)

SILVER_WIND_DIRECTION_HARMONIZED = register(
    "silver", "ri_wind_direction_harmonized",
    _daily(StructField("wind_direction_deg", DoubleType(), True)),
)

SILVER_GUST_FACTOR_SHED = register(
    "silver", "ri_gust_factor_support",
    StructType([
        *_SPATIAL, *_TEMPORAL,
        StructField("roughness_class", StringType(), True),
        StructField("gust_factor", DoubleType(), True),
        *_PROV,
    ]),
)

SILVER_SHEDDING_WIND = register(
    "silver", "ri_shedding_wind_support",
    _daily(StructField("shedding_wind_support", DoubleType(), True)),
)


# ═══════════════════════════════════════════════════════════════════════════
# Humidity support
# ═══════════════════════════════════════════════════════════════════════════

SILVER_HUMIDITY_SHED = register(
    "silver", "ri_humidity_support",
    _daily(
        StructField("relative_humidity_mean_pct", DoubleType(), True),
        StructField("relative_humidity_min_pct", DoubleType(), True),
        StructField("relative_humidity_max_pct", DoubleType(), True),
    ),
)

SILVER_SNOW_WETNESS_RETENTION_SHED = register(
    "silver", "ri_snow_wetness_retention_support",
    _daily(StructField("snow_wetness_retention", DoubleType(), True)),
)


# ═══════════════════════════════════════════════════════════════════════════
# Derived shedding support
# ═══════════════════════════════════════════════════════════════════════════

SILVER_TEMPERATURE_TRIGGER = register(
    "silver", "ri_shedding_temperature_trigger_support",
    _daily(StructField("temperature_trigger_support", DoubleType(), True)),
)

SILVER_RADIATION_TRIGGER = register(
    "silver", "ri_shedding_radiation_trigger_support",
    _daily(StructField("radiation_trigger_support", DoubleType(), True)),
)

SILVER_WIND_TRIGGER = register(
    "silver", "ri_shedding_wind_trigger_support",
    _daily(StructField("wind_trigger_support", DoubleType(), True)),
)

SILVER_LOAD_INSTABILITY = register(
    "silver", "ri_load_instability_support",
    _daily(StructField("load_instability_support", DoubleType(), True)),
)

SILVER_RETENTION_LOSS = register(
    "silver", "ri_retention_loss_support",
    _daily(StructField("retention_loss_support", DoubleType(), True)),
)

SILVER_SHEDDING_FAVORABILITY_BASELINE = register(
    "silver", "ri_shedding_favorability_baseline_support",
    _daily(StructField("shedding_favorability_baseline", DoubleType(), True)),
)


# ═══════════════════════════════════════════════════════════════════════════
# Temporal baselines / climatology
# ═══════════════════════════════════════════════════════════════════════════

SILVER_SHEDDING_CLIMATOLOGY = register(
    "silver", "ri_shedding_climatology",
    StructType([
        *_SPATIAL,
        StructField("period_type", StringType(), False),
        StructField("period_value", StringType(), False),
        StructField("mean_shedding_baseline", DoubleType(), True),
        StructField("mean_temperature_trigger", DoubleType(), True),
        StructField("mean_radiation_trigger", DoubleType(), True),
        StructField("mean_wind_trigger", DoubleType(), True),
        StructField("mean_load_instability", DoubleType(), True),
        StructField("mean_retention_loss", DoubleType(), True),
        *_PROV,
    ]),
)

SILVER_SHEDDING_PERCENTILES = register(
    "silver", "ri_shedding_percentiles",
    StructType([
        *_SPATIAL,
        StructField("period_type", StringType(), False),
        StructField("period_value", StringType(), False),
        StructField("p10_shedding_baseline", DoubleType(), True),
        StructField("p25_shedding_baseline", DoubleType(), True),
        StructField("p50_shedding_baseline", DoubleType(), True),
        StructField("p75_shedding_baseline", DoubleType(), True),
        StructField("p90_shedding_baseline", DoubleType(), True),
        StructField("p95_shedding_baseline", DoubleType(), True),
        StructField("p99_shedding_baseline", DoubleType(), True),
        *_PROV,
    ]),
)

SILVER_SHEDDING_THRESHOLD = register(
    "silver", "ri_shedding_threshold_support",
    StructType([
        StructField("exposure_regime", StringType(), False),
        StructField("temperature_trigger_threshold", DoubleType(), True),
        StructField("radiation_trigger_threshold", DoubleType(), True),
        StructField("wind_trigger_threshold", DoubleType(), True),
        StructField("shedding_baseline_threshold", DoubleType(), True),
    ]),
)

SILVER_TRANSITION_EVENT_BASELINE = register(
    "silver", "ri_transition_event_baseline_support",
    StructType([
        *_SPATIAL,
        StructField("period_type", StringType(), False),
        StructField("period_value", StringType(), False),
        StructField("mean_rapid_warming_days", DoubleType(), True),
        StructField("mean_above_freezing_days", DoubleType(), True),
        StructField("mean_exit_events", DoubleType(), True),
        *_PROV,
    ]),
)


# ═══════════════════════════════════════════════════════════════════════════
# Forecast interfaces
# ═══════════════════════════════════════════════════════════════════════════

def _forecast(*fields: StructField) -> StructType:
    """Build a forecast-interface schema with issue/valid/horizon fields."""
    return StructType([
        *_SPATIAL,
        StructField("forecast_issue_time", TimestampType(), False),
        StructField("forecast_valid_time", TimestampType(), False),
        StructField("forecast_horizon_hours", IntegerType(), False),
        *fields,
        *_PROV,
    ])


SILVER_FC_TEMPERATURE = register(
    "silver", "forecast_ri_temperature",
    _forecast(
        StructField("forecast_temperature_mean_c", DoubleType(), True),
        StructField("forecast_temperature_min_c", DoubleType(), True),
        StructField("forecast_temperature_max_c", DoubleType(), True),
    ),
)

SILVER_FC_RADIATION = register(
    "silver", "forecast_ri_radiation",
    _forecast(StructField("forecast_radiation_wm2", DoubleType(), True)),
)

SILVER_FC_HUMIDITY = register(
    "silver", "forecast_ri_humidity",
    _forecast(StructField("forecast_relative_humidity_pct", DoubleType(), True)),
)

SILVER_FC_WIND = register(
    "silver", "forecast_ri_wind",
    _forecast(
        StructField("forecast_wind_speed_mps", DoubleType(), True),
        StructField("forecast_wind_direction_deg", DoubleType(), True),
    ),
)


# ═══════════════════════════════════════════════════════════════════════════
# QA / metadata
# ═══════════════════════════════════════════════════════════════════════════

def _qa_schema() -> StructType:
    return StructType([
        StructField("table_name", StringType(), False),
        StructField("check_name", StringType(), False),
        StructField("passed", BooleanType(), False),
        StructField("message", StringType(), True),
        StructField("row_count", IntegerType(), True),
        StructField("run_timestamp", TimestampType(), False),
    ])


GOLD_SHEDDING_QA = register("gold", "shedding_support_quality_summary", _qa_schema())
GOLD_TRANSITION_QA = register("gold", "transition_support_quality_summary", _qa_schema())
GOLD_SNOW_RELEASE_QA = register("gold", "snow_release_support_quality_summary", _qa_schema())
