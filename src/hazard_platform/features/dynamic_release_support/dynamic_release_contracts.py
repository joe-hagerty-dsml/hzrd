"""Schema contracts for dynamic-release / line-slap precursor tables.

Only registers the *new* silver tables introduced by Section 5G. The
``forecast.ri_*`` and ``climatic.ri_temperature_transition_support``,
``ri_above_freezing_transition_support``, ``ri_freezing_exit_support``,
``ri_wind_*_harmonized``, ``ri_gust_factor_support`` tables are owned by
Section 5E and re-used here. Importing this module triggers registration.
"""

from __future__ import annotations

# Import 5E contracts so their schemas appear in the registry whenever a
# caller imports the 5G contracts (the downstream consumer typically does
# that). This avoids forcing every call site to know the dependency ordering.
import hazard_platform.features.snow_shedding_support.shedding_contracts  # noqa: F401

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
    return StructType([
        *_SPATIAL, *_TEMPORAL,
        StructField("date", DateType(), False),
        *fields,
        *_PROV,
    ])


# ═══════════════════════════════════════════════════════════════════════════
# Wind / directional support (Section C)
# ═══════════════════════════════════════════════════════════════════════════

SILVER_WIND_DIRECTION_VARIABILITY = register(
    "silver", "ri_wind_direction_variability_support",
    _daily(StructField("wind_direction_variability", DoubleType(), True)),
)

SILVER_WIND_EXCITATION = register(
    "silver", "ri_wind_excitation_support",
    _daily(StructField("wind_excitation_support", DoubleType(), True)),
)

SILVER_CROSSWIND_PROXY = register(
    "silver", "ri_crosswind_support_proxy",
    _daily(StructField("crosswind_support_proxy", DoubleType(), True)),
)


# ═══════════════════════════════════════════════════════════════════════════
# Temperature / release-transition support (Section D)
# ═══════════════════════════════════════════════════════════════════════════

SILVER_DYNAMIC_RELEASE_TEMPERATURE = register(
    "silver", "ri_dynamic_release_temperature_support",
    _daily(StructField("dynamic_release_temperature_support", DoubleType(), True)),
)


# ═══════════════════════════════════════════════════════════════════════════
# Derived dynamic-release support (Section E)
# ═══════════════════════════════════════════════════════════════════════════

SILVER_RECENT_RELEASE = register(
    "silver", "ri_recent_release_support",
    _daily(StructField("recent_release_support", DoubleType(), True)),
)

SILVER_RELEASE_TRANSITION = register(
    "silver", "ri_release_transition_support",
    _daily(StructField("release_transition_support", DoubleType(), True)),
)

SILVER_ASYMMETRIC_LOADING = register(
    "silver", "ri_asymmetric_loading_support",
    _daily(StructField("asymmetric_loading_support", DoubleType(), True)),
)

SILVER_DYNAMIC_EXCITATION = register(
    "silver", "ri_dynamic_excitation_support",
    _daily(StructField("dynamic_excitation_support", DoubleType(), True)),
)

SILVER_REBOUND_OPPORTUNITY = register(
    "silver", "ri_rebound_opportunity_support",
    _daily(StructField("rebound_opportunity_support", DoubleType(), True)),
)

SILVER_LINE_SLAP_FAVORABILITY_BASELINE = register(
    "silver", "ri_line_slap_favorability_baseline_support",
    _daily(StructField("line_slap_favorability_baseline", DoubleType(), True)),
)


# ═══════════════════════════════════════════════════════════════════════════
# Temporal baselines / climatology (Section F)
# ═══════════════════════════════════════════════════════════════════════════

SILVER_DYNAMIC_RELEASE_CLIMATOLOGY = register(
    "silver", "ri_dynamic_release_climatology",
    StructType([
        *_SPATIAL,
        StructField("period_type", StringType(), False),
        StructField("period_value", StringType(), False),
        StructField("mean_line_slap_baseline", DoubleType(), True),
        StructField("mean_recent_release", DoubleType(), True),
        StructField("mean_release_transition", DoubleType(), True),
        StructField("mean_asymmetric_loading", DoubleType(), True),
        StructField("mean_dynamic_excitation", DoubleType(), True),
        StructField("mean_rebound_opportunity", DoubleType(), True),
        *_PROV,
    ]),
)

SILVER_DYNAMIC_RELEASE_PERCENTILES = register(
    "silver", "ri_dynamic_release_percentiles",
    StructType([
        *_SPATIAL,
        StructField("period_type", StringType(), False),
        StructField("period_value", StringType(), False),
        StructField("p10_line_slap_baseline", DoubleType(), True),
        StructField("p25_line_slap_baseline", DoubleType(), True),
        StructField("p50_line_slap_baseline", DoubleType(), True),
        StructField("p75_line_slap_baseline", DoubleType(), True),
        StructField("p90_line_slap_baseline", DoubleType(), True),
        StructField("p95_line_slap_baseline", DoubleType(), True),
        StructField("p99_line_slap_baseline", DoubleType(), True),
        *_PROV,
    ]),
)

SILVER_LINE_SLAP_THRESHOLD = register(
    "silver", "ri_line_slap_threshold_support",
    StructType([
        StructField("exposure_regime", StringType(), False),
        StructField("recent_release_threshold", DoubleType(), True),
        StructField("release_transition_threshold", DoubleType(), True),
        StructField("asymmetric_loading_threshold", DoubleType(), True),
        StructField("dynamic_excitation_threshold", DoubleType(), True),
        StructField("line_slap_baseline_threshold", DoubleType(), True),
    ]),
)

SILVER_RELEASE_TRANSITION_BASELINE = register(
    "silver", "ri_release_transition_baseline_support",
    StructType([
        *_SPATIAL,
        StructField("period_type", StringType(), False),
        StructField("period_value", StringType(), False),
        StructField("mean_release_transition_days", DoubleType(), True),
        StructField("mean_recent_release_days", DoubleType(), True),
        StructField("mean_dynamic_excitation_days", DoubleType(), True),
        *_PROV,
    ]),
)


# ═══════════════════════════════════════════════════════════════════════════
# QA / metadata (Section I)
# ═══════════════════════════════════════════════════════════════════════════

def _qa() -> StructType:
    return StructType([
        StructField("table_name", StringType(), False),
        StructField("check_name", StringType(), False),
        StructField("passed", BooleanType(), False),
        StructField("message", StringType(), True),
        StructField("row_count", IntegerType(), True),
        StructField("run_timestamp", TimestampType(), False),
    ])


GOLD_DYNAMIC_RELEASE_QA = register(
    "gold", "dynamic_release_support_quality_summary", _qa(),
)
GOLD_LINE_SLAP_QA = register(
    "gold", "line_slap_support_quality_summary", _qa(),
)
GOLD_RELEASE_TRANSITION_QA = register(
    "gold", "release_transition_support_quality_summary", _qa(),
)
