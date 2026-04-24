"""StructType definitions for ``foundation.forecast_*`` tables."""

from __future__ import annotations

from pyspark.sql.types import (
    DoubleType,
    IntegerType,
    StringType,
    StructField,
    StructType,
    TimestampType,
)

from hazard_platform.foundation._base import foundation_table_schema

_FORCING_FIELDS = [
    StructField("variable", StringType()),
    StructField("value", DoubleType()),
]

_VALUE_FIELDS: dict[str, list[StructField]] = {
    "forecast_forcing_short_term": _FORCING_FIELDS,
    "forecast_forcing_medium_term": _FORCING_FIELDS,
    "forecast_forcing_long_term": _FORCING_FIELDS,
    "forecast_horizon_index": [
        StructField("horizon_bucket", StringType()),
        StructField("horizon_start", TimestampType()),
        StructField("horizon_end", TimestampType()),
    ],
    "forecast_state_initialization": [
        StructField("variable", StringType()),
        StructField("initial_value", DoubleType()),
        StructField("init_source", StringType()),
    ],
    "forecast_ensemble_metadata": [
        StructField("ensemble_system", StringType()),
        StructField("member_count", IntegerType()),
        StructField("init_cycle", StringType()),
    ],
    "forecast_quality_summary": [
        StructField("qc_group", StringType()),
        StructField("pass_fraction", DoubleType()),
        StructField("fail_reasons", StringType()),
    ],
}

TABLE_SCHEMAS: dict[str, StructType] = {
    name: foundation_table_schema(fields) for name, fields in _VALUE_FIELDS.items()
}
