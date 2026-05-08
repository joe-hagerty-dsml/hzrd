"""StructType definitions for ``foundation.assimilation_*`` tables."""

from __future__ import annotations

from pyspark.sql.types import (
    DoubleType,
    StringType,
    StructField,
    StructType,
    TimestampType,
)

from hazard_platform.foundation._base import foundation_table_schema

_VALUE_FIELDS: dict[str, list[StructField]] = {
    "assimilation_observation_registry": [
        StructField("observation_source", StringType()),
        StructField("variable", StringType()),
        StructField("observation_value", DoubleType()),
        StructField("observation_time", TimestampType()),
        StructField("obs_confidence", DoubleType()),
    ],
    "assimilation_update_log": [
        StructField("variable", StringType()),
        StructField("mode", StringType()),
        StructField("background_value", DoubleType()),
        StructField("observed_value", DoubleType()),
        StructField("analyzed_value", DoubleType()),
        StructField("kalman_gain", DoubleType()),
    ],
    "assimilation_state_adjustments": [
        StructField("variable", StringType()),
        StructField("delta", DoubleType()),
        StructField("adjustment_reason", StringType()),
    ],
    "assimilation_quality_summary": [
        StructField("variable", StringType()),
        StructField("mode", StringType()),
        StructField("update_count", DoubleType()),
        StructField("rejection_fraction", DoubleType()),
    ],
}

TABLE_SCHEMAS: dict[str, StructType] = {
    name: foundation_table_schema(fields) for name, fields in _VALUE_FIELDS.items()
}
