"""StructType definitions for ``foundation.climatology_*`` and related tables."""

from __future__ import annotations

from pyspark.sql.types import (
    DateType,
    DoubleType,
    IntegerType,
    StringType,
    StructField,
    StructType,
)

from hazard_platform.foundation._base import foundation_table_schema

_VALUE_FIELDS: dict[str, list[StructField]] = {
    "climatology_monthly": [
        StructField("variable", StringType()),
        StructField("month", IntegerType()),
        StructField("mean", DoubleType()),
        StructField("std", DoubleType()),
    ],
    "climatology_seasonal": [
        StructField("variable", StringType()),
        StructField("season", StringType()),
        StructField("mean", DoubleType()),
        StructField("std", DoubleType()),
    ],
    "percentile_surfaces": [
        StructField("variable", StringType()),
        StructField("value", DoubleType()),
        StructField("percentile", DoubleType()),
    ],
    "anomaly_surfaces": [
        StructField("variable", StringType()),
        StructField("anomaly", DoubleType()),
        StructField("z_anomaly", DoubleType()),
    ],
    "threshold_surfaces": [
        StructField("variable", StringType()),
        StructField("threshold", DoubleType()),
        StructField("exceedance_flag", IntegerType()),
    ],
    "event_segments": [
        StructField("variable", StringType()),
        StructField("event_id", StringType()),
        StructField("event_start", DateType()),
        StructField("event_end", DateType()),
        StructField("duration_days", IntegerType()),
        StructField("max_intensity", DoubleType()),
        StructField("cumulative_intensity", DoubleType()),
        StructField("antecedent_state", DoubleType()),
        StructField("recovery_period_days", IntegerType()),
    ],
    "return_period_proxy": [
        StructField("variable", StringType()),
        StructField("return_period_years", DoubleType()),
    ],
    "extreme_event_counts": [
        StructField("variable", StringType()),
        StructField("window_days", IntegerType()),
        StructField("count", IntegerType()),
    ],
}

TABLE_SCHEMAS: dict[str, StructType] = {
    name: foundation_table_schema(fields) for name, fields in _VALUE_FIELDS.items()
}
