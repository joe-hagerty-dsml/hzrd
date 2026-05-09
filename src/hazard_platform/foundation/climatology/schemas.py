"""StructType definitions for ``foundation.grid_*_climatology`` and related tables.

Naming follows the master spec: ``grid_monthly_*`` and ``grid_seasonal_*``
for the monthly/seasonal climatology aggregates, and ``grid_daily_*`` for
the per-observation surfaces (anomalies, percentiles, threshold flags).
Event-segment, return-period, and extreme-event-count tables stay at
``grid_event_segments`` / ``grid_return_period_proxy`` /
``grid_extreme_event_counts``.
"""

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
    "grid_monthly_climatology": [
        StructField("variable", StringType()),
        StructField("month", IntegerType()),
        StructField("mean", DoubleType()),
        StructField("std", DoubleType()),
    ],
    "grid_seasonal_climatology": [
        StructField("variable", StringType()),
        StructField("season", StringType()),
        StructField("mean", DoubleType()),
        StructField("std", DoubleType()),
    ],
    "grid_daily_percentiles": [
        StructField("variable", StringType()),
        StructField("value", DoubleType()),
        StructField("percentile", DoubleType()),
    ],
    "grid_daily_anomalies": [
        StructField("variable", StringType()),
        StructField("anomaly", DoubleType()),
        StructField("z_anomaly", DoubleType()),
    ],
    "grid_daily_thresholds": [
        StructField("variable", StringType()),
        StructField("threshold", DoubleType()),
        StructField("exceedance_flag", IntegerType()),
    ],
    "grid_event_segments": [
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
    "grid_return_period_proxy": [
        StructField("variable", StringType()),
        StructField("return_period_years", DoubleType()),
    ],
    "grid_extreme_event_counts": [
        StructField("variable", StringType()),
        StructField("window_days", IntegerType()),
        StructField("count", IntegerType()),
    ],
}

TABLE_SCHEMAS: dict[str, StructType] = {
    name: foundation_table_schema(fields) for name, fields in _VALUE_FIELDS.items()
}
