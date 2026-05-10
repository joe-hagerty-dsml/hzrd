"""StructType definitions for ``foundation.grid_daily_moisture_*`` tables.

The TOW / wet-dry-cycle / humidity-persistence tables are long-format
(one row per (cell, date, window)). The other four tables are wide
(one row per (cell, date)).
"""

from __future__ import annotations

from pyspark.sql.types import DoubleType, IntegerType, StructField, StructType

from hazard_platform.foundation._base import foundation_table_schema

_VALUE_FIELDS: dict[str, list[StructField]] = {
    "grid_daily_moisture_wetness_indicator": [
        StructField("w_flag", IntegerType()),
        StructField("rh_pct", DoubleType()),
        StructField("precip_mm", DoubleType()),
    ],
    "grid_daily_moisture_time_of_wetness": [
        StructField("window_days", IntegerType()),
        StructField("tow_fraction", DoubleType()),
    ],
    "grid_daily_moisture_wet_dry_cycles": [
        StructField("window_days", IntegerType()),
        StructField("cycle_count", IntegerType()),
    ],
    "grid_daily_moisture_humidity_persistence": [
        StructField("window_days", IntegerType()),
        StructField("rh_persistence_pct", DoubleType()),
    ],
    "grid_daily_moisture_condensation_favorability": [
        StructField("condensation_favorability", DoubleType()),
    ],
    "grid_daily_moisture_surface_retention": [
        StructField("surface_retention", DoubleType()),
    ],
    "grid_daily_moisture_drying_rate_proxy": [
        StructField("drying_rate", DoubleType()),
    ],
}

TABLE_SCHEMAS: dict[str, StructType] = {
    name: foundation_table_schema(fields) for name, fields in _VALUE_FIELDS.items()
}
