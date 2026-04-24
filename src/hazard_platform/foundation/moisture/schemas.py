"""StructType definitions for ``foundation.moisture_*`` tables."""

from __future__ import annotations

from pyspark.sql.types import DoubleType, IntegerType, StructField, StructType

from hazard_platform.foundation._base import foundation_table_schema

_VALUE_FIELDS: dict[str, list[StructField]] = {
    "moisture_time_of_wetness": [
        StructField("tow_k_days", DoubleType()),
        StructField("window_days", IntegerType()),
    ],
    "moisture_wetness_indicator": [StructField("w_flag", IntegerType())],
    "moisture_wet_dry_cycles": [
        StructField("wd_cycle_count", IntegerType()),
        StructField("window_days", IntegerType()),
    ],
    "moisture_humidity_persistence": [StructField("rh_persistence", DoubleType())],
    "moisture_condensation_favorability": [StructField("cond_fav", DoubleType())],
    "moisture_surface_retention": [StructField("surface_retention", DoubleType())],
    "moisture_drying_rate_proxy": [StructField("drying_rate_proxy", DoubleType())],
}

TABLE_SCHEMAS: dict[str, StructType] = {
    name: foundation_table_schema(fields) for name, fields in _VALUE_FIELDS.items()
}
