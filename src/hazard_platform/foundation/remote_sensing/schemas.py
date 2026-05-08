"""StructType definitions for ``foundation.remote_sensing_*`` tables (skeleton)."""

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

_VALUE_FIELDS: dict[str, list[StructField]] = {
    "remote_sensing_source_registry": [
        StructField("source_sensor", StringType()),
        StructField("source_product", StringType()),
        StructField("native_resolution_m", DoubleType()),
        StructField("temporal_cadence", StringType()),
    ],
    "remote_sensing_observation_summary": [
        StructField("source_sensor", StringType()),
        StructField("source_product", StringType()),
        StructField("variable", StringType()),
        StructField("observation_value", DoubleType()),
        StructField("observation_time", TimestampType()),
        StructField("retrieval_quality", StringType()),
        StructField("cloud_flag", IntegerType()),
        StructField("snow_flag", IntegerType()),
        StructField("water_flag", IntegerType()),
        StructField("interpolation_flag", IntegerType()),
        StructField("observation_confidence", DoubleType()),
    ],
    "remote_sensing_quality_summary": [
        StructField("source_sensor", StringType()),
        StructField("source_product", StringType()),
        StructField("retrieval_quality", StringType()),
        StructField("pass_fraction", DoubleType()),
        StructField("missing_fraction", DoubleType()),
    ],
    "remote_sensing_fusion_log": [
        StructField("variable", StringType()),
        StructField("fusion_method", StringType()),
        StructField("source_sensors", StringType()),
        StructField("blend_weights", StringType()),
    ],
}

TABLE_SCHEMAS: dict[str, StructType] = {
    name: foundation_table_schema(fields) for name, fields in _VALUE_FIELDS.items()
}
