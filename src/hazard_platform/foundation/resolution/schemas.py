"""StructType definitions for ``foundation.resolution_*`` tables (skeleton)."""

from __future__ import annotations

from pyspark.sql.types import (
    DoubleType,
    IntegerType,
    StringType,
    StructField,
    StructType,
)

from hazard_platform.foundation._base import foundation_table_schema

_VALUE_FIELDS: dict[str, list[StructField]] = {
    "resolution_registry": [
        StructField("source_name", StringType()),
        StructField("native_resolution_m", DoubleType()),
        StructField("temporal_cadence", StringType()),
        StructField("source_crs", StringType()),
        StructField("resampling_method", StringType()),
        StructField("conservation_rule", StringType()),
    ],
    "grid_hex_resolution_crosswalk": [
        StructField("source_grid_cell_id", StringType()),
        StructField("target_hex_id", StringType()),
        StructField("area_weight", DoubleType()),
    ],
    "resolution_aggregation_quality_summary": [
        StructField("variable", StringType()),
        StructField("agg_method", StringType()),
        StructField("source_count", IntegerType()),
        StructField("max_residual", DoubleType()),
    ],
    "resolution_downscaling_quality_summary": [
        StructField("variable", StringType()),
        StructField("downscale_method", StringType()),
        StructField("rmse", DoubleType()),
        StructField("bias", DoubleType()),
    ],
}

TABLE_SCHEMAS: dict[str, StructType] = {
    name: foundation_table_schema(fields) for name, fields in _VALUE_FIELDS.items()
}
