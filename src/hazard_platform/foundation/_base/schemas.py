"""Canonical spatial / temporal / metadata field sets for foundation tables.

Every ``foundation.*`` table StructType is assembled as::

    StructType(FOUNDATION_SPATIAL_FIELDS
               + FOUNDATION_TEMPORAL_FIELDS
               + <engine-specific value fields>
               + FOUNDATION_METADATA_FIELDS)

Use :func:`foundation_table_schema` to build a table schema with the canonical
fields appended in the correct order.
"""

from __future__ import annotations

from pyspark.sql.types import (
    BinaryType,
    DateType,
    DoubleType,
    IntegerType,
    StringType,
    StructField,
    StructType,
    TimestampType,
)

FOUNDATION_SPATIAL_FIELDS: list[StructField] = [
    StructField("grid_cell_id", StringType(), nullable=False),
    StructField("hex_id", StringType(), nullable=False),
    StructField("geometry", BinaryType(), nullable=True),
    StructField("centroid_lat", DoubleType(), nullable=False),
    StructField("centroid_lon", DoubleType(), nullable=False),
    StructField("canonical_crs", StringType(), nullable=False),
]

FOUNDATION_TEMPORAL_FIELDS: list[StructField] = [
    StructField("date", DateType(), nullable=False),
    StructField("forecast_issue_time", TimestampType(), nullable=True),
    StructField("forecast_valid_time", TimestampType(), nullable=True),
    StructField("forecast_horizon_hours", IntegerType(), nullable=True),
    StructField("mode", StringType(), nullable=False),
    StructField("scenario_type", StringType(), nullable=True),
    StructField("ensemble_member", IntegerType(), nullable=True),
]

FOUNDATION_METADATA_FIELDS: list[StructField] = [
    StructField("source_forcing", StringType(), nullable=True),
    StructField("quality_flag", StringType(), nullable=False),
    StructField("model_version", StringType(), nullable=False),
    StructField("config_version", StringType(), nullable=False),
    StructField("run_id", StringType(), nullable=False),
    StructField("processing_timestamp", TimestampType(), nullable=False),
]


def foundation_table_schema(value_fields: list[StructField]) -> StructType:
    """Assemble a full foundation-table StructType.

    Args:
        value_fields: Engine-specific value columns placed between the
            temporal and metadata blocks.

    Returns:
        StructType with spatial, temporal, value, and metadata fields in order.
    """
    return StructType(
        FOUNDATION_SPATIAL_FIELDS
        + FOUNDATION_TEMPORAL_FIELDS
        + list(value_fields)
        + FOUNDATION_METADATA_FIELDS
    )
