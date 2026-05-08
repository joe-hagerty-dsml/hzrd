"""StructType definitions for ``foundation.spatial_*`` tables (skeleton).

15 tables called for by the master spec. Schemas declare the value
columns that an eventual implementation will populate; the canonical
spatial / temporal / metadata envelope is appended via
:func:`foundation_table_schema`.
"""

from __future__ import annotations

from pyspark.sql.types import (
    BinaryType,
    DoubleType,
    IntegerType,
    StringType,
    StructField,
    StructType,
)

from hazard_platform.foundation._base import foundation_table_schema

_VALUE_FIELDS: dict[str, list[StructField]] = {
    "spatial_canonical_grid": [
        StructField("grid_resolution_m", IntegerType()),
        StructField("source_crs", StringType()),
    ],
    "spatial_canonical_hex": [
        StructField("hex_resolution_m", IntegerType()),
        StructField("h3_resolution", IntegerType()),
    ],
    "spatial_grid_hex_crosswalk": [
        StructField("source_grid_cell_id", StringType()),
        StructField("target_hex_id", StringType()),
        StructField("area_weight", DoubleType()),
    ],
    "spatial_polygon_overlay_index": [
        StructField("polygon_kind", StringType()),
        StructField("polygon_id", StringType()),
        StructField("overlay_mode", StringType()),
    ],
    "spatial_neighbor_graph_grid": [
        StructField("neighbor_grid_cell_id", StringType()),
        StructField("k_hop", IntegerType()),
        StructField("edge_weight", DoubleType()),
    ],
    "spatial_neighbor_graph_hex": [
        StructField("neighbor_hex_id", StringType()),
        StructField("k_hop", IntegerType()),
        StructField("edge_weight", DoubleType()),
    ],
    "spatial_distance_to_coast": [
        StructField("distance_to_coast_m", DoubleType()),
    ],
    "spatial_distance_to_open_water": [
        StructField("distance_to_open_water_m", DoubleType()),
    ],
    "spatial_distance_to_stream": [
        StructField("distance_to_stream_m", DoubleType()),
    ],
    "spatial_watershed_membership": [
        StructField("watershed_id", StringType()),
        StructField("huc_level", IntegerType()),
    ],
    "spatial_service_territory_membership": [
        StructField("service_territory_id", StringType()),
    ],
    "spatial_feeder_membership": [
        StructField("feeder_id", StringType()),
        StructField("circuit_id", StringType()),
    ],
    "spatial_state_membership": [
        StructField("state_fips", StringType()),
    ],
    "spatial_county_membership": [
        StructField("county_fips", StringType()),
    ],
    "spatial_geometry_quality_summary": [
        StructField("invalid_geometry_count", IntegerType()),
        StructField("repair_method", StringType()),
        StructField("source_geometry", BinaryType()),
    ],
}

TABLE_SCHEMAS: dict[str, StructType] = {
    name: foundation_table_schema(fields) for name, fields in _VALUE_FIELDS.items()
}
