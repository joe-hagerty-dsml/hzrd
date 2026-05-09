"""StructType definitions for ``foundation.grid_static_*`` terrain tables.

Value columns per table are assembled with
:func:`~hazard_platform.foundation._base.schemas.foundation_table_schema` so
each StructType carries the canonical spatial / temporal / metadata blocks.

Naming follows the master spec: terrain-derived static surfaces use the
``grid_static_`` prefix. Variables that are physical / generic (slope,
flow accumulation, exposure surfaces, etc.) drop the ``terrain_`` infix;
only purely terrain-named variables (elevation, slope, aspect) keep it.
"""

from __future__ import annotations

from pyspark.sql.types import DoubleType, StringType, StructField, StructType

from hazard_platform.foundation._base import foundation_table_schema

_VALUE_FIELDS: dict[str, list[StructField]] = {
    "grid_static_terrain_elevation": [StructField("elevation_m", DoubleType())],
    "grid_static_terrain_slope": [StructField("slope_deg", DoubleType())],
    "grid_static_terrain_aspect": [StructField("aspect_deg", DoubleType())],
    "grid_static_flow_accumulation": [StructField("flow_accumulation", DoubleType())],
    "grid_static_topographic_wetness_index": [StructField("twi", DoubleType())],
    "grid_static_relief_position": [StructField("relief_position", DoubleType())],
    "grid_static_wind_exposure": [StructField("wind_exposure", DoubleType())],
    "grid_static_wind_shelter": [StructField("wind_shelter", DoubleType())],
    "grid_static_solar_exposure": [StructField("solar_exposure", DoubleType())],
    "grid_static_roughness_length": [StructField("z0_m", DoubleType())],
    "grid_static_land_water_class": [StructField("land_water_class", StringType())],
    "grid_static_coastal_exposure": [
        StructField("coastal_exposure", DoubleType()),
        StructField("distance_to_coast_km", DoubleType()),
    ],
    "grid_static_open_water_adjacency": [StructField("open_water_fraction", DoubleType())],
}

TABLE_SCHEMAS: dict[str, StructType] = {
    name: foundation_table_schema(fields) for name, fields in _VALUE_FIELDS.items()
}
