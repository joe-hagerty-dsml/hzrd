"""StructType definitions for ``foundation.terrain_*`` tables.

Value columns per table are assembled with
:func:`~hazard_platform.foundation._base.schemas.foundation_table_schema` so
each StructType carries the canonical spatial / temporal / metadata blocks.
"""

from __future__ import annotations

from pyspark.sql.types import DoubleType, StringType, StructField, StructType

from hazard_platform.foundation._base import foundation_table_schema

_VALUE_FIELDS: dict[str, list[StructField]] = {
    "terrain_elevation": [StructField("elevation_m", DoubleType())],
    "terrain_slope": [StructField("slope_deg", DoubleType())],
    "terrain_aspect": [StructField("aspect_deg", DoubleType())],
    "terrain_flow_accumulation": [StructField("flow_accumulation", DoubleType())],
    "terrain_topographic_wetness_index": [StructField("twi", DoubleType())],
    "terrain_relief_position": [StructField("relief_position", DoubleType())],
    "terrain_wind_exposure": [StructField("wind_exposure", DoubleType())],
    "terrain_wind_shelter": [StructField("wind_shelter", DoubleType())],
    "terrain_solar_exposure": [StructField("solar_exposure", DoubleType())],
    "terrain_roughness_length": [StructField("z0_m", DoubleType())],
    "terrain_land_water_class": [StructField("land_water_class", StringType())],
    "terrain_coastal_exposure": [
        StructField("coastal_exposure", DoubleType()),
        StructField("distance_to_coast_km", DoubleType()),
    ],
    "terrain_open_water_adjacency": [StructField("open_water_fraction", DoubleType())],
}

TABLE_SCHEMAS: dict[str, StructType] = {
    name: foundation_table_schema(fields) for name, fields in _VALUE_FIELDS.items()
}
