"""StructType definitions for ``foundation.hydro_*`` tables."""

from __future__ import annotations

from pyspark.sql.types import DoubleType, IntegerType, StructField, StructType

from hazard_platform.foundation._base import foundation_table_schema

_VALUE_FIELDS: dict[str, list[StructField]] = {
    "hydro_effective_precipitation": [StructField("p_eff_mm", DoubleType())],
    "hydro_infiltration_capacity": [StructField("i_cap_mm_day", DoubleType())],
    "hydro_actual_infiltration": [StructField("i_mm_day", DoubleType())],
    "hydro_surface_runoff": [StructField("r_mm_day", DoubleType())],
    "hydro_drainage": [StructField("drain_mm_day", DoubleType())],
    "hydro_soil_storage": [StructField("s_mm", DoubleType())],
    "hydro_soil_saturation": [StructField("sat", DoubleType())],
    "hydro_flow_concentration": [StructField("flow_concentration", DoubleType())],
    "hydro_ponding": [StructField("pond_mm", DoubleType())],
    "hydro_shallow_groundwater_proxy": [StructField("gw_proxy", DoubleType())],
    "hydro_wetness_persistence": [StructField("w_persist", DoubleType())],
    "hydro_antecedent_precipitation": [
        StructField("api_mm", DoubleType()),
        StructField("window_days", IntegerType()),
    ],
    "hydro_climatic_water_deficit": [StructField("cwd_mm", DoubleType())],
}

TABLE_SCHEMAS: dict[str, StructType] = {
    name: foundation_table_schema(fields) for name, fields in _VALUE_FIELDS.items()
}
