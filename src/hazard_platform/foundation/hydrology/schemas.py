"""StructType definitions for ``foundation.grid_daily_hydro_*`` tables.

11 tables are wide (one row per cell-day). Two tables —
``grid_daily_hydro_wetness_persistence`` and
``grid_daily_hydro_antecedent_precipitation`` — are long with a
``window_days`` column.
"""

from __future__ import annotations

from pyspark.sql.types import DoubleType, IntegerType, StructField, StructType

from hazard_platform.foundation._base import foundation_table_schema

_VALUE_FIELDS: dict[str, list[StructField]] = {
    "grid_daily_hydro_effective_precipitation": [
        StructField("p_eff_mm", DoubleType()),
    ],
    "grid_daily_hydro_infiltration_capacity": [
        StructField("i_cap_mm_day", DoubleType()),
    ],
    "grid_daily_hydro_actual_infiltration": [
        StructField("i_mm", DoubleType()),
    ],
    "grid_daily_hydro_surface_runoff": [
        StructField("r_mm", DoubleType()),
        StructField("runoff_coef", DoubleType()),
    ],
    "grid_daily_hydro_drainage": [
        StructField("drain_mm", DoubleType()),
    ],
    "grid_daily_hydro_soil_storage": [
        StructField("storage_mm", DoubleType()),
        StructField("capacity_mm", DoubleType()),
    ],
    "grid_daily_hydro_soil_saturation": [
        StructField("saturation", DoubleType()),
    ],
    "grid_daily_hydro_flow_concentration": [
        StructField("flow_concentration_mm", DoubleType()),
    ],
    "grid_daily_hydro_ponding": [
        StructField("pond_mm", DoubleType()),
    ],
    "grid_daily_hydro_shallow_groundwater_proxy": [
        StructField("gw_proxy", DoubleType()),
    ],
    "grid_daily_hydro_wetness_persistence": [
        StructField("window_days", IntegerType()),
        StructField("wetness_persistence", DoubleType()),
    ],
    "grid_daily_hydro_antecedent_precipitation": [
        StructField("window_days", IntegerType()),
        StructField("api_mm", DoubleType()),
    ],
    "grid_daily_hydro_climatic_water_deficit": [
        StructField("cwd_mm", DoubleType()),
    ],
}

TABLE_SCHEMAS: dict[str, StructType] = {
    name: foundation_table_schema(fields) for name, fields in _VALUE_FIELDS.items()
}
