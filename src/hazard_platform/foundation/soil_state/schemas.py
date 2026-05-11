"""StructType definitions for foundation soil state tables.

5 tables are static (``grid_static_soil_*``); 4 are daily
(``grid_daily_soil_*``).
"""

from __future__ import annotations

from pyspark.sql.types import DoubleType, StructField, StructType

from hazard_platform.foundation._base import foundation_table_schema

_VALUE_FIELDS: dict[str, list[StructField]] = {
    # Static.
    "grid_static_soil_storage_capacity": [
        StructField("awc_mm", DoubleType()),
    ],
    "grid_static_soil_drainage_limitation": [
        StructField("dl", DoubleType()),
    ],
    "grid_static_soil_restrictive_layer_support": [
        StructField("restrictive_depth_cm", DoubleType()),
        StructField("rl_support", DoubleType()),
    ],
    "grid_static_soil_shrink_swell_support": [
        StructField("ss_support", DoubleType()),
        StructField("clay_fraction", DoubleType()),
    ],
    "grid_static_soil_frost_susceptibility": [
        StructField("fs_support", DoubleType()),
    ],
    # Daily.
    "grid_daily_soil_frozen_state_support": [
        StructField("fz_support", DoubleType()),
    ],
    "grid_daily_soil_moisture_cycle_amplitude": [
        StructField("mca", DoubleType()),
    ],
    "grid_daily_soil_foundation_instability_support": [
        StructField("fi_support", DoubleType()),
    ],
    "grid_daily_soil_underground_moisture_exposure": [
        StructField("ume", DoubleType()),
    ],
}

TABLE_SCHEMAS: dict[str, StructType] = {
    name: foundation_table_schema(fields) for name, fields in _VALUE_FIELDS.items()
}
