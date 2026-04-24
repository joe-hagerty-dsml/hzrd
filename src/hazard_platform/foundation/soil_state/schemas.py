"""StructType definitions for ``foundation.soil_*`` tables."""

from __future__ import annotations

from pyspark.sql.types import DoubleType, StructField, StructType

from hazard_platform.foundation._base import foundation_table_schema

_VALUE_FIELDS: dict[str, list[StructField]] = {
    "soil_storage_capacity": [StructField("awc_mm", DoubleType())],
    "soil_drainage_limitation": [StructField("dl", DoubleType())],
    "soil_restrictive_layer_support": [
        StructField("restrictive_depth_m", DoubleType()),
        StructField("rl_support", DoubleType()),
    ],
    "soil_shrink_swell_support": [StructField("ss_support", DoubleType())],
    "soil_frost_susceptibility": [StructField("fs_support", DoubleType())],
    "soil_frozen_state_support": [StructField("fz_support", DoubleType())],
    "soil_moisture_cycle_amplitude": [StructField("mca", DoubleType())],
    "soil_foundation_instability_support": [StructField("fi_support", DoubleType())],
    "soil_underground_moisture_exposure": [StructField("ume", DoubleType())],
}

TABLE_SCHEMAS: dict[str, StructType] = {
    name: foundation_table_schema(fields) for name, fields in _VALUE_FIELDS.items()
}
