"""StructType definitions for ``foundation.energy_*`` tables."""

from __future__ import annotations

from pyspark.sql.types import DoubleType, StructField, StructType

from hazard_platform.foundation._base import foundation_table_schema

_VALUE_FIELDS: dict[str, list[StructField]] = {
    "energy_surface_temperature_proxy": [StructField("t_surface_c", DoubleType())],
    "energy_net_radiation_proxy": [StructField("r_net_w_m2", DoubleType())],
    "energy_solar_warming_support": [StructField("solar_warming", DoubleType())],
    "energy_melt_thaw_support": [StructField("melt_thaw", DoubleType())],
    "energy_drying_energy_support": [StructField("drying_energy", DoubleType())],
    "energy_evaporative_demand": [StructField("evap_demand_mm_day", DoubleType())],
    "energy_reference_et_proxy": [StructField("et0_mm_day", DoubleType())],
    "energy_freeze_thaw_transition_energy": [StructField("ft_energy", DoubleType())],
}

TABLE_SCHEMAS: dict[str, StructType] = {
    name: foundation_table_schema(fields) for name, fields in _VALUE_FIELDS.items()
}
