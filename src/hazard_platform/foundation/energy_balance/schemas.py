"""StructType definitions for ``foundation.grid_daily_energy_*`` tables.

9 spec tables produced by :class:`EnergyBalanceFoundationPipeline`. Each
StructType is wrapped with :func:`foundation_table_schema` so it carries
the canonical spatial / temporal / metadata envelope.
"""

from __future__ import annotations

from pyspark.sql.types import DoubleType, StructField, StructType

from hazard_platform.foundation._base import foundation_table_schema

_VALUE_FIELDS: dict[str, list[StructField]] = {
    "grid_daily_energy_surface_temperature_proxy": [
        StructField("t_surface_c", DoubleType()),
        StructField("t_mean_c", DoubleType()),
    ],
    "grid_daily_energy_net_radiation_proxy": [
        StructField("r_net_w_m2", DoubleType()),
        StructField("albedo", DoubleType()),
    ],
    "grid_daily_energy_solar_warming_support": [
        StructField("solar_warming", DoubleType()),
    ],
    "grid_daily_energy_melt_support": [
        StructField("melt_support", DoubleType()),
    ],
    "grid_daily_energy_thaw_support": [
        StructField("thaw_support", DoubleType()),
        StructField("warming_rate_c_per_day", DoubleType()),
    ],
    "grid_daily_energy_drying_energy_support": [
        StructField("drying_energy", DoubleType()),
    ],
    "grid_daily_energy_evaporative_demand": [
        StructField("evap_demand_mm_day", DoubleType()),
    ],
    "grid_daily_energy_reference_et_proxy": [
        StructField("et0_mm_day", DoubleType()),
        StructField("et0_method", DoubleType()),  # encoded numerically per row
    ],
    "grid_daily_energy_freeze_thaw_transition": [
        StructField("ft_transition_support", DoubleType()),
    ],
}

TABLE_SCHEMAS: dict[str, StructType] = {
    name: foundation_table_schema(fields) for name, fields in _VALUE_FIELDS.items()
}
