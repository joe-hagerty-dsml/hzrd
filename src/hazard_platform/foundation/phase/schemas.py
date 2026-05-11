"""StructType definitions for ``foundation.grid_daily_phase_*`` tables."""

from __future__ import annotations

from pyspark.sql.types import DoubleType, IntegerType, StructField, StructType

from hazard_platform.foundation._base import foundation_table_schema

_VALUE_FIELDS: dict[str, list[StructField]] = {
    "grid_daily_phase_liquid_fraction": [
        StructField("f_liq", DoubleType()),
        StructField("t_wetbulb_c", DoubleType()),
    ],
    "grid_daily_phase_snow_fraction": [
        StructField("f_snow", DoubleType()),
    ],
    "grid_daily_phase_freezing_rain_support": [
        StructField("fr_support", DoubleType()),
    ],
    "grid_daily_phase_wet_snow_support": [
        StructField("ws_support", DoubleType()),
    ],
    "grid_daily_phase_mixed_precip_support": [
        StructField("mixed_support", IntegerType()),
    ],
    "grid_daily_phase_rain_on_snow_support": [
        StructField("ros_support", DoubleType()),
    ],
    "grid_daily_phase_near_freezing_precipitation": [
        StructField("p_near_freezing_mm", DoubleType()),
    ],
    "grid_daily_phase_liquid_equivalent_precipitation": [
        StructField("p_liquid_mm", DoubleType()),
    ],
    "grid_daily_phase_snow_water_equivalent_proxy": [
        StructField("swe_proxy_mm", DoubleType()),
    ],
}

TABLE_SCHEMAS: dict[str, StructType] = {
    name: foundation_table_schema(fields) for name, fields in _VALUE_FIELDS.items()
}
