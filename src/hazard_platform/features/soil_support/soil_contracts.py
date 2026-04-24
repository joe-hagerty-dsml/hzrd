"""Schema contracts for soil saturation precursor tables.

Registers all silver-level source-support and derived hydrologic schemas.
"""

from __future__ import annotations

from pyspark.sql.types import (
    BooleanType,
    DateType,
    DoubleType,
    IntegerType,
    StringType,
    StructField,
    StructType,
    TimestampType,
)

from hazard_platform.schemas._registry import register

_SPATIAL = [
    StructField("h3_index_res9", StringType(), False),
    StructField("grid_cell_id", StringType(), False),
    StructField("h3_res7", StringType(), False),
    StructField("h3_res8", StringType(), False),
    StructField("centroid_lat", DoubleType(), False),
    StructField("centroid_lon", DoubleType(), False),
]
_TEMPORAL = [
    StructField("valid_from", DateType(), False),
    StructField("valid_to", DateType(), True),
]
_PROV = [
    StructField("_is_mock", BooleanType(), False),
    StructField("_harmonized_at", TimestampType(), False),
]

# ── Meteorological forcing ──────────────────────────────────────────────────

SILVER_PRECIPITATION = register("silver", "precipitation", StructType([
    *_SPATIAL, *_TEMPORAL,
    StructField("date", DateType(), False),
    StructField("precipitation_mm", DoubleType(), True),
    *_PROV,
]))

SILVER_TEMPERATURE = register("silver", "temperature", StructType([
    *_SPATIAL, *_TEMPORAL,
    StructField("date", DateType(), False),
    StructField("temperature_min_c", DoubleType(), True),
    StructField("temperature_max_c", DoubleType(), True),
    StructField("temperature_mean_c", DoubleType(), True),
    *_PROV,
]))

SILVER_VPD = register("silver", "vpd", StructType([
    *_SPATIAL, *_TEMPORAL,
    StructField("date", DateType(), False),
    StructField("vpd_kpa", DoubleType(), True),
    *_PROV,
]))

SILVER_RADIATION = register("silver", "radiation", StructType([
    *_SPATIAL, *_TEMPORAL,
    StructField("date", DateType(), False),
    StructField("radiation_wm2", DoubleType(), True),
    *_PROV,
]))

SILVER_HUMIDITY = register("silver", "humidity", StructType([
    *_SPATIAL, *_TEMPORAL,
    StructField("date", DateType(), False),
    StructField("relative_humidity_pct", DoubleType(), True),
    *_PROV,
]))

# ── Soil property support ───────────────────────────────────────────────────

SILVER_SOIL_HYDROLOGIC_GROUP = register("silver", "soil_hydrologic_group", StructType([
    *_SPATIAL, *_TEMPORAL,
    StructField("hydrologic_group", StringType(), True),
    StructField("hydrologic_group_numeric", DoubleType(), True),
    *_PROV,
]))

SILVER_SOIL_DRAINAGE_CLASS = register("silver", "soil_drainage_class", StructType([
    *_SPATIAL, *_TEMPORAL,
    StructField("drainage_class", StringType(), True),
    StructField("drainage_coefficient", DoubleType(), True),
    *_PROV,
]))

SILVER_SOIL_PERMEABILITY = register("silver", "soil_permeability", StructType([
    *_SPATIAL, *_TEMPORAL,
    StructField("permeability_um_s", DoubleType(), True),
    *_PROV,
]))

SILVER_SOIL_AWC = register("silver", "soil_awc", StructType([
    *_SPATIAL, *_TEMPORAL,
    StructField("awc_cm_cm", DoubleType(), True),
    *_PROV,
]))

SILVER_SOIL_TEXTURE = register("silver", "soil_texture", StructType([
    *_SPATIAL, *_TEMPORAL,
    StructField("texture_class", StringType(), True),
    StructField("clay_pct", DoubleType(), True),
    StructField("sand_pct", DoubleType(), True),
    StructField("silt_pct", DoubleType(), True),
    *_PROV,
]))

SILVER_SOIL_RESTRICTIVE_DEPTH = register("silver", "soil_restrictive_depth", StructType([
    *_SPATIAL, *_TEMPORAL,
    StructField("restrictive_depth_cm", DoubleType(), True),
    StructField("depth_category", StringType(), True),
    *_PROV,
]))

SILVER_SOIL_WETNESS = register("silver", "soil_wetness", StructType([
    *_SPATIAL, *_TEMPORAL,
    StructField("depth_to_water_table_cm", DoubleType(), True),
    StructField("wetness_class", StringType(), True),
    *_PROV,
]))

# ── Terrain / topographic support ───────────────────────────────────────────

SILVER_FLOW_ACCUMULATION = register("silver", "flow_accumulation", StructType([
    *_SPATIAL, *_TEMPORAL,
    StructField("flow_accumulation_cells", DoubleType(), True),
    StructField("flow_accumulation_log", DoubleType(), True),
    *_PROV,
]))

SILVER_TWI = register("silver", "topographic_wetness_index", StructType([
    *_SPATIAL, *_TEMPORAL,
    StructField("twi", DoubleType(), True),
    *_PROV,
]))

SILVER_RELIEF_POSITION = register("silver", "relief_position", StructType([
    *_SPATIAL, *_TEMPORAL,
    StructField("relief_position", DoubleType(), True),
    *_PROV,
]))

# ── Derived hydrologic support ──────────────────────────────────────────────

SILVER_RUNOFF_COEFFICIENT = register("silver", "runoff_coefficient", StructType([
    *_SPATIAL, *_TEMPORAL,
    StructField("runoff_coefficient", DoubleType(), True),
    *_PROV,
]))

SILVER_INFILTRATION_CAPACITY = register("silver", "infiltration_capacity", StructType([
    *_SPATIAL, *_TEMPORAL,
    StructField("infiltration_capacity_mm_hr", DoubleType(), True),
    *_PROV,
]))

SILVER_DRAINAGE_FACTOR = register("silver", "drainage_factor", StructType([
    *_SPATIAL, *_TEMPORAL,
    StructField("drainage_factor", DoubleType(), True),
    *_PROV,
]))

SILVER_STORAGE_CAPACITY = register("silver", "storage_capacity", StructType([
    *_SPATIAL, *_TEMPORAL,
    StructField("storage_capacity_mm", DoubleType(), True),
    *_PROV,
]))

SILVER_SURFACE_WETNESS = register("silver", "surface_wetness", StructType([
    *_SPATIAL, *_TEMPORAL,
    StructField("surface_wetness_index", DoubleType(), True),
    *_PROV,
]))

SILVER_LATERAL_REDISTRIBUTION = register("silver", "lateral_redistribution", StructType([
    *_SPATIAL, *_TEMPORAL,
    StructField("lateral_redistribution_factor", DoubleType(), True),
    *_PROV,
]))

# ── Climatology ─────────────────────────────────────────────────────────────

SILVER_PRECIP_CLIMATOLOGY = register("silver", "precipitation_climatology", StructType([
    *_SPATIAL,
    StructField("period_type", StringType(), False),
    StructField("period_value", StringType(), False),
    StructField("mean_precip_mm", DoubleType(), True),
    StructField("p10_precip_mm", DoubleType(), True),
    StructField("p25_precip_mm", DoubleType(), True),
    StructField("p50_precip_mm", DoubleType(), True),
    StructField("p75_precip_mm", DoubleType(), True),
    StructField("p90_precip_mm", DoubleType(), True),
    StructField("p95_precip_mm", DoubleType(), True),
    StructField("p99_precip_mm", DoubleType(), True),
    *_PROV,
]))

SILVER_WETNESS_BASELINE = register("silver", "wetness_baseline", StructType([
    *_SPATIAL,
    StructField("period_type", StringType(), False),
    StructField("period_value", StringType(), False),
    StructField("mean_wetness_index", DoubleType(), True),
    StructField("p90_wetness_index", DoubleType(), True),
    *_PROV,
]))

SILVER_SATURATION_THRESHOLD = register("silver", "saturation_threshold", StructType([
    *_SPATIAL, *_TEMPORAL,
    StructField("saturation_threshold_mm", DoubleType(), True),
    StructField("field_capacity_mm", DoubleType(), True),
    StructField("wilting_point_mm", DoubleType(), True),
    *_PROV,
]))

# ── Forecast interfaces ─────────────────────────────────────────────────────

SILVER_FORECAST_PRECIP = register("silver", "forecast_precipitation", StructType([
    *_SPATIAL,
    StructField("forecast_issue_time", TimestampType(), False),
    StructField("forecast_valid_time", TimestampType(), False),
    StructField("forecast_horizon_hours", IntegerType(), False),
    StructField("forecast_precipitation_mm", DoubleType(), True),
    *_PROV,
]))

SILVER_FORECAST_TEMP = register("silver", "forecast_temperature", StructType([
    *_SPATIAL,
    StructField("forecast_issue_time", TimestampType(), False),
    StructField("forecast_valid_time", TimestampType(), False),
    StructField("forecast_horizon_hours", IntegerType(), False),
    StructField("forecast_temperature_mean_c", DoubleType(), True),
    *_PROV,
]))

SILVER_FORECAST_VPD = register("silver", "forecast_vpd", StructType([
    *_SPATIAL,
    StructField("forecast_issue_time", TimestampType(), False),
    StructField("forecast_valid_time", TimestampType(), False),
    StructField("forecast_horizon_hours", IntegerType(), False),
    StructField("forecast_vpd_kpa", DoubleType(), True),
    *_PROV,
]))

SILVER_FORECAST_RADIATION = register("silver", "forecast_radiation", StructType([
    *_SPATIAL,
    StructField("forecast_issue_time", TimestampType(), False),
    StructField("forecast_valid_time", TimestampType(), False),
    StructField("forecast_horizon_hours", IntegerType(), False),
    StructField("forecast_radiation_wm2", DoubleType(), True),
    *_PROV,
]))
