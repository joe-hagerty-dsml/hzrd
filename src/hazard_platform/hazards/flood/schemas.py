"""Output schema for the Flood Support hazard model.

Registered key: ``gold.grid_daily_flood``. Mirrors the
``grid_daily_<hazard>`` naming used across the platform.
"""

from __future__ import annotations

from pyspark.sql.types import (
    BooleanType,
    DoubleType,
    IntegerType,
    StringType,
    StructField,
    StructType,
    TimestampType,
)

from hazard_platform.schemas._registry import register

HAZARD_DAILY_FLOOD = register(
    "gold",
    "grid_daily_flood",
    StructType([
        # Spatial keys
        StructField("h3_index_res9", StringType(), False),
        StructField("grid_cell_id", StringType(), False),
        StructField("h3_res7", StringType(), False),
        StructField("h3_res8", StringType(), False),
        StructField("centroid_lat", DoubleType(), False),
        StructField("centroid_lon", DoubleType(), False),
        # Temporal
        StructField("date", StringType(), False),
        StructField("timestamp", TimestampType(), False),
        StructField("forecast_issue_time", TimestampType(), True),
        StructField("forecast_valid_time", TimestampType(), True),
        StructField("forecast_horizon_hours", IntegerType(), True),
        # Met inputs
        StructField("min_temperature", DoubleType(), True),
        StructField("max_temperature", DoubleType(), True),
        StructField("mean_temperature", DoubleType(), True),
        StructField("precipitation", DoubleType(), True),
        # Phase partition + snowpack
        StructField("wet_bulb_temperature", DoubleType(), True),
        StructField("liquid_fraction", DoubleType(), True),
        StructField("liquid_precipitation_mm", DoubleType(), True),
        StructField("snowfall_swe_mm", DoubleType(), True),
        StructField("snowpack_swe_mm", DoubleType(), True),
        StructField("snowmelt_mm", DoubleType(), True),
        StructField("rain_on_snow_support", DoubleType(), True),
        # Total water input
        StructField("water_input_mm", DoubleType(), True),
        # Runoff generation
        StructField("runoff_coefficient", DoubleType(), True),
        StructField("surface_runoff_mm", DoubleType(), True),
        StructField("infiltration_mm", DoubleType(), True),
        StructField("infiltration_excess_mm", DoubleType(), True),
        StructField("total_runoff_mm", DoubleType(), True),
        # Antecedent wetness
        StructField("antecedent_precipitation_3d", DoubleType(), True),
        StructField("antecedent_precipitation_7d", DoubleType(), True),
        StructField("antecedent_precipitation_30d", DoubleType(), True),
        StructField("saturation_persistence", DoubleType(), True),
        StructField("antecedent_wetness_index", DoubleType(), True),
        # Storm burst
        StructField("water_input_1d", DoubleType(), True),
        StructField("water_input_3d", DoubleType(), True),
        StructField("water_input_7d", DoubleType(), True),
        StructField("peak_water_input_7d", DoubleType(), True),
        StructField("burst_intensity", DoubleType(), True),
        # Terrain routing
        StructField("topographic_wetness_index", DoubleType(), True),
        StructField("relief_position", DoubleType(), True),
        StructField("flow_concentration_mm", DoubleType(), True),
        StructField("ponding_proxy_mm", DoubleType(), True),
        StructField("shallow_groundwater_proxy", DoubleType(), True),
        StructField("inundation_susceptibility", DoubleType(), True),
        # Composite + chronic + climatology
        StructField("flood_favorability", DoubleType(), True),
        StructField("chronic_flood_functional", DoubleType(), True),
        StructField("flood_climatology_mean", DoubleType(), True),
        StructField("flood_anomaly", DoubleType(), True),
        StructField("flood_percentile", DoubleType(), True),
        StructField("flood_hazard_index", DoubleType(), True),
        # Coverage / metadata
        StructField("coverage_flag", BooleanType(), True),
        StructField("source_forcing", StringType(), False),
        StructField("model_version", StringType(), False),
        StructField("config_version", StringType(), True),
        StructField("run_id", StringType(), False),
        StructField("confidence_score", DoubleType(), True),
        StructField("processing_timestamp", TimestampType(), False),
    ]),
)
