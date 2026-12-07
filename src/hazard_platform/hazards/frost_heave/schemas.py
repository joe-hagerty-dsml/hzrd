"""Output schema for the Frost Heave Support hazard model.

Registered key: ``gold.grid_daily_frost_heave``. Mirrors the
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

HAZARD_DAILY_FROST_HEAVE = register(
    "gold",
    "grid_daily_frost_heave",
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
        # Surface energy
        StructField("surface_temperature_c", DoubleType(), True),
        StructField("radiation_norm", DoubleType(), True),
        # Snowpack insulation
        StructField("snowfall_swe_mm", DoubleType(), True),
        StructField("snowpack_swe_mm", DoubleType(), True),
        StructField("snow_insulation_damping", DoubleType(), True),
        # Degree days + freezing index
        StructField("freezing_degree_days", DoubleType(), True),
        StructField("thawing_degree_days", DoubleType(), True),
        StructField("air_freezing_index", DoubleType(), True),
        # Freezing front
        StructField("frost_depth_m", DoubleType(), True),
        StructField("frost_penetration_rate_mm_day", DoubleType(), True),
        StructField("thermal_gradient_c_per_m", DoubleType(), True),
        # Soil water
        StructField("soil_saturation", DoubleType(), True),
        StructField("shallow_groundwater_proxy", DoubleType(), True),
        StructField("capillary_water_supply", DoubleType(), True),
        # Ice lensing
        StructField("frost_susceptibility", DoubleType(), True),
        StructField("frozen_state_support", DoubleType(), True),
        StructField("segregation_potential", DoubleType(), True),
        StructField("heave_rate_mm_day", DoubleType(), True),
        StructField("cumulative_heave_mm", DoubleType(), True),
        StructField("ice_richness", DoubleType(), True),
        # Thaw weakening
        StructField("thaw_support", DoubleType(), True),
        StructField("thaw_weakening_index", DoubleType(), True),
        # Cycling
        StructField("freeze_thaw_transition_support", DoubleType(), True),
        StructField("freeze_thaw_cycles_30d", DoubleType(), True),
        StructField("cyclic_loosening_index", DoubleType(), True),
        StructField("moisture_cycle_amplitude", DoubleType(), True),
        # Composite + temporal
        StructField("frost_heave_favorability", DoubleType(), True),
        StructField("chronic_frost_heave_functional", DoubleType(), True),
        # Climatology
        StructField("frost_heave_climatology_mean", DoubleType(), True),
        StructField("frost_heave_anomaly", DoubleType(), True),
        StructField("frost_heave_anomaly_normalized", DoubleType(), True),
        StructField("frost_heave_percentile", DoubleType(), True),
        # Support passthrough
        StructField("silt_fraction", DoubleType(), True),
        StructField("clay_fraction", DoubleType(), True),
        StructField("drainage_limitation", DoubleType(), True),
        # Hazard index
        StructField("frost_heave_hazard_index", DoubleType(), True),
        # Provenance
        StructField("source_forcing", StringType(), True),
        StructField("model_version", StringType(), True),
        StructField("config_version", StringType(), True),
        StructField("run_id", StringType(), True),
        StructField("processing_timestamp", TimestampType(), True),
        StructField("coverage_flag", BooleanType(), True),
        StructField("confidence_score", DoubleType(), True),
    ]),
)

__all__ = ["HAZARD_DAILY_FROST_HEAVE"]
