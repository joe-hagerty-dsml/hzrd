"""Output schema for the Tropical Cyclone hazard model.

Registered key: ``gold.grid_daily_tropical_cyclone``, matching the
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

HAZARD_DAILY_TROPICAL_CYCLONE = register(
    "gold",
    "grid_daily_tropical_cyclone",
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
        # Which storm, if any. Null on a quiet day, which is almost all of
        # them - the column is what makes a non-zero index traceable to a
        # named system rather than to an unexplained number.
        StructField("storm_id", StringType(), True),
        StructField("storm_name", StringType(), True),
        StructField("storm_status", StringType(), True),
        StructField("distance_to_centre_km", DoubleType(), True),
        # Wind field
        StructField("peak_wind_mps", DoubleType(), True),
        StructField("peak_wind_kt", DoubleType(), True),
        StructField("saffir_simpson_category", DoubleType(), True),
        StructField("dynamic_pressure_pa", DoubleType(), True),
        StructField("wind_damage_potential", DoubleType(), True),
        # Event accumulation
        StructField("tropical_storm_hours", DoubleType(), True),
        StructField("hurricane_hours", DoubleType(), True),
        StructField("integrated_wind_energy", DoubleType(), True),
        # Surge exposure
        StructField("onshore_component", DoubleType(), True),
        StructField("surge_exposure", DoubleType(), True),
        # Composite
        StructField("tropical_cyclone_favorability", DoubleType(), True),
        StructField("tropical_cyclone_hazard_index", DoubleType(), True),
        # Support passthrough
        StructField("elevation_m", DoubleType(), True),
        StructField("distance_to_coast_km", DoubleType(), True),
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

__all__ = ["HAZARD_DAILY_TROPICAL_CYCLONE"]
