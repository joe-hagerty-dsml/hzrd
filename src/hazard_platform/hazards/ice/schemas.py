"""Output schemas for the ice accretion hazard model."""

from __future__ import annotations

from pyspark.sql.types import (
    BooleanType,
    DoubleType,
    StringType,
    StructField,
    StructType,
    TimestampType,
)

from hazard_platform.schemas._registry import register

HAZARD_DAILY_ICE = register(
    "gold", "grid_daily_ice", StructType([
        StructField("h3_index_res9", StringType(), False),
        StructField("grid_cell_id", StringType(), False),
        StructField("h3_res7", StringType(), False),
        StructField("h3_res8", StringType(), False),
        StructField("centroid_lat", DoubleType(), False),
        StructField("centroid_lon", DoubleType(), False),
        StructField("date", StringType(), False),
        StructField("timestamp", TimestampType(), False),
        # Core forcings
        StructField("min_temperature", DoubleType(), True),
        StructField("max_temperature", DoubleType(), True),
        StructField("mean_temperature", DoubleType(), True),
        StructField("precipitation", DoubleType(), True),
        StructField("humidity", DoubleType(), True),
        StructField("wind_speed", DoubleType(), True),
        # Derived icing
        StructField("freezing_opportunity", DoubleType(), True),
        StructField("liquid_equivalent_precipitation", DoubleType(), True),
        StructField("near_freezing_precipitation", DoubleType(), True),
        StructField("wetness_retention", DoubleType(), True),
        StructField("icing_efficiency", DoubleType(), True),
        StructField("icing_baseline", DoubleType(), True),
        # Absolute accretion (Jones model) - millimetres and kg/m, unlike the
        # domain-relative index, so these are comparable across runs and
        # against a design value.
        StructField("radial_ice_mm", DoubleType(), True),
        StructField("standing_radial_ice_mm", DoubleType(), True),
        StructField("ice_load_kg_m", DoubleType(), True),
        # Temporal
        StructField("cumulative_icing_exposure_3d", DoubleType(), True),
        StructField("cumulative_icing_exposure_7d", DoubleType(), True),
        StructField("cumulative_icing_exposure_30d", DoubleType(), True),
        StructField("chronic_icing_functional", DoubleType(), True),
        StructField("icing_exceedance_count_7d", DoubleType(), True),
        # Climatology
        StructField("icing_climatology_mean", DoubleType(), True),
        StructField("icing_anomaly", DoubleType(), True),
        StructField("icing_anomaly_normalized", DoubleType(), True),
        StructField("icing_percentile", DoubleType(), True),
        # Final
        StructField("ice_hazard_index", DoubleType(), True),
        # Coverage + metadata
        StructField("coverage_flag", BooleanType(), True),
        StructField("source_forcing", StringType(), True),
        StructField("model_version", StringType(), False),
        StructField("config_version", StringType(), True),
        StructField("run_id", StringType(), False),
        StructField("confidence_score", DoubleType(), True),
        StructField("processing_timestamp", TimestampType(), False),
    ]),
)
