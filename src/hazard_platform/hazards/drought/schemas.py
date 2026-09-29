"""Output schema for the Drought hazard model.

Registered key: ``gold.grid_daily_drought``. Mirrors the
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

HAZARD_DAILY_DROUGHT = register(
    "gold",
    "grid_daily_drought",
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
        # ET0 + CWD daily
        StructField("et0_mm", DoubleType(), True),
        StructField("cwd_mm", DoubleType(), True),
        # Cumulative CWD windows
        StructField("cwd_30d", DoubleType(), True),
        StructField("cwd_90d", DoubleType(), True),
        StructField("cwd_180d", DoubleType(), True),
        StructField("cwd_365d", DoubleType(), True),
        # Antecedent precipitation
        StructField("antecedent_precipitation_30d", DoubleType(), True),
        StructField("antecedent_precipitation_90d", DoubleType(), True),
        # SPEI-style standardized P-PET anomaly
        StructField("spei_90d", DoubleType(), True),
        StructField("spei_365d", DoubleType(), True),
        # Dryness signals
        StructField("soil_dryness_persistence_30d", DoubleType(), True),
        StructField("desiccation_favorability", DoubleType(), True),
        # Static modifier + composite
        StructField("shrink_swell_susceptibility", DoubleType(), True),
        StructField("shrink_swell_exposure", DoubleType(), True),
        # Chronic + climatology + final
        StructField("chronic_drought_functional", DoubleType(), True),
        StructField("drought_climatology_mean", DoubleType(), True),
        StructField("drought_anomaly", DoubleType(), True),
        StructField("drought_percentile", DoubleType(), True),
        StructField("drought_hazard_index", DoubleType(), True),
        # The five normalized terms the index is a weighted sum of,
        # persisted so the weights can be fitted against outcomes.
        # DOMAIN-RELATIVE: pooled min-max across the panel, so these are
        # comparable within a run and not between runs.
        StructField("component_cwd_medium_n", DoubleType(), True),
        StructField("component_spei_long_n", DoubleType(), True),
        StructField("component_dryness_persistence_n", DoubleType(), True),
        StructField("component_chronic_n", DoubleType(), True),
        StructField("component_shrink_swell_n", DoubleType(), True),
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
