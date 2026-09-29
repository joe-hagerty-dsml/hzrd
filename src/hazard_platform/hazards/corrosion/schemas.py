"""Output schemas for the atmospheric corrosion hazard model."""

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

HAZARD_DAILY_CORROSION = register(
    "gold",
    "grid_daily_corrosion",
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
        # Core chemistry / wetness
        StructField("chloride_loading", DoubleType(), True),
        StructField("sulfur_loading", DoubleType(), True),
        # ISO 9223:2012 first-year corrosion rate and corrosivity
        # category - absolute micrometres per year, unlike the index.
        StructField("corrosion_rate_um_yr", DoubleType(), True),
        StructField("iso9223_category", StringType(), True),
        # "measured" when a real deposition field reached the dose-response,
        # "blended-loading" when it fell back to the ranking-oriented blend.
        StructField("iso9223_input", StringType(), True),
        StructField("marine_chloride_loading", DoubleType(), True),
        StructField("time_of_wetness", DoubleType(), True),
        StructField("wet_dry_cycles", DoubleType(), True),
        StructField("temperature_factor", DoubleType(), True),
        StructField("corrosion_baseline", DoubleType(), True),
        # Temporal features
        StructField("tow_rolling_mean_30d", DoubleType(), True),
        StructField("cumulative_corrosion_exposure_30d", DoubleType(), True),
        StructField("cumulative_corrosion_exposure_90d", DoubleType(), True),
        StructField("cumulative_corrosion_exposure_365d", DoubleType(), True),
        StructField("chronic_corrosion_functional", DoubleType(), True),
        # Climatology / anomaly
        StructField("corrosion_climatology_mean", DoubleType(), True),
        StructField("corrosion_anomaly", DoubleType(), True),
        StructField("corrosion_anomaly_normalized", DoubleType(), True),
        StructField("corrosion_percentile", DoubleType(), True),
        # Final
        StructField("corrosion_hazard_index", DoubleType(), True),
        # Support factors (carried through)
        StructField("marine_exposure_index", DoubleType(), True),
        # Coverage
        StructField("coverage_flag", BooleanType(), True),
        # Metadata
        StructField("source_forcing", StringType(), True),
        StructField("model_version", StringType(), False),
        StructField("config_version", StringType(), True),
        StructField("run_id", StringType(), False),
        StructField("confidence_score", DoubleType(), True),
        StructField("processing_timestamp", TimestampType(), False),
    ]),
)
