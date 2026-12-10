"""Output schema for the Salt Spray / Marine Aerosol hazard model.

Registered key: ``gold.grid_daily_salt_spray``. Mirrors the
``grid_daily_<hazard>`` naming used across the platform.

The four ``chloride_*`` columns are deliberately named and scaled to match
what ``hazards.corrosion`` consumes as its ``chem_df``, so this table can
replace the constant chemistry stub that currently feeds it.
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

HAZARD_DAILY_SALT_SPRAY = register(
    "gold",
    "grid_daily_salt_spray",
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
        # Met + wind-hazard inputs
        StructField("mean_temperature", DoubleType(), True),
        StructField("precipitation", DoubleType(), True),
        StructField("relative_humidity_pct", DoubleType(), True),
        StructField("wind_speed_mps", DoubleType(), True),
        StructField("wind_direction_deg", DoubleType(), True),
        # Generation
        StructField("generation_wind_mps", DoubleType(), True),
        StructField("whitecap_fraction", DoubleType(), True),
        StructField("onshore_alignment", DoubleType(), True),
        StructField("source_strength", DoubleType(), True),
        StructField("onshore_event_count_30d", DoubleType(), True),
        # Transport
        StructField("transport_decay_length_km", DoubleType(), True),
        StructField("airborne_salt_concentration", DoubleType(), True),
        StructField("coastal_exposure", DoubleType(), True),
        StructField("wind_shelter", DoubleType(), True),
        # Deposition + washoff
        StructField("dry_deposition_mg_m2_day", DoubleType(), True),
        StructField("wet_deposition_mg_m2_day", DoubleType(), True),
        StructField("total_deposition_mg_m2_day", DoubleType(), True),
        StructField("washoff_efficiency", DoubleType(), True),
        StructField("surface_salt_load_mg_m2", DoubleType(), True),
        StructField("esdd_mg_cm2", DoubleType(), True),
        # Chemistry handoff — the columns hazards.corrosion consumes
        StructField("chloride_dry_mg_m2_day", DoubleType(), True),
        StructField("chloride_wet_mg_m2_day", DoubleType(), True),
        StructField("chloride_total_mg_m2_day", DoubleType(), True),
        StructField("chloride_concentration_mg_l", DoubleType(), True),
        # Surface state + flashover
        StructField("surface_wetness", DoubleType(), True),
        StructField("time_of_wetness", DoubleType(), True),
        StructField("surface_retention", DoubleType(), True),
        StructField("flashover_risk", DoubleType(), True),
        # Composite + temporal
        StructField("salt_spray_favorability", DoubleType(), True),
        StructField("chronic_salt_functional", DoubleType(), True),
        # Climatology
        StructField("salt_spray_climatology_mean", DoubleType(), True),
        StructField("salt_spray_anomaly", DoubleType(), True),
        StructField("salt_spray_anomaly_normalized", DoubleType(), True),
        StructField("salt_spray_percentile", DoubleType(), True),
        # Support passthrough
        StructField("distance_to_coast_km", DoubleType(), True),
        StructField("coast_bearing_deg", DoubleType(), True),
        StructField("fetch_km", DoubleType(), True),
        # Hazard index
        StructField("salt_spray_hazard_index", DoubleType(), True),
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

__all__ = ["HAZARD_DAILY_SALT_SPRAY"]
