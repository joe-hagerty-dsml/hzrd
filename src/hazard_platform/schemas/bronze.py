"""Bronze layer schema definitions.

All bronze schemas include metadata columns added during ingestion:
- _source_id: Unique identifier for the data source
- _ingested_at: Timestamp of ingestion
- _source_file: Path to the source file
- ingestion_date: Date partition column
"""

from __future__ import annotations

from pyspark.sql.types import (
    DateType,
    DoubleType,
    IntegerType,
    StringType,
    StructField,
    StructType,
    TimestampType,
)

from hazard_platform.schemas._registry import register

_META_FIELDS = [
    StructField("_source_id", StringType(), False),
    StructField("_ingested_at", TimestampType(), False),
    StructField("_source_file", StringType(), False),
    StructField("ingestion_date", DateType(), False),
]

BRONZE_TERRAIN = register(
    "bronze",
    "terrain",
    StructType([
        StructField("latitude", DoubleType(), False),
        StructField("longitude", DoubleType(), False),
        StructField("elevation_m", DoubleType(), True),
        StructField("slope_deg", DoubleType(), True),
        StructField("aspect_deg", DoubleType(), True),
        *_META_FIELDS,
    ]),
)

BRONZE_SOILS = register(
    "bronze",
    "soils",
    StructType([
        StructField("latitude", DoubleType(), False),
        StructField("longitude", DoubleType(), False),
        StructField("mukey", StringType(), True),
        StructField("texture_class", StringType(), True),
        StructField("drainage_class", StringType(), True),
        StructField("ksat_um_per_s", DoubleType(), True),
        StructField("depth_cm", DoubleType(), True),
        StructField("clay_pct", DoubleType(), True),
        StructField("sand_pct", DoubleType(), True),
        StructField("silt_pct", DoubleType(), True),
        StructField("organic_matter_pct", DoubleType(), True),
        *_META_FIELDS,
    ]),
)

BRONZE_LANDCOVER = register(
    "bronze",
    "landcover",
    StructType([
        StructField("latitude", DoubleType(), False),
        StructField("longitude", DoubleType(), False),
        StructField("nlcd_class", IntegerType(), True),
        StructField("canopy_height_m", DoubleType(), True),
        StructField("canopy_cover_pct", DoubleType(), True),
        StructField("vegetation_density", DoubleType(), True),
        *_META_FIELDS,
    ]),
)

BRONZE_COAST = register(
    "bronze",
    "coast",
    StructType([
        StructField("latitude", DoubleType(), False),
        StructField("longitude", DoubleType(), False),
        StructField("distance_to_coast_km", DoubleType(), True),
        StructField("nearest_coast_bearing_deg", DoubleType(), True),
        StructField("coastal_exposure_index", DoubleType(), True),
        *_META_FIELDS,
    ]),
)

BRONZE_WIND = register(
    "bronze",
    "wind",
    StructType([
        StructField("latitude", DoubleType(), False),
        StructField("longitude", DoubleType(), False),
        StructField("timestamp", TimestampType(), False),
        StructField("wind_speed_mps", DoubleType(), True),
        StructField("wind_direction_deg", DoubleType(), True),
        StructField("gust_speed_mps", DoubleType(), True),
        StructField("measurement_height_m", DoubleType(), True),
        StructField("station_id", StringType(), True),
        *_META_FIELDS,
    ]),
)

BRONZE_MARINE = register(
    "bronze",
    "marine",
    StructType([
        StructField("latitude", DoubleType(), False),
        StructField("longitude", DoubleType(), False),
        StructField("date", DateType(), False),
        StructField("significant_wave_height_m", DoubleType(), True),
        StructField("max_wave_height_m", DoubleType(), True),
        StructField("storm_surge_m", DoubleType(), True),
        StructField("sea_surface_temp_c", DoubleType(), True),
        StructField("wind_speed_10m_mps", DoubleType(), True),
        *_META_FIELDS,
    ]),
)

BRONZE_TEMPERATURE = register(
    "bronze",
    "temperature",
    StructType([
        StructField("latitude", DoubleType(), False),
        StructField("longitude", DoubleType(), False),
        StructField("date", DateType(), False),
        StructField("temperature_min_c", DoubleType(), True),
        StructField("temperature_max_c", DoubleType(), True),
        StructField("temperature_mean_c", DoubleType(), True),
        StructField("station_id", StringType(), True),
        *_META_FIELDS,
    ]),
)

BRONZE_PRECIPITATION = register(
    "bronze",
    "precipitation",
    StructType([
        StructField("latitude", DoubleType(), False),
        StructField("longitude", DoubleType(), False),
        StructField("date", DateType(), False),
        StructField("precipitation_mm", DoubleType(), True),
        StructField("precipitation_type", StringType(), True),
        StructField("station_id", StringType(), True),
        *_META_FIELDS,
    ]),
)

BRONZE_HUMIDITY = register(
    "bronze",
    "humidity",
    StructType([
        StructField("latitude", DoubleType(), False),
        StructField("longitude", DoubleType(), False),
        StructField("date", DateType(), False),
        StructField("relative_humidity_mean_pct", DoubleType(), True),
        StructField("relative_humidity_min_pct", DoubleType(), True),
        StructField("relative_humidity_max_pct", DoubleType(), True),
        StructField("specific_humidity_g_kg", DoubleType(), True),
        StructField("station_id", StringType(), True),
        *_META_FIELDS,
    ]),
)

BRONZE_CHEMISTRY = register(
    "bronze",
    "chemistry",
    StructType([
        StructField("latitude", DoubleType(), False),
        StructField("longitude", DoubleType(), False),
        StructField("date", DateType(), False),
        StructField("chloride_dry_mg_m2_day", DoubleType(), True),
        StructField("chloride_wet_mg_m2_day", DoubleType(), True),
        StructField("chloride_concentration_mg_l", DoubleType(), True),
        StructField("sulfur_dry_mg_m2_day", DoubleType(), True),
        StructField("sulfur_wet_mg_m2_day", DoubleType(), True),
        StructField("station_id", StringType(), True),
        *_META_FIELDS,
    ]),
)
