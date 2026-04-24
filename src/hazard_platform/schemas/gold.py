"""Gold layer schema definitions.

Gold tables are analysis-ready, fully joined source-support tables
that serve as input to downstream hazard models.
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

GOLD_WIND_SOURCE_SUPPORT = register(
    "gold",
    "wind_source_support",
    StructType([
        StructField("h3_index_res9", StringType(), False),
        StructField("grid_cell_id", StringType(), False),
        StructField("h3_res7", StringType(), False),
        StructField("h3_res8", StringType(), False),
        StructField("centroid_lat", DoubleType(), False),
        StructField("centroid_lon", DoubleType(), False),
        StructField("valid_from", DateType(), False),
        StructField("valid_to", DateType(), True),
        StructField("elevation_m", DoubleType(), True),
        StructField("slope_deg", DoubleType(), True),
        StructField("z0_m", DoubleType(), True),
        StructField("roughness_class", StringType(), True),
        StructField("nlcd_class", IntegerType(), True),
        StructField("distance_to_coast_km", DoubleType(), True),
        StructField("marine_exposure", DoubleType(), True),
        StructField("gust_factor", DoubleType(), True),
        StructField("mean_speed_mps", DoubleType(), True),
        StructField("p50_speed_mps", DoubleType(), True),
        StructField("p75_speed_mps", DoubleType(), True),
        StructField("p90_speed_mps", DoubleType(), True),
        StructField("p95_speed_mps", DoubleType(), True),
        StructField("p99_speed_mps", DoubleType(), True),
        StructField("dominant_direction_deg", DoubleType(), True),
        StructField("_has_mock_sources", BooleanType(), False),
        StructField("_built_at", TimestampType(), False),
    ]),
)

GOLD_SOURCE_QUALITY_SUMMARY = register(
    "gold",
    "source_quality_summary",
    StructType([
        StructField("table_name", StringType(), False),
        StructField("layer", StringType(), False),
        StructField("check_name", StringType(), False),
        StructField("passed", BooleanType(), False),
        StructField("message", StringType(), True),
        StructField("row_count", IntegerType(), True),
        StructField("check_timestamp", TimestampType(), False),
    ]),
)

GOLD_SOURCE_SUPPORT = register(
    "gold",
    "source_support",
    StructType([
        # Spatial keys
        StructField("h3_index_res9", StringType(), False),
        StructField("grid_cell_id", StringType(), False),
        StructField("h3_res7", StringType(), False),
        StructField("h3_res8", StringType(), False),
        StructField("centroid_lat", DoubleType(), False),
        StructField("centroid_lon", DoubleType(), False),
        # Temporal
        StructField("valid_from", DateType(), False),
        StructField("valid_to", DateType(), True),
        # Terrain features
        StructField("elevation_m", DoubleType(), True),
        StructField("slope_deg", DoubleType(), True),
        StructField("aspect_deg", DoubleType(), True),
        # Soil features
        StructField("texture_class", StringType(), True),
        StructField("drainage_class", StringType(), True),
        StructField("ksat_um_per_s", DoubleType(), True),
        StructField("clay_pct", DoubleType(), True),
        StructField("sand_pct", DoubleType(), True),
        StructField("silt_pct", DoubleType(), True),
        StructField("organic_matter_pct", DoubleType(), True),
        # Land cover features
        StructField("nlcd_class", IntegerType(), True),
        StructField("canopy_height_m", DoubleType(), True),
        StructField("canopy_cover_pct", DoubleType(), True),
        StructField("vegetation_density", DoubleType(), True),
        # Coastal features
        StructField("distance_to_coast_km", DoubleType(), True),
        StructField("nearest_coast_bearing_deg", DoubleType(), True),
        StructField("coastal_exposure_index", DoubleType(), True),
        # Marine features
        StructField("significant_wave_height_m", DoubleType(), True),
        StructField("max_wave_height_m", DoubleType(), True),
        StructField("storm_surge_m", DoubleType(), True),
        StructField("sea_surface_temp_c", DoubleType(), True),
        StructField("wind_speed_10m_mps", DoubleType(), True),
        # Provenance
        StructField("_has_mock_sources", BooleanType(), False),
        StructField("_built_at", TimestampType(), False),
    ]),
)

GOLD_CORROSION_SOURCE_SUPPORT = register(
    "gold",
    "corrosion_source_support",
    StructType([
        StructField("h3_index_res9", StringType(), False),
        StructField("grid_cell_id", StringType(), False),
        StructField("h3_res7", StringType(), False),
        StructField("h3_res8", StringType(), False),
        StructField("centroid_lat", DoubleType(), False),
        StructField("centroid_lon", DoubleType(), False),
        StructField("valid_from", DateType(), False),
        StructField("valid_to", DateType(), True),
        StructField("elevation_m", DoubleType(), True),
        StructField("slope_deg", DoubleType(), True),
        StructField("distance_to_coast_km", DoubleType(), True),
        StructField("coastal_exposure_index", DoubleType(), True),
        StructField("marine_exposure", DoubleType(), True),
        StructField("salt_spray_index", DoubleType(), True),
        StructField("chloride_loading_index", DoubleType(), True),
        StructField("sulfur_loading_index", DoubleType(), True),
        StructField("tow_fraction", DoubleType(), True),
        StructField("tow_class", StringType(), True),
        StructField("_has_mock_sources", BooleanType(), False),
        StructField("_built_at", TimestampType(), False),
    ]),
)

GOLD_SOIL_SOURCE_SUPPORT = register(
    "gold",
    "soil_source_support",
    StructType([
        StructField("h3_index_res9", StringType(), False),
        StructField("grid_cell_id", StringType(), False),
        StructField("h3_res7", StringType(), False),
        StructField("h3_res8", StringType(), False),
        StructField("centroid_lat", DoubleType(), False),
        StructField("centroid_lon", DoubleType(), False),
        StructField("valid_from", DateType(), False),
        StructField("valid_to", DateType(), True),
        StructField("elevation_m", DoubleType(), True),
        StructField("slope_deg", DoubleType(), True),
        StructField("texture_class", StringType(), True),
        StructField("drainage_class", StringType(), True),
        StructField("hydrologic_group", StringType(), True),
        StructField("infiltration_capacity_mm_hr", DoubleType(), True),
        StructField("storage_capacity_mm", DoubleType(), True),
        StructField("runoff_coefficient", DoubleType(), True),
        StructField("drainage_factor", DoubleType(), True),
        StructField("topographic_wetness_index", DoubleType(), True),
        StructField("surface_wetness_index", DoubleType(), True),
        StructField("lateral_redistribution_factor", DoubleType(), True),
        StructField("_has_mock_sources", BooleanType(), False),
        StructField("_built_at", TimestampType(), False),
    ]),
)

GOLD_THERMAL_SOURCE_SUPPORT = register(
    "gold",
    "thermal_source_support",
    StructType([
        StructField("h3_index_res9", StringType(), False),
        StructField("grid_cell_id", StringType(), False),
        StructField("h3_res7", StringType(), False),
        StructField("h3_res8", StringType(), False),
        StructField("centroid_lat", DoubleType(), False),
        StructField("centroid_lon", DoubleType(), False),
        StructField("valid_from", DateType(), False),
        StructField("valid_to", DateType(), True),
        StructField("elevation_m", DoubleType(), True),
        StructField("slope_deg", DoubleType(), True),
        StructField("aspect_deg", DoubleType(), True),
        StructField("nlcd_class", IntegerType(), True),
        StructField("canopy_height_m", DoubleType(), True),
        StructField("canopy_cover_pct", DoubleType(), True),
        StructField("vegetation_density", DoubleType(), True),
        StructField("_has_mock_sources", BooleanType(), False),
        StructField("_built_at", TimestampType(), False),
    ]),
)

GOLD_ICE_SOURCE_SUPPORT = register(
    "gold",
    "ice_source_support",
    StructType([
        StructField("h3_index_res9", StringType(), False),
        StructField("grid_cell_id", StringType(), False),
        StructField("h3_res7", StringType(), False),
        StructField("h3_res8", StringType(), False),
        StructField("centroid_lat", DoubleType(), False),
        StructField("centroid_lon", DoubleType(), False),
        StructField("valid_from", DateType(), False),
        StructField("valid_to", DateType(), True),
        StructField("elevation_m", DoubleType(), True),
        StructField("slope_deg", DoubleType(), True),
        StructField("distance_to_coast_km", DoubleType(), True),
        StructField("coastal_exposure_index", DoubleType(), True),
        StructField("nlcd_class", IntegerType(), True),
        StructField("canopy_height_m", DoubleType(), True),
        StructField("_has_mock_sources", BooleanType(), False),
        StructField("_built_at", TimestampType(), False),
    ]),
)
