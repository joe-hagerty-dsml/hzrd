"""Source-specific silver harmonizers."""

from __future__ import annotations

from pyspark.sql import SparkSession

from hazard_platform.etl.silver.base import SilverHarmonizer
from hazard_platform.schemas.silver import (
    SILVER_COAST,
    SILVER_LANDCOVER,
    SILVER_MARINE,
    SILVER_SOILS,
    SILVER_TERRAIN,
    SILVER_WIND,
    SILVER_OBS_TEMPERATURE,
    SILVER_OBS_PRECIPITATION,
    SILVER_OBS_HUMIDITY,
    SILVER_OBS_CHEMISTRY,
)


def create_terrain_harmonizer(spark: SparkSession) -> SilverHarmonizer:
    """Create a silver harmonizer for terrain data.

    Args:
        spark: Active SparkSession.

    Returns:
        Configured SilverHarmonizer for terrain data.
    """
    return SilverHarmonizer(
        spark=spark, schema=SILVER_TERRAIN,
        source_name="terrain", temporal_strategy="snapshot",
    )


def create_soils_harmonizer(spark: SparkSession) -> SilverHarmonizer:
    """Create a silver harmonizer for soils data.

    Args:
        spark: Active SparkSession.

    Returns:
        Configured SilverHarmonizer for soils data.
    """
    return SilverHarmonizer(
        spark=spark, schema=SILVER_SOILS,
        source_name="soils", temporal_strategy="snapshot",
    )


def create_landcover_harmonizer(spark: SparkSession) -> SilverHarmonizer:
    """Create a silver harmonizer for land cover data.

    Args:
        spark: Active SparkSession.

    Returns:
        Configured SilverHarmonizer for land cover data.
    """
    return SilverHarmonizer(
        spark=spark, schema=SILVER_LANDCOVER,
        source_name="landcover", temporal_strategy="snapshot",
    )


def create_coast_harmonizer(spark: SparkSession) -> SilverHarmonizer:
    """Create a silver harmonizer for coastal distance data.

    Args:
        spark: Active SparkSession.

    Returns:
        Configured SilverHarmonizer for coastal distance data.
    """
    return SilverHarmonizer(
        spark=spark, schema=SILVER_COAST,
        source_name="coast", temporal_strategy="snapshot",
    )


def create_marine_harmonizer(spark: SparkSession) -> SilverHarmonizer:
    """Create a silver harmonizer for marine exposure data.

    Args:
        spark: Active SparkSession.

    Returns:
        Configured SilverHarmonizer for marine exposure data.
    """
    return SilverHarmonizer(
        spark=spark, schema=SILVER_MARINE,
        source_name="marine", temporal_strategy="time_series",
    )


def create_wind_harmonizer(spark: SparkSession) -> SilverHarmonizer:
    """Create a silver harmonizer for wind observation data.

    Args:
        spark: Active SparkSession.

    Returns:
        Configured SilverHarmonizer for wind data.
    """
    return SilverHarmonizer(
        spark=spark, schema=SILVER_WIND,
        source_name="wind", temporal_strategy="time_series",
    )


def create_temperature_harmonizer(spark: SparkSession) -> SilverHarmonizer:
    """Create a silver harmonizer for temperature observation data."""
    return SilverHarmonizer(
        spark=spark, schema=SILVER_OBS_TEMPERATURE,
        source_name="temperature", temporal_strategy="time_series",
    )


def create_precipitation_harmonizer(spark: SparkSession) -> SilverHarmonizer:
    """Create a silver harmonizer for precipitation observation data."""
    return SilverHarmonizer(
        spark=spark, schema=SILVER_OBS_PRECIPITATION,
        source_name="precipitation", temporal_strategy="time_series",
    )


def create_humidity_harmonizer(spark: SparkSession) -> SilverHarmonizer:
    """Create a silver harmonizer for humidity observation data."""
    return SilverHarmonizer(
        spark=spark, schema=SILVER_OBS_HUMIDITY,
        source_name="humidity", temporal_strategy="time_series",
    )


def create_chemistry_harmonizer(spark: SparkSession) -> SilverHarmonizer:
    """Create a silver harmonizer for atmospheric chemistry data."""
    return SilverHarmonizer(
        spark=spark, schema=SILVER_OBS_CHEMISTRY,
        source_name="chemistry", temporal_strategy="time_series",
    )
