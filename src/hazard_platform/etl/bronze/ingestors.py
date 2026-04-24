"""Source-specific bronze ingestors."""

from __future__ import annotations

from pyspark.sql import SparkSession

from hazard_platform.etl.bronze.base import BronzeIngestor
from hazard_platform.schemas.bronze import (
    BRONZE_COAST,
    BRONZE_LANDCOVER,
    BRONZE_MARINE,
    BRONZE_SOILS,
    BRONZE_TERRAIN,
    BRONZE_WIND,
)


def create_terrain_ingestor(spark: SparkSession) -> BronzeIngestor:
    """Create a bronze ingestor for terrain data.

    Args:
        spark: Active SparkSession.

    Returns:
        Configured BronzeIngestor for terrain data.
    """
    return BronzeIngestor(spark=spark, schema=BRONZE_TERRAIN, source_name="terrain")


def create_soils_ingestor(spark: SparkSession) -> BronzeIngestor:
    """Create a bronze ingestor for soils data.

    Args:
        spark: Active SparkSession.

    Returns:
        Configured BronzeIngestor for soils data.
    """
    return BronzeIngestor(spark=spark, schema=BRONZE_SOILS, source_name="soils")


def create_landcover_ingestor(spark: SparkSession) -> BronzeIngestor:
    """Create a bronze ingestor for land cover data.

    Args:
        spark: Active SparkSession.

    Returns:
        Configured BronzeIngestor for land cover data.
    """
    return BronzeIngestor(spark=spark, schema=BRONZE_LANDCOVER, source_name="landcover")


def create_coast_ingestor(spark: SparkSession) -> BronzeIngestor:
    """Create a bronze ingestor for coastal distance data.

    Args:
        spark: Active SparkSession.

    Returns:
        Configured BronzeIngestor for coastal distance data.
    """
    return BronzeIngestor(spark=spark, schema=BRONZE_COAST, source_name="coast")


def create_marine_ingestor(spark: SparkSession) -> BronzeIngestor:
    """Create a bronze ingestor for marine exposure data.

    Args:
        spark: Active SparkSession.

    Returns:
        Configured BronzeIngestor for marine exposure data.
    """
    return BronzeIngestor(spark=spark, schema=BRONZE_MARINE, source_name="marine")


def create_wind_ingestor(spark: SparkSession) -> BronzeIngestor:
    """Create a bronze ingestor for wind observation data.

    Args:
        spark: Active SparkSession.

    Returns:
        Configured BronzeIngestor for wind data.
    """
    return BronzeIngestor(spark=spark, schema=BRONZE_WIND, source_name="wind")
