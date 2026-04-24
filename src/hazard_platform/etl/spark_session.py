"""Spark session management for local and Databricks environments."""

from __future__ import annotations

import logging

from pyspark.sql import SparkSession

logger = logging.getLogger(__name__)


def get_or_create_spark(
    app_name: str = "hazard-platform",
    config: dict[str, str] | None = None,
    enable_delta: bool = True,
) -> SparkSession:
    """Get or create a SparkSession with Delta Lake support.

    In Databricks, returns the existing session. Locally, creates a new session
    with Delta Lake extensions configured.

    Args:
        app_name: Spark application name.
        config: Additional Spark configuration key-value pairs.
        enable_delta: Whether to enable Delta Lake extensions.

    Returns:
        Configured SparkSession.
    """
    builder = SparkSession.builder.appName(app_name)

    if enable_delta:
        builder = (
            builder
            .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
            .config(
                "spark.sql.catalog.spark_catalog",
                "org.apache.spark.sql.delta.catalog.DeltaCatalog",
            )
        )

    if config:
        for key, value in config.items():
            builder = builder.config(key, value)

    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    logger.info("SparkSession initialized: app_name=%s", app_name)
    return spark
