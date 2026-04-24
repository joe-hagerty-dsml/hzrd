"""ETL pipelines for medallion architecture (bronze / silver / gold)."""

from hazard_platform.etl.spark_session import get_or_create_spark

__all__ = ["get_or_create_spark"]
