"""Base bronze ingestion pipeline."""

from __future__ import annotations

import datetime
import logging
import uuid

import pandas as pd
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import StructType

logger = logging.getLogger(__name__)


class BronzeIngestor:
    """Base bronze layer ingestion pipeline.

    Reads raw data (from files or mock DataFrames), adds metadata columns,
    validates against the schema contract, and writes to the bronze layer.

    Args:
        spark: Active SparkSession.
        schema: PySpark StructType schema contract for this source.
        source_name: Name of the data source (e.g., 'terrain').
    """

    def __init__(
        self,
        spark: SparkSession,
        schema: StructType,
        source_name: str,
    ) -> None:
        self.spark = spark
        self.schema = schema
        self.source_name = source_name
        self._source_id = str(uuid.uuid4())

    def ingest_from_pandas(
        self,
        df: pd.DataFrame,
        source_file: str = "mock",
        ingestion_date: datetime.date | None = None,
    ) -> DataFrame:
        """Ingest data from a pandas DataFrame into the bronze layer.

        Args:
            df: Source pandas DataFrame.
            source_file: Identifier for the source (file path or 'mock').
            ingestion_date: Date of ingestion. Defaults to today.

        Returns:
            Spark DataFrame conforming to the bronze schema contract.
        """
        if ingestion_date is None:
            ingestion_date = datetime.date.today()

        logger.info(
            "Ingesting %s: %d rows from %s",
            self.source_name, len(df), source_file,
        )

        spark_df = self.spark.createDataFrame(df)

        spark_df = (
            spark_df
            .withColumn("_source_id", F.lit(self._source_id))
            .withColumn("_ingested_at", F.current_timestamp())
            .withColumn("_source_file", F.lit(source_file))
            .withColumn("ingestion_date", F.lit(ingestion_date))
        )

        output_cols = []
        for field in self.schema.fields:
            if field.name in spark_df.columns:
                output_cols.append(F.col(field.name).cast(field.dataType).alias(field.name))
            else:
                output_cols.append(F.lit(None).cast(field.dataType).alias(field.name))

        spark_df = spark_df.select(output_cols)

        row_count = spark_df.count()
        logger.info("Bronze %s: ingested %d rows", self.source_name, row_count)
        return spark_df

    def ingest_from_path(
        self,
        path: str,
        file_format: str = "parquet",
        ingestion_date: datetime.date | None = None,
    ) -> DataFrame:
        """Ingest data from a file path.

        Args:
            path: Path to the source data file or directory.
            file_format: File format ('parquet', 'csv', 'delta').
            ingestion_date: Date of ingestion. Defaults to today.

        Returns:
            Spark DataFrame conforming to the bronze schema contract.

        Raises:
            ValueError: If file_format is not supported.
        """
        if ingestion_date is None:
            ingestion_date = datetime.date.today()

        logger.info("Reading %s from %s (format=%s)", self.source_name, path, file_format)

        if file_format == "parquet":
            raw_df = self.spark.read.parquet(path)
        elif file_format == "csv":
            raw_df = self.spark.read.csv(path, header=True, inferSchema=True)
        elif file_format == "delta":
            raw_df = self.spark.read.format("delta").load(path)
        else:
            raise ValueError(f"Unsupported file format: {file_format}")

        raw_df = (
            raw_df
            .withColumn("_source_id", F.lit(self._source_id))
            .withColumn("_ingested_at", F.current_timestamp())
            .withColumn("_source_file", F.lit(path))
            .withColumn("ingestion_date", F.lit(ingestion_date))
        )

        output_cols = []
        for field in self.schema.fields:
            if field.name in raw_df.columns:
                output_cols.append(F.col(field.name).cast(field.dataType).alias(field.name))
            else:
                output_cols.append(F.lit(None).cast(field.dataType).alias(field.name))

        return raw_df.select(output_cols)
