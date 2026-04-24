"""Base silver harmonization pipeline."""

from __future__ import annotations

import logging

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import StructType

logger = logging.getLogger(__name__)


class SilverHarmonizer:
    """Base silver layer harmonization pipeline.

    Takes a bronze DataFrame, performs spatial harmonization (lat/lon -> H3),
    temporal harmonization (add valid_from/valid_to), and schema alignment.

    Args:
        spark: Active SparkSession.
        schema: Target silver StructType schema.
        source_name: Name of the data source.
        h3_resolution: Target H3 resolution for spatial indexing.
        temporal_strategy: 'snapshot' or 'time_series'.
        parent_resolutions: H3 parent resolutions for hierarchical indices.
    """

    def __init__(
        self,
        spark: SparkSession,
        schema: StructType,
        source_name: str,
        h3_resolution: int = 9,
        temporal_strategy: str = "snapshot",
        parent_resolutions: list[int] | None = None,
    ) -> None:
        self.spark = spark
        self.schema = schema
        self.source_name = source_name
        self.h3_resolution = h3_resolution
        self.temporal_strategy = temporal_strategy
        self.parent_resolutions = parent_resolutions or [7, 8]

    def harmonize(
        self,
        bronze_df: DataFrame,
        is_mock: bool = True,
    ) -> DataFrame:
        """Harmonize a bronze DataFrame to silver schema.

        Performs spatial indexing (lat/lon to H3), temporal alignment,
        and schema validation.

        Args:
            bronze_df: Input bronze-layer Spark DataFrame.
            is_mock: Whether this data is synthetic/mocked.

        Returns:
            Spark DataFrame conforming to the silver schema contract.
        """
        logger.info("Harmonizing %s to silver layer", self.source_name)

        from hazard_platform.spatial.h3_utils import h3_to_lat, h3_to_lon, lat_lon_to_h3

        lat_lon_to_h3_udf = F.udf(
            lambda lat, lon: lat_lon_to_h3(lat, lon, self.h3_resolution)
        )
        h3_to_lat_udf = F.udf(lambda idx: h3_to_lat(idx))
        h3_to_lon_udf = F.udf(lambda idx: h3_to_lon(idx))

        df = bronze_df.withColumn(
            "h3_index_res9",
            lat_lon_to_h3_udf(F.col("latitude"), F.col("longitude")),
        )
        df = df.withColumn("centroid_lat", h3_to_lat_udf(F.col("h3_index_res9")))
        df = df.withColumn("centroid_lon", h3_to_lon_udf(F.col("h3_index_res9")))

        # Parent resolutions
        from h3 import cell_to_parent

        for res in self.parent_resolutions:
            parent_udf = F.udf(lambda idx, r=res: cell_to_parent(idx, r))
            df = df.withColumn(f"h3_res{res}", parent_udf(F.col("h3_index_res9")))

        # Temporal harmonization
        if self.temporal_strategy == "snapshot":
            df = df.withColumn("valid_from", F.lit("2020-01-01").cast("date"))
            df = df.withColumn("valid_to", F.lit(None).cast("date"))
        elif self.temporal_strategy == "time_series" and "date" in bronze_df.columns:
            df = df.withColumn("valid_from", F.col("date").cast("date"))
            df = df.withColumn("valid_to", F.col("date").cast("date"))

        # Provenance
        df = df.withColumn("_is_mock", F.lit(is_mock))
        df = df.withColumn("_harmonized_at", F.current_timestamp())

        # Drop bronze metadata and original lat/lon
        for col in ["latitude", "longitude", "_source_id", "_ingested_at",
                     "_source_file", "ingestion_date"]:
            if col in df.columns:
                df = df.drop(col)

        # Align to schema
        output_cols = []
        for field in self.schema.fields:
            if field.name in df.columns:
                output_cols.append(F.col(field.name).cast(field.dataType).alias(field.name))
            else:
                output_cols.append(F.lit(None).cast(field.dataType).alias(field.name))

        result = df.select(output_cols)

        # Deduplicate
        if self.temporal_strategy == "snapshot":
            result = result.dropDuplicates(["h3_index_res9"])
        elif self.temporal_strategy == "time_series":
            result = result.dropDuplicates(["h3_index_res9", "valid_from"])

        count = result.count()
        logger.info("Silver %s: harmonized %d rows", self.source_name, count)
        return result
