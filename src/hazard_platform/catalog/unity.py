"""Unity Catalog publisher for Databricks environments."""

from __future__ import annotations

import logging

from pyspark.sql import DataFrame, SparkSession

from hazard_platform.catalog.publisher import CatalogPublisher

logger = logging.getLogger(__name__)


class UnityCatalogPublisher(CatalogPublisher):
    """Publishes DataFrames as managed Delta tables in Unity Catalog.

    Args:
        spark: Active SparkSession (must be a Databricks SparkSession).
        catalog_name: Unity Catalog name (e.g., 'hazard_dev').
        schema_prefix: Schema name prefix (e.g., 'section0').
        layers: Mapping of layer names to schema suffixes.
    """

    def __init__(
        self,
        spark: SparkSession,
        catalog_name: str | None,
        schema_prefix: str | None,
        layers: dict[str, str],
    ) -> None:
        if catalog_name is None:
            raise ValueError("catalog_name is required for Unity Catalog publisher")
        self.spark = spark
        self.catalog_name = catalog_name
        self.schema_prefix = schema_prefix or ""
        self.layers = layers

    def _full_table_name(self, table_name: str, layer: str) -> str:
        """Build the three-level Unity Catalog table name."""
        layer_suffix = self.layers.get(layer, layer)
        schema = f"{self.schema_prefix}_{layer_suffix}" if self.schema_prefix else layer_suffix
        return f"{self.catalog_name}.{schema}.{table_name}"

    def publish(
        self,
        df: DataFrame,
        table_name: str,
        layer: str,
        mode: str = "overwrite",
        partition_by: list[str] | None = None,
    ) -> str:
        """Write a DataFrame as a managed Delta table in Unity Catalog.

        Args:
            df: Spark DataFrame to write.
            table_name: Logical table name.
            layer: Medallion layer.
            mode: Write mode.
            partition_by: Optional partition columns.

        Returns:
            Fully qualified Unity Catalog table name.
        """
        full_name = self._full_table_name(table_name, layer)

        writer = df.write.format("delta").mode(mode)
        if partition_by:
            writer = writer.partitionBy(*partition_by)

        writer.saveAsTable(full_name)

        logger.info("Published %s (%d rows, mode=%s)", full_name, df.count(), mode)
        return full_name

    def read(self, table_name: str, layer: str) -> DataFrame:
        """Read a managed Delta table from Unity Catalog."""
        full_name = self._full_table_name(table_name, layer)
        return self.spark.read.table(full_name)

    def table_exists(self, table_name: str, layer: str) -> bool:
        """Check if a table exists in Unity Catalog."""
        full_name = self._full_table_name(table_name, layer)
        try:
            self.spark.read.table(full_name).limit(0)
            return True
        except self._analysis_exception():
            return False

    @staticmethod
    def _analysis_exception() -> type:
        """Return the AnalysisException class for Spark."""
        from pyspark.sql.utils import AnalysisException

        return AnalysisException
