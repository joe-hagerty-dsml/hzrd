"""Local Delta table publisher for development and testing."""

from __future__ import annotations

import logging
from pathlib import Path

from pyspark.sql import DataFrame, SparkSession

from hazard_platform.catalog.publisher import CatalogPublisher

logger = logging.getLogger(__name__)


class LocalDeltaPublisher(CatalogPublisher):
    """Publishes DataFrames as Delta tables to local filesystem.

    Args:
        spark: Active SparkSession.
        root_path: Root directory for Delta tables.
        layers: Mapping of layer names to subdirectory names.
    """

    def __init__(
        self,
        spark: SparkSession,
        root_path: str | None,
        layers: dict[str, str],
    ) -> None:
        if root_path is None:
            raise ValueError("root_path is required for local publisher")
        self.spark = spark
        self.root_path = Path(root_path)
        self.layers = layers

    def _table_path(self, table_name: str, layer: str) -> Path:
        """Resolve the filesystem path for a table."""
        layer_dir = self.layers.get(layer, layer)
        return self.root_path / layer_dir / table_name

    def publish(
        self,
        df: DataFrame,
        table_name: str,
        layer: str,
        mode: str = "overwrite",
        partition_by: list[str] | None = None,
    ) -> str:
        """Write a DataFrame as a local Delta table.

        Args:
            df: Spark DataFrame to write.
            table_name: Logical table name.
            layer: Medallion layer.
            mode: Write mode.
            partition_by: Optional partition columns.

        Returns:
            Path to the written Delta table.
        """
        path = self._table_path(table_name, layer)
        path.parent.mkdir(parents=True, exist_ok=True)

        writer = df.write.format("delta").mode(mode)
        if partition_by:
            writer = writer.partitionBy(*partition_by)

        str_path = str(path)
        writer.save(str_path)

        logger.info(
            "Published %s.%s to %s (%d rows, mode=%s)",
            layer, table_name, str_path, df.count(), mode,
        )
        return str_path

    def read(self, table_name: str, layer: str) -> DataFrame:
        """Read a local Delta table.

        Args:
            table_name: Logical table name.
            layer: Medallion layer.

        Returns:
            Spark DataFrame.

        Raises:
            FileNotFoundError: If the table does not exist.
        """
        path = self._table_path(table_name, layer)
        if not path.exists():
            raise FileNotFoundError(f"Delta table not found: {path}")
        return self.spark.read.format("delta").load(str(path))

    def table_exists(self, table_name: str, layer: str) -> bool:
        """Check if a local Delta table exists."""
        return self._table_path(table_name, layer).exists()
