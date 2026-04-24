"""Abstract catalog publisher and factory."""

from __future__ import annotations

import abc
import logging
from typing import TYPE_CHECKING

from pyspark.sql import DataFrame

from hazard_platform.config.models import CatalogConfig

if TYPE_CHECKING:
    from pyspark.sql import SparkSession

logger = logging.getLogger(__name__)


class CatalogPublisher(abc.ABC):
    """Abstract base class for catalog publishers."""

    @abc.abstractmethod
    def publish(
        self,
        df: DataFrame,
        table_name: str,
        layer: str,
        mode: str = "overwrite",
        partition_by: list[str] | None = None,
    ) -> str:
        """Write a DataFrame to a Delta table.

        Args:
            df: Spark DataFrame to write.
            table_name: Logical table name.
            layer: Medallion layer ('bronze', 'silver', 'gold').
            mode: Write mode ('append', 'overwrite').
            partition_by: Optional partition columns.

        Returns:
            The full table path or identifier.
        """

    @abc.abstractmethod
    def read(self, table_name: str, layer: str) -> DataFrame:
        """Read a Delta table.

        Args:
            table_name: Logical table name.
            layer: Medallion layer.

        Returns:
            Spark DataFrame.
        """

    @abc.abstractmethod
    def table_exists(self, table_name: str, layer: str) -> bool:
        """Check if a table exists.

        Args:
            table_name: Logical table name.
            layer: Medallion layer.

        Returns:
            True if the table exists.
        """


def create_publisher(
    config: CatalogConfig,
    spark: SparkSession,
) -> CatalogPublisher:
    """Create a catalog publisher based on configuration.

    Args:
        config: Catalog configuration specifying backend type.
        spark: Active SparkSession.

    Returns:
        Configured CatalogPublisher instance.

    Raises:
        ValueError: If the backend type is not supported.
    """
    if config.backend == "local":
        from hazard_platform.catalog.local import LocalDeltaPublisher

        return LocalDeltaPublisher(
            spark=spark, root_path=config.root_path, layers=config.layers
        )
    elif config.backend == "unity_catalog":
        from hazard_platform.catalog.unity import UnityCatalogPublisher

        return UnityCatalogPublisher(
            spark=spark,
            catalog_name=config.catalog_name,
            schema_prefix=config.schema_prefix,
            layers=config.layers,
        )
    else:
        raise ValueError(f"Unsupported catalog backend: {config.backend}")
