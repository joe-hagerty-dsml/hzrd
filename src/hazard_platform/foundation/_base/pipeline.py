"""Abstract base for the Spark wrapper of a foundational engine.

Pipelines read silver/foundation inputs as Spark DataFrames, hand pure-python
payloads to the engine core, and publish engine outputs as Delta tables under
``foundation.*`` in Unity Catalog.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from pyspark.sql import SparkSession


class FoundationEnginePipeline(ABC):
    """Spark wrapper for a :class:`FoundationEngine`.

    Subclass responsibilities:
        * Read required inputs from the schema registry.
        * Convert to in-memory payloads for the engine core.
        * Call ``engine.run``.
        * Publish outputs to Delta with canonical spatial/temporal/metadata
          fields.
    """

    #: Engine identifier mirrored from :class:`FoundationEngine.name`.
    name: str = ""

    @abstractmethod
    def run(self, spark: SparkSession, config: Any) -> None:
        """Execute the full read → compute → publish cycle.

        Args:
            spark: Active Spark session.
            config: Engine config model loaded from YAML.
        """
        raise NotImplementedError
