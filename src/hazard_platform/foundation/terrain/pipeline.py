"""Spark wrapper for the Terrain Exposure and Shelter engine."""

from __future__ import annotations

from pyspark.sql import SparkSession

from hazard_platform.foundation._base import FoundationEnginePipeline
from hazard_platform.foundation.terrain.config import TerrainFoundationConfig


class TerrainFoundationPipeline(FoundationEnginePipeline):
    """Read terrain/land-cover/coast inputs, compute exposure/shelter surfaces,
    publish ``foundation.terrain_*`` tables.
    """

    name = "terrain"

    def run(self, spark: SparkSession, config: TerrainFoundationConfig) -> None:
        """Execute the terrain engine end-to-end. TODO: implement in Phase B1."""
        raise NotImplementedError
