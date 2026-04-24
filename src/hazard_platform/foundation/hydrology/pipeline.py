"""Spark wrapper for the Hydrologic State engine."""

from __future__ import annotations

from pyspark.sql import SparkSession

from hazard_platform.foundation._base import FoundationEnginePipeline
from hazard_platform.foundation.hydrology.config import HydrologyFoundationConfig


class HydrologyFoundationPipeline(FoundationEnginePipeline):
    """Integrate surface water balance and publish ``foundation.hydro_*`` tables."""

    name = "hydrology"

    def run(self, spark: SparkSession, config: HydrologyFoundationConfig) -> None:
        """Execute end-to-end. TODO: implement in Phase B7."""
        raise NotImplementedError
