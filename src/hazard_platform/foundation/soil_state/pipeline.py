"""Spark wrapper for the Soil Physical State engine."""

from __future__ import annotations

from pyspark.sql import SparkSession

from hazard_platform.foundation._base import FoundationEnginePipeline
from hazard_platform.foundation.soil_state.config import SoilStateFoundationConfig


class SoilStateFoundationPipeline(FoundationEnginePipeline):
    """Compute soil material state proxies and publish ``foundation.soil_*`` tables."""

    name = "soil_state"

    def run(self, spark: SparkSession, config: SoilStateFoundationConfig) -> None:
        """Execute end-to-end. TODO: implement in Phase B8."""
        raise NotImplementedError
