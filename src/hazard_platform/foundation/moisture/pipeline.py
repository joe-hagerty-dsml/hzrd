"""Spark wrapper for the Moisture / Wetness Regime engine."""

from __future__ import annotations

from pyspark.sql import SparkSession

from hazard_platform.foundation._base import FoundationEnginePipeline
from hazard_platform.foundation.moisture.config import MoistureFoundationConfig


class MoistureFoundationPipeline(FoundationEnginePipeline):
    """Atmospheric moisture / wetness regime engine.

    Compute wetness, TOW, WDC, retention, drying rate and publish
    ``foundation.moisture_*`` tables.
    """

    name = "moisture"

    def run(self, spark: SparkSession, config: MoistureFoundationConfig) -> None:
        """Execute end-to-end. TODO: implement in Phase B5."""
        raise NotImplementedError
