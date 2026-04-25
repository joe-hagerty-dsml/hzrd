"""Spark wrapper for the Precipitation Phase Partitioning engine."""

from __future__ import annotations

from pyspark.sql import SparkSession

from hazard_platform.foundation._base import FoundationEnginePipeline
from hazard_platform.foundation.phase.config import PhaseFoundationConfig


class PhaseFoundationPipeline(FoundationEnginePipeline):
    """Precipitation phase partitioning engine.

    Compute phase fractions, freezing-rain, wet-snow, rain-on-snow, and
    near-freezing precipitation supports; publish ``foundation.phase_*`` tables.
    """

    name = "phase"

    def run(self, spark: SparkSession, config: PhaseFoundationConfig) -> None:
        """Execute end-to-end. TODO: implement in Phase B6."""
        raise NotImplementedError
