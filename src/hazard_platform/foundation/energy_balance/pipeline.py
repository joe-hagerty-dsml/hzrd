"""Spark wrapper for the Land-Surface Energy Balance engine."""

from __future__ import annotations

from pyspark.sql import SparkSession

from hazard_platform.foundation._base import FoundationEnginePipeline
from hazard_platform.foundation.energy_balance.config import EnergyBalanceFoundationConfig


class EnergyBalanceFoundationPipeline(FoundationEnginePipeline):
    """Compute surface-energy states and publish ``foundation.energy_*`` tables."""

    name = "energy_balance"

    def run(self, spark: SparkSession, config: EnergyBalanceFoundationConfig) -> None:
        """Execute end-to-end. TODO: implement in Phase B4."""
        raise NotImplementedError
