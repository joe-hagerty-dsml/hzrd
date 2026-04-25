"""Spark wrapper for the Forecast Translation engine."""

from __future__ import annotations

from pyspark.sql import SparkSession

from hazard_platform.foundation._base import FoundationEnginePipeline
from hazard_platform.foundation.forecast.config import ForecastFoundationConfig


class ForecastFoundationPipeline(FoundationEnginePipeline):
    """Forecast translation engine.

    Harmonize historical / short / medium / long-term forecast forcing and
    publish ``foundation.forecast_forcing_*``, ``foundation.forecast_horizon_index``,
    ``foundation.forecast_state_initialization``, ``foundation.forecast_ensemble_metadata``,
    ``foundation.forecast_quality_summary``.
    """

    name = "forecast"

    def run(self, spark: SparkSession, config: ForecastFoundationConfig) -> None:
        """Execute end-to-end. TODO: implement in Phase B3."""
        raise NotImplementedError
