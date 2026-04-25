"""Spark wrapper for the Climatology / Anomaly / Event engine."""

from __future__ import annotations

from pyspark.sql import SparkSession

from hazard_platform.foundation._base import FoundationEnginePipeline
from hazard_platform.foundation.climatology.config import ClimatologyFoundationConfig


class ClimatologyFoundationPipeline(FoundationEnginePipeline):
    """Climatology / anomaly / event segmentation engine.

    Compute monthly/seasonal climatology, anomalies, percentiles, thresholds,
    events, and publish ``foundation.climatology_*``, ``foundation.anomaly_*``,
    ``foundation.percentile_*``, ``foundation.threshold_*``,
    ``foundation.event_segments``, ``foundation.extreme_event_counts``,
    ``foundation.return_period_proxy``.
    """

    name = "climatology"

    def run(self, spark: SparkSession, config: ClimatologyFoundationConfig) -> None:
        """Execute end-to-end. TODO: implement in Phase B2."""
        raise NotImplementedError
