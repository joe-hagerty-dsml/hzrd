"""Precipitation Phase Partitioning foundational engine."""

from hazard_platform.foundation.phase import contracts  # noqa: F401
from hazard_platform.foundation.phase.config import PhaseFoundationConfig
from hazard_platform.foundation.phase.pipeline import PhaseFoundationPipeline

__all__ = ["PhaseFoundationConfig", "PhaseFoundationPipeline"]
