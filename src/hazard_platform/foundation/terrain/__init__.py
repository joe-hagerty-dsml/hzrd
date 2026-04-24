"""Terrain Exposure and Shelter foundational engine."""

from hazard_platform.foundation.terrain import contracts  # noqa: F401  (side-effect: registry)
from hazard_platform.foundation.terrain.config import TerrainFoundationConfig
from hazard_platform.foundation.terrain.pipeline import TerrainFoundationPipeline

__all__ = ["TerrainFoundationConfig", "TerrainFoundationPipeline"]
