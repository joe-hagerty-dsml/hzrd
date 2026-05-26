"""Multi-Scale Resolution Framework (Level 1C).

Resolution registry, source -> hex downscaling, hex -> polygon upscaling, and
mass-conservation crosswalks for moving variables between the canonical 4 km
met grid and the 70 m hex mesh.

Phase 5c (2026-05-26): activated. The 4 ``foundation.resolution_*`` tables are
produced by :class:`ResolutionFrameworkPipeline`. ``topographic`` and
``terrain_exposure`` downscaling corrections remain documented TODOs pending a
real high-resolution terrain source.
"""

from __future__ import annotations

from hazard_platform.foundation.resolution import contracts as _contracts  # noqa: F401
from hazard_platform.foundation.resolution.config import (
    CATEGORICAL_METHODS,
    CONSERVATION_RULES,
    CONTINUOUS_METHODS,
    ResolutionFrameworkConfig,
    SourceDescriptor,
)
from hazard_platform.foundation.resolution.conservation import (
    conservation_residuals,
    max_residual,
    validate_mass_conservation,
)
from hazard_platform.foundation.resolution.crosswalks import build_resolution_crosswalk
from hazard_platform.foundation.resolution.downscaling import downscale_to_hex
from hazard_platform.foundation.resolution.pipeline import ResolutionFrameworkPipeline
from hazard_platform.foundation.resolution.registry import (
    ResolutionRegistry,
    lookup_source,
    register_source,
)
from hazard_platform.foundation.resolution.upscaling import aggregate_to_polygon
from hazard_platform.foundation.resolution.validation import validate_crosswalk

__all__ = [
    "CATEGORICAL_METHODS",
    "CONSERVATION_RULES",
    "CONTINUOUS_METHODS",
    "ResolutionFrameworkConfig",
    "ResolutionFrameworkPipeline",
    "ResolutionRegistry",
    "SourceDescriptor",
    "aggregate_to_polygon",
    "build_resolution_crosswalk",
    "conservation_residuals",
    "downscale_to_hex",
    "lookup_source",
    "max_residual",
    "register_source",
    "validate_crosswalk",
    "validate_mass_conservation",
]
