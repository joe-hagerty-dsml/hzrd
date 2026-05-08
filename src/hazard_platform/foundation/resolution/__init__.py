"""Multi-Scale Resolution Framework (Level 1C) — SKELETON.

Resolution registry, downscaling, upscaling, mass-conservation
crosswalks. Status: SKELETON; signatures stable, implementations raise
``NotImplementedError`` with TODO markers.
"""

from __future__ import annotations

from hazard_platform.foundation.resolution import contracts as _contracts  # noqa: F401
from hazard_platform.foundation.resolution.config import ResolutionFrameworkConfig

__all__ = ["ResolutionFrameworkConfig"]
