"""Data Assimilation and State Updating Framework (Level 1F).

Two pieces of math are implemented because they are small and
self-contained: the scalar Kalman-like update and the confidence-weighted
observation blend. Observation registry, full update orchestration, and
state-adjustment publishing are skeleton-only pending operational
observation feeds.
"""

from __future__ import annotations

from hazard_platform.foundation.assimilation import contracts as _contracts  # noqa: F401
from hazard_platform.foundation.assimilation.blending import confidence_weighted_blend
from hazard_platform.foundation.assimilation.config import (
    AssimilationFrameworkConfig,
)
from hazard_platform.foundation.assimilation.kalman_like import (
    kalman_gain,
    kalman_update,
)

__all__ = [
    "AssimilationFrameworkConfig",
    "confidence_weighted_blend",
    "kalman_gain",
    "kalman_update",
]
