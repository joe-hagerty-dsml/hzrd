"""Shared numeric primitives (normalization, logistic) used by every hazard."""

from __future__ import annotations

from hazard_platform.foundation.numerics.kernels import (
    CONSTANT_VALUE,
    DEFAULT_ANOMALY_SPREAD,
    DEGENERATE_RANGE,
    LOGISTIC_CLIP,
    LOGISTIC_STABLE_CLIP,
    climatological_normalize,
    logistic,
    logistic_stable,
    min_max_normalize,
    monthly_moments,
)

__all__ = [
    "CONSTANT_VALUE",
    "DEFAULT_ANOMALY_SPREAD",
    "DEGENERATE_RANGE",
    "LOGISTIC_CLIP",
    "LOGISTIC_STABLE_CLIP",
    "climatological_normalize",
    "logistic",
    "logistic_stable",
    "min_max_normalize",
    "monthly_moments",
]
