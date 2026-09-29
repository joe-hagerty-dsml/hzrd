"""Shared numeric primitives (normalization, logistic) used by every hazard."""

from __future__ import annotations

from hazard_platform.foundation.numerics.kernels import (
    CONSTANT_VALUE,
    DEGENERATE_RANGE,
    LOGISTIC_CLIP,
    LOGISTIC_STABLE_CLIP,
    logistic,
    logistic_stable,
    min_max_normalize,
)

__all__ = [
    "CONSTANT_VALUE",
    "DEGENERATE_RANGE",
    "LOGISTIC_CLIP",
    "LOGISTIC_STABLE_CLIP",
    "logistic",
    "logistic_stable",
    "min_max_normalize",
]
