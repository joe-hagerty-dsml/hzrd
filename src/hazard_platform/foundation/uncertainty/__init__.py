"""Uncertainty and Confidence Framework (Level 1E).

Provides ensemble aggregation, simple analytical variance propagation,
Monte Carlo propagation, and confidence scoring used by every Level 2
foundation engine and Level 3 hazard model.
"""

from __future__ import annotations

from hazard_platform.foundation.uncertainty.confidence import (
    DEFAULT_CONFIDENCE_WEIGHTS,
    ConfidenceWeights,
    confidence_score,
)
from hazard_platform.foundation.uncertainty.config import (
    UncertaintyFrameworkConfig,
)
from hazard_platform.foundation.uncertainty.ensemble import (
    ensemble_exceedance_probability,
    ensemble_mean,
    ensemble_quantiles,
    ensemble_spread,
)
from hazard_platform.foundation.uncertainty.propagation import (
    additive_variance,
    monte_carlo_propagate,
)
from hazard_platform.foundation.uncertainty.scoring import quality_weighted_score

__all__ = [
    "ConfidenceWeights",
    "DEFAULT_CONFIDENCE_WEIGHTS",
    "UncertaintyFrameworkConfig",
    "additive_variance",
    "confidence_score",
    "ensemble_exceedance_probability",
    "ensemble_mean",
    "ensemble_quantiles",
    "ensemble_spread",
    "monte_carlo_propagate",
    "quality_weighted_score",
]
