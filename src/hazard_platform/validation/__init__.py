"""Validating hazard scores against observed outcomes."""

from __future__ import annotations

from hazard_platform.validation.fitting import (
    BlockedResult,
    CompositeFit,
    blocked_fit,
    fit_composite,
    weight_stability,
)
from hazard_platform.validation.metrics import (
    average_precision,
    base_rate,
    brier_score,
    reliability_curve,
    roc_auc,
    skill,
)
from hazard_platform.validation.splits import (
    blocked_scores,
    leave_one_group_out,
    summarise,
)

__all__ = [
    "BlockedResult",
    "CompositeFit",
    "average_precision",
    "base_rate",
    "blocked_fit",
    "blocked_scores",
    "brier_score",
    "fit_composite",
    "leave_one_group_out",
    "reliability_curve",
    "roc_auc",
    "skill",
    "summarise",
    "weight_stability",
]
