"""Config for the Uncertainty and Confidence Framework."""

from __future__ import annotations

from pydantic import BaseModel, Field


class UncertaintyFrameworkConfig(BaseModel):
    """Defaults for confidence scoring, ensemble handling, and MC propagation."""

    monte_carlo_default_samples: int = Field(default=200, ge=10)
    ensemble_default_quantiles: list[float] = Field(
        default_factory=lambda: [0.05, 0.5, 0.95]
    )
    confidence_clip_low: float = Field(default=0.0, ge=0.0, le=1.0)
    confidence_clip_high: float = Field(default=1.0, ge=0.0, le=1.0)
    framework_version: str = Field(default="0.1.0")
