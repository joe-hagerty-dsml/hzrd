"""Config for the Data Assimilation Framework."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

AssimilationMode = Literal[
    "none",
    "observation_override",
    "confidence_weighted_blend",
    "kalman_like",
    "ensemble",  # future
]


class AssimilationFrameworkConfig(BaseModel):
    """Defaults for assimilation behavior."""

    default_mode: AssimilationMode = Field(default="confidence_weighted_blend")
    obs_quality_floor: float = Field(default=0.1, ge=0.0, le=1.0)
    framework_version: str = Field(default="0.1.0")
