"""Config for the Soil Physical State engine."""

from __future__ import annotations

from pydantic import BaseModel, Field


class SoilStateFoundationConfig(BaseModel):
    """Soil physical state config.

    Parameters for drainage limitation, frost susceptibility, shrink-swell,
    frozen state, foundation instability, underground moisture exposure.
    """

    drainage_class_weights: dict[str, float] = Field(default_factory=dict)
    frost_susceptibility_texture_weights: dict[str, float] = Field(default_factory=dict)
    shrink_swell_clay_scaling: float = Field(default=1.0)
    frozen_state_duration_days: int = Field(default=3)
    # TODO: extend in Phase B8.
