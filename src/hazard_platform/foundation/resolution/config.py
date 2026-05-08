"""Config for the Multi-Scale Resolution Framework (skeleton)."""

from __future__ import annotations

from pydantic import BaseModel, Field


class ResolutionFrameworkConfig(BaseModel):
    """Resolution defaults and per-source resampling rules."""

    canonical_met_resolution_m: int = Field(default=4000)
    canonical_hex_resolution_m: int = Field(default=70)
    default_continuous_method: str = Field(default="bilinear")
    default_categorical_method: str = Field(default="modal")
    enforce_mass_conservation: bool = Field(default=True)
    framework_version: str = Field(default="0.1.0-skeleton")
