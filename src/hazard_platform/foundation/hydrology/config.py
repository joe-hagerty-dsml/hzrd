"""Config for the Hydrologic State engine."""

from __future__ import annotations

from pydantic import BaseModel, Field


class HydrologyFoundationConfig(BaseModel):
    """Parameters for soil water balance, runoff, drainage, lateral flow."""

    k_drain_default_per_day: float = Field(default=0.02)
    lateral_flow_eta: float = Field(default=0.1)
    api_window_days: int = Field(default=30)
    wetness_persistence_windows: list[int] = Field(default_factory=lambda: [7, 14, 30])
    cwd_floor_mm: float = Field(default=0.0)
    # TODO: extend in Phase B7.
