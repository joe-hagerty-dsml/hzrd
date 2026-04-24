"""Config for the Atmospheric Moisture / Wetness Regime engine."""

from __future__ import annotations

from pydantic import BaseModel, Field


class MoistureFoundationConfig(BaseModel):
    """Thresholds for wetness indicator, TOW windows, wet-dry cycles."""

    rh_wet_threshold: float = Field(default=80.0, description="RH %% above which cell is wet.")
    precip_wet_threshold_mm: float = Field(default=0.1)
    tow_window_days: list[int] = Field(default_factory=lambda: [1, 3, 7, 30])
    wd_cycle_window_days: int = Field(default=30)
    # TODO: extend in Phase B5.
