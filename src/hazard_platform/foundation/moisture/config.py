"""Config for the Atmospheric Moisture / Wetness Regime engine."""

from __future__ import annotations

from pydantic import BaseModel, Field


class MoistureFoundationConfig(BaseModel):
    """Thresholds and shape parameters for moisture / wetness kernels."""

    # Wetness indicator W = 1 if RH >= rh_wet_threshold OR P > precip_wet_threshold.
    rh_wet_threshold_pct: float = Field(default=80.0, ge=0.0, le=100.0)
    precip_wet_threshold_mm: float = Field(default=0.1, ge=0.0)

    # Rolling windows for TOW / WDC / HP per cell-day.
    tow_window_days: list[int] = Field(default_factory=lambda: [1, 3, 7, 30])
    wd_cycle_window_days: list[int] = Field(default_factory=lambda: [7, 30])
    humidity_persistence_window_days: list[int] = Field(default_factory=lambda: [3, 7, 30])

    # Condensation logistic shape (Cond = sigmoid(a*RH - b*(T_air-T_dew) - c*wind - d*rad)).
    condensation_rh_coef: float = Field(default=2.0)
    condensation_temp_diff_coef: float = Field(default=0.5)
    condensation_wind_coef: float = Field(default=0.5)
    condensation_radiation_coef: float = Field(default=1.0)
    condensation_intercept: float = Field(default=-1.5)

    # Drying rate logistic shape (DryRate = sigmoid(...)).
    drying_vpd_coef: float = Field(default=2.0)
    drying_wind_coef: float = Field(default=0.5)
    drying_radiation_coef: float = Field(default=1.0)
    drying_temp_coef: float = Field(default=0.5)
    drying_intercept: float = Field(default=-1.0)

    # Retention shape — emphasises wet+humid+sheltered-from-wind/sun cells.
    retention_canopy_weight: float = Field(default=0.3)

    model_version: str = Field(default="0.1.0")
    config_version: str = Field(default="0.1.0")
