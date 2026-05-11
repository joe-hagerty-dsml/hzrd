"""Config for the Hydrologic State foundation engine."""

from __future__ import annotations

from pydantic import BaseModel, Field


class HydrologyFoundationConfig(BaseModel):
    """Coefficients for the daily soil water balance and derived states."""

    # Storage capacity defaults (used when AWC missing).
    awc_default_mm: float = Field(default=200.0, gt=0.0)

    # HSG -> base infiltration capacity (mm/day).
    hsg_to_infiltration_mm_day: dict[str, float] = Field(
        default_factory=lambda: {"A": 60.0, "B": 30.0, "C": 15.0, "D": 5.0}
    )
    infiltration_capacity_default_mm_day: float = Field(default=20.0)

    # HSG -> base runoff coefficient.
    hsg_to_runoff_coef: dict[str, float] = Field(
        default_factory=lambda: {"A": 0.10, "B": 0.20, "C": 0.40, "D": 0.60}
    )
    runoff_coef_default: float = Field(default=0.30)

    # Slope and saturation contributions to runoff coefficient.
    runoff_slope_factor_per_deg: float = Field(default=0.005)
    runoff_saturation_factor: float = Field(default=0.5)

    # Field capacity as a fraction of AWC.
    field_capacity_fraction: float = Field(default=0.65, gt=0.0, lt=1.0)

    # Drainage rate constant (per day).
    drainage_k_per_day: float = Field(default=0.10, ge=0.0)

    # Initial state fraction of AWC at t=0.
    initial_storage_fraction: float = Field(default=0.50, ge=0.0, le=1.0)

    # Shallow groundwater proxy smoothing.
    groundwater_alpha: float = Field(default=0.10, gt=0.0, le=1.0)

    # Lateral flow toggle (off until spatial neighbor framework lands).
    enable_lateral_flow: bool = Field(default=False)
    lateral_flow_eta: float = Field(default=0.10, ge=0.0)

    # Rolling windows.
    wetness_persistence_window_days: list[int] = Field(
        default_factory=lambda: [7, 14, 30]
    )
    antecedent_precipitation_window_days: list[int] = Field(
        default_factory=lambda: [3, 7, 14, 30]
    )

    model_version: str = Field(default="0.1.0")
    config_version: str = Field(default="0.1.0")
