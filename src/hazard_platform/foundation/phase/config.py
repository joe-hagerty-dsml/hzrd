"""Config for the Precipitation Phase Partitioning engine."""

from __future__ import annotations

from pydantic import BaseModel, Field


class PhaseFoundationConfig(BaseModel):
    """Thresholds and shape parameters for precipitation-phase partitioning."""

    # Logistic phase split: f_liq = sigmoid(a * (T_wb - T_phase)).
    t_phase_c: float = Field(default=1.0, description="T_wetbulb at which f_liq = 0.5.")
    logistic_slope: float = Field(default=1.5, ge=0.1)

    # Near-freezing Gaussian support: NF = exp(-T^2/(2*sigma^2)).
    near_freezing_sigma_c: float = Field(default=1.5, gt=0.0)

    # Surface-temperature freezing support (sigmoid -b * T_surface).
    surface_freezing_slope: float = Field(default=1.0, ge=0.1)

    # Mixed precip threshold.
    mixed_precip_threshold_mm: float = Field(default=0.5, ge=0.0)

    model_version: str = Field(default="0.1.0")
    config_version: str = Field(default="0.1.0")
