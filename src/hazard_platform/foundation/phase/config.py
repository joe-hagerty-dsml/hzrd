"""Config for the Precipitation Phase Partitioning engine."""

from __future__ import annotations

from pydantic import BaseModel, Field


class PhaseFoundationConfig(BaseModel):
    """Thresholds and shape parameters for precipitation phase partition."""

    t_phase_c: float = Field(default=1.0, description="T_mean at which f_liq = 0.5.")
    logistic_slope: float = Field(default=1.5, description="a in logistic(a * (T - T_phase)).")
    near_freezing_half_width_c: float = Field(
        default=1.5,
        description="Half-width of the 'near-freezing' band around 0 C.",
    )
    wet_snow_rh_threshold: float = Field(default=90.0)
    # TODO: expand in Phase B6.
