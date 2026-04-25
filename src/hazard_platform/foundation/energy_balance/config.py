"""Config for the Land-Surface Energy Balance engine."""

from __future__ import annotations

from pydantic import BaseModel, Field


class EnergyBalanceFoundationConfig(BaseModel):
    """Parameters for surface temperature, radiation, ET0, melt/thaw support."""

    albedo_default: float = Field(default=0.23)
    surface_temp_rad_coef: float = Field(default=2.0, description="a1 in T_surface model")
    surface_temp_solar_coef: float = Field(default=1.5, description="a2")
    surface_temp_wind_cooling_coef: float = Field(default=0.5, description="a3")
    surface_temp_wetness_cooling_coef: float = Field(default=0.8, description="a4")
    et0_method: str = Field(
        default="hargreaves",
        description="hargreaves | priestley_taylor | pm_fao56",
    )
    # TODO: expand in Phase B4.
