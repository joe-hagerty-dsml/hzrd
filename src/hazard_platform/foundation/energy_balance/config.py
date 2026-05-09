"""Config for the Land-Surface Energy Balance foundation engine."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

ET0Method = Literal["simplified_linear", "hargreaves"]


class EnergyBalanceFoundationConfig(BaseModel):
    """Coefficients and method choices for surface energy / ET0 / melt /
    thaw / drying / freeze-thaw computations.

    The defaults are tuned for Rhode Island scale meteorology and are
    intentionally conservative; per-domain calibration belongs in YAML
    overrides, not in the model.
    """

    # Surface temperature coefficients (T_surface = T_mean + b1*Rad + b2*Solar
    # - b3*WindCooling - b4*WetnessCooling + b5*LandCoverModifier).
    surface_temp_rad_coef: float = Field(default=2.0)
    surface_temp_solar_coef: float = Field(default=1.5)
    surface_temp_wind_cooling_coef: float = Field(default=0.5)
    surface_temp_wetness_cooling_coef: float = Field(default=0.8)
    surface_temp_land_cover_coef: float = Field(default=0.5)

    # Net radiation proxy.
    rad_absorbed_fraction: float = Field(default=0.7)
    longwave_temperature_coef: float = Field(default=0.05)
    longwave_humidity_coef: float = Field(default=20.0)

    # Wind cooling parameters.
    wind_cooling_scale_mps: float = Field(default=10.0, gt=0.0)

    # Albedo (used when an explicit per-row albedo is missing).
    albedo_default: float = Field(default=0.23, ge=0.0, le=1.0)

    # ET0 simplified-linear coefficients.
    et0_temperature_coef: float = Field(default=0.20)
    et0_radiation_coef: float = Field(default=2.5)
    et0_vpd_coef: float = Field(default=1.5)
    et0_wind_coef: float = Field(default=0.10)
    et0_method: ET0Method = Field(default="simplified_linear")

    # Melt/thaw shape coefficients.
    melt_temp_scale_c: float = Field(default=5.0, gt=0.0)
    melt_rad_weight: float = Field(default=0.5)
    thaw_temp_scale_c: float = Field(default=8.0, gt=0.0)
    thaw_rad_weight: float = Field(default=0.3)
    thaw_warming_weight: float = Field(default=0.2)

    # Freeze-thaw transition shape.
    freeze_thaw_temp_sigma_c: float = Field(default=2.0, gt=0.0)

    model_version: str = Field(default="0.1.0")
    config_version: str = Field(default="0.1.0")
