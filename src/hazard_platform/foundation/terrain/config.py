"""Config for the Terrain Exposure and Shelter engine."""

from __future__ import annotations

from pydantic import BaseModel, Field

_DEFAULT_NLCD_Z0 = {
    11: 0.001,   # open water
    12: 0.005,   # perennial ice / snow
    21: 0.5,     # developed, open space
    22: 1.0,     # developed, low intensity
    23: 1.5,     # developed, medium intensity
    24: 2.0,     # developed, high intensity
    31: 0.005,   # barren land
    41: 1.0,     # deciduous forest
    42: 1.2,     # evergreen forest
    43: 1.1,     # mixed forest
    52: 0.3,     # shrub / scrub
    71: 0.03,    # grassland / herbaceous
    81: 0.1,     # pasture / hay
    82: 0.1,     # cultivated crops
    90: 0.8,     # woody wetlands
    95: 0.1,     # emergent herbaceous wetlands
}

# Per-NLCD-class exposure contribution (0 = fully sheltered, 1 = fully exposed).
_DEFAULT_NLCD_EXPOSURE = {
    11: 1.0,  # open water
    12: 1.0,
    21: 0.6,
    22: 0.5,
    23: 0.4,
    24: 0.3,
    31: 0.9,
    41: 0.2,  # forest shelters
    42: 0.2,
    43: 0.2,
    52: 0.6,
    71: 0.9,
    81: 0.8,
    82: 0.8,
    90: 0.4,
    95: 0.8,
}


class TerrainFoundationConfig(BaseModel):
    """Thresholds and parameters for the terrain foundation engine."""

    # Coastal exposure
    coastal_decay_lambda_km_inv: float = Field(
        default=0.05,
        description="Lambda in exp(-lambda * distance_to_coast_km) for coastal exposure.",
    )

    # Topographic wetness index
    twi_epsilon: float = Field(
        default=1e-3,
        description="Stabilizer added to tan(slope_rad) in the TWI denominator.",
    )
    twi_default_flow_accumulation: float = Field(
        default=1.0,
        description="Fallback flow accumulation when no external FA input is provided.",
    )

    # Roughness length lookup (NLCD class -> z0 meters)
    roughness_by_nlcd: dict[int, float] = Field(default_factory=lambda: dict(_DEFAULT_NLCD_Z0))
    roughness_default: float = Field(default=0.1)

    # Wind exposure cover contribution lookup + blend weights
    wind_exposure_by_nlcd: dict[int, float] = Field(
        default_factory=lambda: dict(_DEFAULT_NLCD_EXPOSURE),
    )
    wind_exposure_default: float = Field(default=0.5)
    prevailing_wind_direction_deg: float = Field(
        default=270.0,
        description="Azimuth (deg) of the prevailing wind; default 270 (westerly).",
    )
    wind_exposure_weight_slope: float = Field(default=0.3)
    wind_exposure_weight_aspect: float = Field(default=0.2)
    wind_exposure_weight_cover: float = Field(default=0.3)
    wind_exposure_weight_coastal: float = Field(default=0.2)

    # Relief position
    relief_position_range_m: float = Field(
        default=500.0,
        description="Half-range for normalizing relief position to [-1, 1].",
    )

    # Version strings stamped into every output row
    model_version: str = Field(default="0.1.0")
    config_version: str = Field(default="0.1.0")
