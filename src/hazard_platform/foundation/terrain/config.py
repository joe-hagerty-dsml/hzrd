"""Config for the Terrain Exposure and Shelter engine."""

from __future__ import annotations

from pydantic import BaseModel, Field


class TerrainFoundationConfig(BaseModel):
    """Thresholds and parameters for terrain exposure/shelter computation."""

    coastal_decay_lambda_km_inv: float = Field(
        default=0.05,
        description="Lambda in exp(-lambda * distance_to_coast) for coastal exposure.",
    )
    twi_epsilon: float = Field(
        default=1e-3,
        description="Stabilizer added to tan(slope) in the TWI denominator.",
    )
    exposure_land_cover_weights: dict[str, float] = Field(
        default_factory=dict,
        description="Per-land-cover-class multiplier applied to exposure.",
    )
    # TODO: fill remaining parameters as kernels.py is implemented.
