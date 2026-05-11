"""Config for the Soil Physical State foundation engine."""

from __future__ import annotations

from pydantic import BaseModel, Field


class SoilStateFoundationConfig(BaseModel):
    """Coefficients for the soil physical-state proxies."""

    # Drainage class -> base limitation (0 well-drained, 1 very-poorly-drained).
    drainage_class_to_limitation: dict[str, float] = Field(
        default_factory=lambda: {
            "well": 0.0, "moderately_well": 0.2, "somewhat_poorly": 0.5,
            "poorly": 0.8, "very_poorly": 1.0,
        }
    )
    drainage_limitation_default: float = Field(default=0.5)
    drainage_permeability_scale_mm_h: float = Field(default=10.0, gt=0.0)
    drainage_restrictive_depth_scale_cm: float = Field(default=100.0, gt=0.0)
    drainage_permeability_weight: float = Field(default=0.5)
    drainage_restrictive_weight: float = Field(default=0.3)

    # Restrictive layer support: shallower restrictive depth -> higher.
    restrictive_layer_depth_scale_cm: float = Field(default=100.0, gt=0.0)

    # Shrink-swell from clay fraction.
    shrink_swell_clay_threshold: float = Field(default=0.20, ge=0.0, le=1.0)
    shrink_swell_clay_scale: float = Field(default=0.50, gt=0.0)

    # Frost susceptibility (silt content matters most for ice-lensing).
    frost_silt_weight: float = Field(default=1.5)
    frost_clay_weight: float = Field(default=0.4)

    # Frozen-state shape (sigmoid -slope * soil_temp_c).
    frozen_state_temp_slope: float = Field(default=1.0, gt=0.0)

    # Foundation instability weights (b1..b5 in spec).
    fi_weight_saturation: float = Field(default=0.30)
    fi_weight_drainage: float = Field(default=0.20)
    fi_weight_shrink_swell: float = Field(default=0.20)
    fi_weight_frost: float = Field(default=0.20)
    fi_weight_groundwater: float = Field(default=0.10)
    fi_intercept: float = Field(default=-0.5)

    # Moisture cycle amplitude window.
    moisture_cycle_window_days: int = Field(default=30, ge=2)

    model_version: str = Field(default="0.1.0")
    config_version: str = Field(default="0.1.0")
