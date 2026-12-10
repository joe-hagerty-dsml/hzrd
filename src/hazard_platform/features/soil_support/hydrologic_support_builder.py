"""Derived hydrologic support layer builder.

Computes static/slowly-varying support surfaces from soil properties
and terrain data. These feed the dynamic soil saturation hazard model.

Section I mathematical definitions:
- I_cap(x) = f(K, soil_type, drainage_class)
- C_store(x) = f(AWC, soil_depth, restrictive_depth)
- C_runoff(x) = f(HSG, slope, drainage)
- C_drain(x) = f(drainage_class, permeability, restrictive_depth)
- TWI(x) = ln(FA / tan(slope))
- L(x) = f(flow_accumulation, relief_position, neighbors)
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from hazard_platform.features.soil_support.config import SoilClippingConfig, SoilMappingsConfig
from hazard_platform.features.soil_support.soil_mappings import (
    classify_restrictive_depth,
    map_drainage_class_to_coefficient,
    map_hydrologic_group_to_infiltration,
    map_hydrologic_group_to_runoff,
    map_texture_to_infiltration_factor,
    map_texture_to_storage_factor,
    restrictive_depth_drainage_penalty,
)

logger = logging.getLogger(__name__)


def compute_infiltration_capacity(
    hsg: pd.Series,
    texture: pd.Series,
    drainage_class: pd.Series,
    mappings: SoilMappingsConfig,
    clipping: SoilClippingConfig,
) -> pd.Series:
    """Compute infiltration capacity I_cap(x) = f(K, soil_type, drainage_class).

    I_cap = base_infiltration(HSG) * texture_factor * drainage_coeff

    Args:
        hsg: Hydrologic soil group series (A, B, C, D).
        texture: Soil texture class series.
        drainage_class: Drainage class series.
        mappings: Mapping configuration.
        clipping: Clipping bounds.

    Returns:
        Infiltration capacity in mm/hr.
    """
    base = map_hydrologic_group_to_infiltration(hsg, mappings)
    tex_factor = map_texture_to_infiltration_factor(texture, mappings)
    drain_coeff = map_drainage_class_to_coefficient(drainage_class, mappings)

    i_cap = base * tex_factor * drain_coeff
    return i_cap.clip(clipping.infiltration_cap_min, clipping.infiltration_cap_max).round(3)


def compute_storage_capacity(
    awc_cm_cm: pd.Series,
    soil_depth_cm: pd.Series,
    restrictive_depth_cm: pd.Series,
    texture: pd.Series,
    mappings: SoilMappingsConfig,
    clipping: SoilClippingConfig,
) -> pd.Series:
    """Compute storage capacity C_store(x) = f(AWC, soil_depth, restrictive_depth).

    C_store = AWC * effective_depth * texture_storage_factor * 10 (to mm)
    effective_depth = min(soil_depth, restrictive_depth)

    Args:
        awc_cm_cm: Available water capacity (cm/cm).
        soil_depth_cm: Soil depth (cm).
        restrictive_depth_cm: Restrictive layer depth (cm).
        texture: Soil texture class.
        mappings: Mapping configuration.
        clipping: Clipping bounds.

    Returns:
        Storage capacity in mm.
    """
    effective_depth = np.minimum(soil_depth_cm.values, restrictive_depth_cm.values)
    tex_factor = map_texture_to_storage_factor(texture, mappings)
    # AWC (cm/cm) * depth (cm) * 10 (mm/cm) * texture factor
    c_store = awc_cm_cm * effective_depth * 10.0 * tex_factor
    return c_store.clip(clipping.storage_cap_min, clipping.storage_cap_max).round(2)


def compute_runoff_coefficient(
    hsg: pd.Series,
    slope_rad: pd.Series,
    drainage_class: pd.Series,
    mappings: SoilMappingsConfig,
    clipping: SoilClippingConfig,
) -> pd.Series:
    """Compute runoff coefficient C_runoff(x) = f(HSG, slope, drainage).

    C_runoff = base_runoff(HSG) * (1 + 0.5 * slope_rad) * (1 - drain_coeff * 0.3)

    Args:
        hsg: Hydrologic soil group.
        slope_rad: Slope in radians.
        drainage_class: Drainage class.
        mappings: Mapping configuration.
        clipping: Clipping bounds.

    Returns:
        Runoff coefficient [0, 1].
    """
    base = map_hydrologic_group_to_runoff(hsg, mappings)
    drain_coeff = map_drainage_class_to_coefficient(drainage_class, mappings)

    c_runoff = base * (1 + 0.5 * slope_rad) * (1 - drain_coeff * 0.3)
    return c_runoff.clip(clipping.runoff_coeff_min, clipping.runoff_coeff_max).round(4)


def compute_drainage_factor(
    drainage_class: pd.Series,
    permeability_um_s: pd.Series,
    restrictive_depth_cm: pd.Series,
    mappings: SoilMappingsConfig,
    clipping: SoilClippingConfig,
) -> pd.Series:
    """Compute drainage factor C_drain(x) = f(drainage_class, permeability, restrictive_depth).

    C_drain = drain_coeff * perm_normalized * depth_penalty

    Args:
        drainage_class: Drainage class.
        permeability_um_s: Saturated hydraulic conductivity (um/s).
        restrictive_depth_cm: Restrictive layer depth (cm).
        mappings: Mapping configuration.
        clipping: Clipping bounds.

    Returns:
        Drainage factor [0, 1].
    """
    drain_coeff = map_drainage_class_to_coefficient(drainage_class, mappings)
    perm_norm = (permeability_um_s / 50.0).clip(0, 1)  # normalize to [0,1]
    depth_penalty = restrictive_depth_drainage_penalty(restrictive_depth_cm)

    c_drain = drain_coeff * perm_norm * depth_penalty
    return c_drain.clip(clipping.drainage_factor_min, clipping.drainage_factor_max).round(4)


def compute_twi(
    flow_accumulation: pd.Series,
    slope_rad: pd.Series,
    clipping: SoilClippingConfig,
) -> pd.Series:
    """Compute topographic wetness index TWI(x) = ln(FA / tan(slope)).

    Args:
        flow_accumulation: Flow accumulation (cell count).
        slope_rad: Slope in radians.
        clipping: Clipping bounds.

    Returns:
        TWI values.
    """
    tan_slope = np.tan(np.clip(slope_rad.values, 0.001, np.pi / 4))
    twi = np.log(np.clip(flow_accumulation.values, 1.0, None) / tan_slope)
    return pd.Series(
        np.clip(twi, clipping.twi_min, clipping.twi_max),
        index=flow_accumulation.index,
    ).round(3)


def compute_surface_wetness_index(
    twi: pd.Series,
    drainage_factor: pd.Series,
    storage_capacity_mm: pd.Series,
) -> pd.Series:
    """Compute surface wetness support index.

    Higher TWI + lower drainage + lower storage = wetter surface.
    wetness = TWI_norm * (1 - drainage_factor) * (1 - storage_norm)

    Args:
        twi: Topographic wetness index.
        drainage_factor: Drainage factor [0, 1].
        storage_capacity_mm: Storage capacity (mm).

    Returns:
        Surface wetness index [0, 1].
    """
    twi_norm = (twi - twi.min()) / (twi.max() - twi.min() + 1e-10)
    storage_norm = (storage_capacity_mm / (storage_capacity_mm.max() + 1e-10))
    wetness = twi_norm * (1 - drainage_factor) * (1 - storage_norm * 0.5)
    return wetness.clip(0, 1).round(4)


def compute_lateral_redistribution(
    flow_accumulation: pd.Series,
    relief_position: pd.Series,
    slope_rad: pd.Series,
) -> pd.Series:
    """Compute lateral redistribution factor L(x).

    L = flow_acc_norm * (1 - relief_position) * slope_factor
    Higher in convergent low-relief, steep-contributing areas.

    Args:
        flow_accumulation: Flow accumulation.
        relief_position: Relief position [0=valley, 1=ridge].
        slope_rad: Slope in radians.

    Returns:
        Lateral redistribution factor [0, 1].
    """
    fa_norm = np.log1p(flow_accumulation)
    fa_norm = (fa_norm - fa_norm.min()) / (fa_norm.max() - fa_norm.min() + 1e-10)
    slope_factor = np.clip(slope_rad / 0.3, 0, 1)
    lateral = fa_norm * (1 - relief_position) * (0.3 + 0.7 * slope_factor)
    return lateral.clip(0, 1).round(4)


def compute_saturation_thresholds(
    storage_capacity_mm: pd.Series,
    *,
    saturation_fraction: float = 0.95,
    field_capacity_fraction: float = 0.65,
    wilting_point_fraction: float = 0.20,
) -> pd.DataFrame:
    """Compute saturation, field capacity, and wilting point thresholds.

    The three fractions were LITERALS here, duplicating the hazard's own
    :class:`hazards.soil.config.ThresholdConfig`. The soil pipeline reads
    its config for the same quantities, so retuning one left the other
    behind with no error - see
    :class:`features.soil_support.config.SoilThresholdsConfig`.

    Args:
        storage_capacity_mm: Total storage capacity.
        saturation_fraction: Saturation as a fraction of capacity.
        field_capacity_fraction: Field capacity as a fraction of capacity.
        wilting_point_fraction: Wilting point as a fraction of capacity.

    Returns:
        DataFrame with saturation_threshold_mm, field_capacity_mm, wilting_point_mm.
    """
    return pd.DataFrame({
        "saturation_threshold_mm":
            (storage_capacity_mm * saturation_fraction).round(2),
        "field_capacity_mm":
            (storage_capacity_mm * field_capacity_fraction).round(2),
        "wilting_point_mm":
            (storage_capacity_mm * wilting_point_fraction).round(2),
    })
