"""Categorical-to-numeric mapping functions for soil properties.

All mappings are config-driven via SoilMappingsConfig.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from hazard_platform.features.soil_support.config import SoilMappingsConfig


def map_hydrologic_group_to_runoff(
    groups: pd.Series,
    config: SoilMappingsConfig,
) -> pd.Series:
    """Map hydrologic soil group to runoff coefficient.

    Args:
        groups: Series of hydrologic group labels (A, B, C, D).
        config: Mapping configuration.

    Returns:
        Series of runoff coefficient values.
    """
    return groups.map(config.hydrologic_group_runoff).fillna(
        config.hydrologic_group_runoff.get("B", 0.30)
    )


def map_hydrologic_group_to_infiltration(
    groups: pd.Series,
    config: SoilMappingsConfig,
) -> pd.Series:
    """Map hydrologic soil group to base infiltration rate (mm/hr).

    Args:
        groups: Series of hydrologic group labels.
        config: Mapping configuration.

    Returns:
        Series of infiltration rates (mm/hr).
    """
    return groups.map(config.hydrologic_group_infiltration).fillna(
        config.hydrologic_group_infiltration.get("B", 13.0)
    )


def map_drainage_class_to_coefficient(
    drainage: pd.Series,
    config: SoilMappingsConfig,
) -> pd.Series:
    """Map drainage class to drainage coefficient.

    Args:
        drainage: Series of drainage class labels.
        config: Mapping configuration.

    Returns:
        Series of drainage coefficient values [0, 1].
    """
    return drainage.map(config.drainage_class_coefficient).fillna(0.5)


def map_texture_to_infiltration_factor(
    texture: pd.Series,
    config: SoilMappingsConfig,
) -> pd.Series:
    """Map soil texture class to infiltration factor.

    Args:
        texture: Series of texture class labels.
        config: Mapping configuration.

    Returns:
        Series of infiltration factor values [0, 1].
    """
    return texture.map(config.texture_infiltration_factor).fillna(0.5)


def map_texture_to_storage_factor(
    texture: pd.Series,
    config: SoilMappingsConfig,
) -> pd.Series:
    """Map soil texture class to storage factor.

    Args:
        texture: Series of texture class labels.
        config: Mapping configuration.

    Returns:
        Series of storage factor values [0, 1].
    """
    return texture.map(config.texture_storage_factor).fillna(0.5)


def classify_restrictive_depth(
    depth_cm: pd.Series,
) -> pd.Series:
    """Classify restrictive layer depth into categories.

    Args:
        depth_cm: Series of restrictive layer depths (cm).

    Returns:
        Series of depth category labels (shallow, moderate, deep).
    """
    conditions = [
        depth_cm <= 50,
        (depth_cm > 50) & (depth_cm <= 100),
        depth_cm > 100,
    ]
    choices = ["shallow", "moderate", "deep"]
    return pd.Series(
        np.select(conditions, choices, default="deep"),
        index=depth_cm.index,
    )


def restrictive_depth_drainage_penalty(
    depth_cm: pd.Series,
) -> pd.Series:
    """Compute drainage penalty from restrictive depth.

    Shallow restrictive layers reduce drainage capacity.

    Args:
        depth_cm: Restrictive layer depth (cm).

    Returns:
        Penalty factor [0.7, 1.0] where lower = more restricted.
    """
    penalty = np.where(
        depth_cm <= 50, 0.7,
        np.where(depth_cm <= 100, 0.85, 1.0),
    )
    return pd.Series(penalty, index=depth_cm.index)
