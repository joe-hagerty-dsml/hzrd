"""Chemistry and deposition support builder.

Computes chloride and sulfur loading indices from harmonized
deposition and concentration source tables.

Section I mathematical definitions:
- Cl_load(x,t) = w1*Cl_dry(x,t) + w2*Cl_wet(x,t) + w3*Cl_conc(x,t)
- S_load(x,t) = w4*S_dry(x,t) + w5*S_N_wet(x,t)
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from hazard_platform.features.corrosion_support.config import (
    ChemistryMappingsConfig,
    ChemistryWeightsConfig,
    CorrosionClippingConfig,
)

logger = logging.getLogger(__name__)


def compute_chloride_loading_index(
    chloride_dry: pd.Series,
    chloride_wet: pd.Series,
    chloride_concentration: pd.Series,
    weights: ChemistryWeightsConfig,
    clipping: CorrosionClippingConfig,
) -> pd.Series:
    """Compute chloride loading index from deposition components.

    Cl_load = w1 * norm(Cl_dry) + w2 * norm(Cl_wet) + w3 * norm(Cl_conc)

    Each component is min-max normalized before weighting to produce
    a dimensionless index.

    Args:
        chloride_dry: Dry deposition (mg/m2/day).
        chloride_wet: Wet deposition (mg/m2/day).
        chloride_concentration: Concentration (mg/L).
        weights: Chemistry combination weights.
        clipping: Clipping bounds.

    Returns:
        Chloride loading index.
    """
    def _norm(s: pd.Series) -> pd.Series:
        rng = s.max() - s.min()
        if rng < 1e-10:
            return pd.Series(0.5, index=s.index)
        return (s - s.min()) / rng

    cl_load = (
        weights.chloride_dry_weight * _norm(chloride_dry)
        + weights.chloride_wet_weight * _norm(chloride_wet)
        + weights.chloride_concentration_weight * _norm(chloride_concentration)
    )

    # Scale to clipping range
    total_weight = (
        weights.chloride_dry_weight
        + weights.chloride_wet_weight
        + weights.chloride_concentration_weight
    )
    if total_weight > 0:
        cl_load = cl_load / total_weight

    cl_load = cl_load * clipping.chloride_loading_max
    return cl_load.clip(clipping.chloride_loading_min, clipping.chloride_loading_max).round(3)


def compute_sulfur_loading_index(
    sulfur_dry: pd.Series,
    sulfur_nitrogen_wet: pd.Series,
    weights: ChemistryWeightsConfig,
    clipping: CorrosionClippingConfig,
) -> pd.Series:
    """Compute sulfur loading index from deposition components.

    S_load = w4 * norm(S_dry) + w5 * norm(S_N_wet)

    Args:
        sulfur_dry: SO2 dry deposition (mg/m2/day).
        sulfur_nitrogen_wet: S/N wet deposition (mg/m2/day).
        weights: Chemistry combination weights.
        clipping: Clipping bounds.

    Returns:
        Sulfur loading index.
    """
    def _norm(s: pd.Series) -> pd.Series:
        rng = s.max() - s.min()
        if rng < 1e-10:
            return pd.Series(0.5, index=s.index)
        return (s - s.min()) / rng

    s_load = (
        weights.sulfur_dry_weight * _norm(sulfur_dry)
        + weights.sulfur_nitrogen_wet_weight * _norm(sulfur_nitrogen_wet)
    )

    total_weight = weights.sulfur_dry_weight + weights.sulfur_nitrogen_wet_weight
    if total_weight > 0:
        s_load = s_load / total_weight

    s_load = s_load * clipping.sulfur_loading_max
    return s_load.clip(clipping.sulfur_loading_min, clipping.sulfur_loading_max).round(3)


def classify_chloride_exposure(
    chloride_loading: pd.Series,
    mappings: ChemistryMappingsConfig,
) -> pd.Series:
    """Classify chloride loading into exposure regime categories.

    Args:
        chloride_loading: Chloride loading index values.
        mappings: Chemistry mapping configuration.

    Returns:
        Series of exposure regime labels.
    """
    result = pd.Series("low", index=chloride_loading.index)
    for regime, (lo, hi) in sorted(
        mappings.chloride_exposure_regime.items(),
        key=lambda x: x[1][0],
    ):
        mask = (chloride_loading >= lo) & (chloride_loading < hi)
        result[mask] = regime
    # Anything above all thresholds gets the highest category
    max_lo = max(v[0] for v in mappings.chloride_exposure_regime.values())
    result[chloride_loading >= max_lo] = max(
        mappings.chloride_exposure_regime.keys(),
        key=lambda k: mappings.chloride_exposure_regime[k][0],
    )
    return result


def classify_sulfur_exposure(
    sulfur_loading: pd.Series,
    mappings: ChemistryMappingsConfig,
) -> pd.Series:
    """Classify sulfur loading into exposure regime categories.

    Args:
        sulfur_loading: Sulfur loading index values.
        mappings: Chemistry mapping configuration.

    Returns:
        Series of exposure regime labels.
    """
    result = pd.Series("low", index=sulfur_loading.index)
    for regime, (lo, hi) in sorted(
        mappings.sulfur_exposure_regime.items(),
        key=lambda x: x[1][0],
    ):
        mask = (sulfur_loading >= lo) & (sulfur_loading < hi)
        result[mask] = regime
    max_lo = max(v[0] for v in mappings.sulfur_exposure_regime.values())
    result[sulfur_loading >= max_lo] = max(
        mappings.sulfur_exposure_regime.keys(),
        key=lambda k: mappings.sulfur_exposure_regime[k][0],
    )
    return result
