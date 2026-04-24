"""Marine and coastal exposure support builder.

Computes marine exposure, salt spray, open-water adjacency,
and marine chloride coupling from distance-to-coast and
chloride loading data.

Section I mathematical definitions:
- marine_exposure(x) = exp(-lambda * dist_coast(x))
- salt_spray(x) = exp(-lambda_spray * dist_coast(x))
- Cl_marine(x,t) = Cl_load(x,t) * (1 + alpha * marine_exposure(x))
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from hazard_platform.features.corrosion_support.config import (
    CorrosionClippingConfig,
    MarineExposureConfig,
)

logger = logging.getLogger(__name__)


def compute_marine_exposure(
    distance_to_coast_km: pd.Series,
    marine_cfg: MarineExposureConfig,
    clipping: CorrosionClippingConfig,
) -> pd.Series:
    """Compute marine exposure index from distance-to-coast.

    marine_exposure = exp(-lambda * distance)

    Args:
        distance_to_coast_km: Distance to coastline (km).
        marine_cfg: Marine exposure parameters.
        clipping: Clipping bounds.

    Returns:
        Marine exposure index [0, 1].
    """
    exposure = np.exp(-marine_cfg.lambda_decay_km * distance_to_coast_km.values)
    return pd.Series(
        np.clip(exposure, clipping.marine_exposure_min, clipping.marine_exposure_max),
        index=distance_to_coast_km.index,
    ).round(4)


def compute_salt_spray(
    distance_to_coast_km: pd.Series,
    marine_cfg: MarineExposureConfig,
    clipping: CorrosionClippingConfig,
) -> pd.Series:
    """Compute salt spray index from distance-to-coast.

    salt_spray = exp(-lambda_spray * distance)

    Salt spray decays faster than general marine exposure.

    Args:
        distance_to_coast_km: Distance to coastline (km).
        marine_cfg: Marine exposure parameters.
        clipping: Clipping bounds.

    Returns:
        Salt spray index [0, 1].
    """
    spray = np.exp(-marine_cfg.salt_spray_decay_km * distance_to_coast_km.values)
    return pd.Series(
        np.clip(spray, clipping.salt_spray_min, clipping.salt_spray_max),
        index=distance_to_coast_km.index,
    ).round(4)


def compute_open_water_adjacency(
    distance_to_coast_km: pd.Series,
    marine_cfg: MarineExposureConfig,
) -> pd.Series:
    """Compute open-water adjacency influence.

    Exponential decay within the open-water influence radius.

    Args:
        distance_to_coast_km: Distance to coastline (km).
        marine_cfg: Marine exposure parameters.

    Returns:
        Open-water adjacency index [0, 1].
    """
    adjacency = np.exp(-distance_to_coast_km.values / marine_cfg.open_water_influence_km)
    return pd.Series(np.clip(adjacency, 0, 1), index=distance_to_coast_km.index).round(4)


def compute_marine_chloride(
    chloride_loading: pd.Series,
    marine_exposure: pd.Series,
    marine_cfg: MarineExposureConfig,
    clipping: CorrosionClippingConfig,
) -> pd.Series:
    """Compute marine-amplified chloride loading.

    Cl_marine = Cl_load * (1 + alpha * marine_exposure)

    Coastal proximity amplifies the effective chloride exposure
    through marine aerosol transport.

    Args:
        chloride_loading: Chloride loading index.
        marine_exposure: Marine exposure index [0, 1].
        marine_cfg: Marine exposure parameters.
        clipping: Clipping bounds.

    Returns:
        Marine chloride index.
    """
    marine_cl = chloride_loading * (
        1.0 + (marine_cfg.marine_amplification_factor - 1.0) * marine_exposure
    )
    return marine_cl.clip(
        clipping.marine_chloride_min, clipping.marine_chloride_max,
    ).round(3)


def compute_corrosion_potential_baseline(
    tow_fraction: pd.Series,
    chloride_loading: pd.Series,
    sulfur_loading: pd.Series,
    temperature_mean_c: pd.Series,
    clipping: CorrosionClippingConfig,
    w_tow: float = 0.35,
    w_cl: float = 0.30,
    w_s: float = 0.15,
    w_temp: float = 0.20,
) -> pd.Series:
    """Compute corrosion potential baseline index.

    C_base = sigma(w_tow * TOW_norm + w_cl * Cl_norm + w_s * S_norm + w_temp * T_norm)

    Uses a logistic function to bound output in [0, 1].

    Args:
        tow_fraction: Time-of-wetness fraction [0, 1].
        chloride_loading: Chloride loading index.
        sulfur_loading: Sulfur loading index.
        temperature_mean_c: Mean temperature (C).
        clipping: Clipping bounds.
        w_tow: Weight for TOW component.
        w_cl: Weight for chloride component.
        w_s: Weight for sulfur component.
        w_temp: Weight for temperature component.

    Returns:
        Corrosion potential baseline index [0, 1].
    """
    def _norm(s: pd.Series) -> pd.Series:
        rng = s.max() - s.min()
        if rng < 1e-10:
            return pd.Series(0.5, index=s.index)
        return (s - s.min()) / rng

    tow_n = _norm(tow_fraction)
    cl_n = _norm(chloride_loading)
    s_n = _norm(sulfur_loading)
    # Temperature: higher temp accelerates corrosion (above freezing)
    temp_score = np.clip((temperature_mean_c - (-10)) / 45.0, 0, 1)
    temp_n = pd.Series(temp_score, index=temperature_mean_c.index)

    linear = w_tow * tow_n + w_cl * cl_n + w_s * s_n + w_temp * temp_n

    # Center and scale for sigmoid
    z = 6.0 * (linear - 0.5)
    baseline = 1.0 / (1.0 + np.exp(-z))

    return pd.Series(baseline, index=tow_fraction.index).clip(
        clipping.corrosion_baseline_min, clipping.corrosion_baseline_max,
    ).round(4)


def classify_corrosivity(
    corrosion_baseline: pd.Series,
    mappings_corrosivity: dict[str, tuple[float, float]],
) -> pd.Series:
    """Classify corrosion baseline into ISO 9223 corrosivity categories.

    Args:
        corrosion_baseline: Corrosion baseline index [0, 1].
        mappings_corrosivity: Category -> (lo, hi) bounds.

    Returns:
        Series of corrosivity category labels (C1..CX).
    """
    result = pd.Series("C1", index=corrosion_baseline.index)
    for cat, (lo, hi) in sorted(mappings_corrosivity.items(), key=lambda x: x[1][0]):
        mask = (corrosion_baseline >= lo) & (corrosion_baseline < hi)
        result[mask] = cat
    max_lo = max(v[0] for v in mappings_corrosivity.values())
    result[corrosion_baseline >= max_lo] = max(
        mappings_corrosivity.keys(),
        key=lambda k: mappings_corrosivity[k][0],
    )
    return result
