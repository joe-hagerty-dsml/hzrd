"""Mock land cover data generator (NLCD-like classifications)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from hazard_platform.config.models import DomainConfig
from hazard_platform.mock._fields import generate_correlated_field

# NLCD class properties: canopy_height (m), canopy_cover (%), veg_density (0-1)
_NLCD_PROPERTIES: dict[int, dict[str, tuple[float, float]]] = {
    11: {"canopy_height": (0, 0), "canopy_cover": (0, 0), "veg_density": (0, 0.1)},
    21: {"canopy_height": (2, 8), "canopy_cover": (5, 25), "veg_density": (0.1, 0.4)},
    22: {"canopy_height": (2, 6), "canopy_cover": (5, 20), "veg_density": (0.1, 0.3)},
    23: {"canopy_height": (1, 4), "canopy_cover": (2, 10), "veg_density": (0.05, 0.2)},
    24: {"canopy_height": (0, 2), "canopy_cover": (0, 5), "veg_density": (0.0, 0.1)},
    31: {"canopy_height": (0, 0.5), "canopy_cover": (0, 2), "veg_density": (0.0, 0.05)},
    41: {"canopy_height": (10, 25), "canopy_cover": (40, 80), "veg_density": (0.6, 0.9)},
    42: {"canopy_height": (12, 30), "canopy_cover": (50, 90), "veg_density": (0.7, 0.95)},
    43: {"canopy_height": (10, 28), "canopy_cover": (45, 85), "veg_density": (0.65, 0.9)},
    52: {"canopy_height": (1, 4), "canopy_cover": (20, 60), "veg_density": (0.3, 0.6)},
    71: {"canopy_height": (0.1, 1), "canopy_cover": (30, 80), "veg_density": (0.3, 0.7)},
    82: {"canopy_height": (0.3, 2), "canopy_cover": (40, 90), "veg_density": (0.4, 0.8)},
    90: {"canopy_height": (8, 20), "canopy_cover": (30, 70), "veg_density": (0.5, 0.8)},
    95: {"canopy_height": (0.2, 2), "canopy_cover": (40, 90), "veg_density": (0.5, 0.9)},
}

# RI-specific class weights (approximate real distribution)
_RI_CLASS_WEIGHTS: dict[int, float] = {
    11: 0.05, 21: 0.12, 22: 0.15, 23: 0.10, 24: 0.04,
    31: 0.01, 41: 0.18, 42: 0.04, 43: 0.08, 52: 0.03,
    71: 0.03, 82: 0.02, 90: 0.06, 95: 0.09,
}


def generate_mock_landcover(
    grid: pd.DataFrame,
    config: DomainConfig,
) -> pd.DataFrame:
    """Generate mock land cover data with spatially correlated NLCD classes.

    Assigns NLCD classes based on spatially correlated random fields with
    RI-specific class distribution weights.

    Args:
        grid: Domain grid DataFrame with h3_index_res9, centroid_lat, centroid_lon.
        config: Domain configuration with mock landcover parameters.

    Returns:
        DataFrame with columns: latitude, longitude, nlcd_class, canopy_height_m,
        canopy_cover_pct, vegetation_density.
    """
    lc_cfg = config.mock.landcover
    seed = config.mock.seed + 200
    rng = np.random.default_rng(seed)
    n = len(grid)
    lats = grid["centroid_lat"].values
    lons = grid["centroid_lon"].values

    available_classes = [c for c in lc_cfg.nlcd_classes if c in _RI_CLASS_WEIGHTS]
    if not available_classes:
        available_classes = lc_cfg.nlcd_classes

    weights = np.array([_RI_CLASS_WEIGHTS.get(c, 0.05) for c in available_classes])
    weights = weights / weights.sum()

    # Spatially correlated class assignment
    primary_field = generate_correlated_field(
        lats, lons, seed=seed, correlation_length_deg=0.04
    )
    cum_weights = np.cumsum(weights)

    # The correlated field is approximately NORMAL (mean 0.44, sd 0.13, range
    # 0.05-0.87 over Rhode Island), not uniform, so using it directly as a
    # quantile against the cumulative weights does not reproduce the weights:
    # water (5 % intended) and emergent wetlands (9 %) came out as exactly
    # zero cells, because the field never reaches either tail, while deciduous
    # forest took 35 % against 18 % intended - a 17-point error on the largest
    # class. Rank-transforming to uniform fixes the shares and costs nothing
    # spatially, because a rank transform is monotone: it relabels values
    # without moving any cell relative to its neighbours, so the correlation
    # length is preserved.
    ranks = np.argsort(np.argsort(primary_field))
    uniform_field = (ranks + 0.5) / len(ranks)

    nlcd_classes = np.array(available_classes)[
        np.searchsorted(cum_weights, uniform_field).clip(0, len(available_classes) - 1)
    ]

    # Properties based on assigned class
    canopy_height = np.zeros(n)
    canopy_cover = np.zeros(n)
    veg_density = np.zeros(n)

    for i, cls in enumerate(nlcd_classes):
        props = _NLCD_PROPERTIES.get(int(cls), _NLCD_PROPERTIES[21])
        canopy_height[i] = rng.uniform(*props["canopy_height"])
        canopy_cover[i] = rng.uniform(*props["canopy_cover"])
        veg_density[i] = rng.uniform(*props["veg_density"])

    return pd.DataFrame({
        "latitude": lats,
        "longitude": lons,
        "nlcd_class": nlcd_classes.astype(int),
        "canopy_height_m": np.round(canopy_height, 2),
        "canopy_cover_pct": np.round(canopy_cover, 1),
        "vegetation_density": np.round(veg_density, 3),
    })
