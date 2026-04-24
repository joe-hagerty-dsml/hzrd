"""Mock soils data generator (SSURGO-like soil properties)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from hazard_platform.config.models import DomainConfig
from hazard_platform.mock._fields import generate_correlated_field


def generate_mock_soils(
    grid: pd.DataFrame,
    config: DomainConfig,
) -> pd.DataFrame:
    """Generate mock soil property data with spatially correlated features.

    Produces SSURGO-like soil variables including texture class, drainage class,
    hydraulic conductivity, depth, and particle-size fractions.

    Args:
        grid: Domain grid DataFrame with h3_index_res9, centroid_lat, centroid_lon.
        config: Domain configuration with mock soil parameters.

    Returns:
        DataFrame with columns: latitude, longitude, mukey, texture_class,
        drainage_class, ksat_um_per_s, depth_cm, clay_pct, sand_pct, silt_pct,
        organic_matter_pct.
    """
    soils_cfg = config.mock.soils
    seed = config.mock.seed + 100
    rng = np.random.default_rng(seed)
    n = len(grid)
    lats = grid["centroid_lat"].values
    lons = grid["centroid_lon"].values

    # Texture class via correlated field
    texture_field = generate_correlated_field(
        lats, lons, seed=seed, correlation_length_deg=0.06
    )
    n_textures = len(soils_cfg.dominant_textures)
    texture_indices = np.clip(
        (texture_field * n_textures).astype(int), 0, n_textures - 1
    )
    textures = [soils_cfg.dominant_textures[i] for i in texture_indices]

    # Drainage class via correlated field
    drainage_field = generate_correlated_field(
        lats, lons, seed=seed + 1, correlation_length_deg=0.07
    )
    n_drainage = len(soils_cfg.drainage_classes)
    drainage_indices = np.clip(
        (drainage_field * n_drainage).astype(int), 0, n_drainage - 1
    )
    drainage = [soils_cfg.drainage_classes[i] for i in drainage_indices]

    # Texture-dependent particle fractions
    texture_fractions: dict[str, dict[str, tuple[float, float]]] = {
        "sandy_loam": {"clay": (8, 15), "sand": (50, 70), "silt": (20, 35)},
        "loam": {"clay": (15, 25), "sand": (30, 50), "silt": (30, 50)},
        "silt_loam": {"clay": (10, 20), "sand": (10, 30), "silt": (55, 75)},
        "clay_loam": {"clay": (25, 40), "sand": (20, 40), "silt": (20, 45)},
    }
    default_fractions = {"clay": (15, 25), "sand": (30, 50), "silt": (30, 50)}

    clay_pct = np.zeros(n)
    sand_pct = np.zeros(n)
    silt_pct = np.zeros(n)

    for i, tex in enumerate(textures):
        fracs = texture_fractions.get(tex, default_fractions)
        clay_pct[i] = rng.uniform(*fracs["clay"])
        sand_pct[i] = rng.uniform(*fracs["sand"])
        silt_pct[i] = rng.uniform(*fracs["silt"])

    # Normalize to 100%
    total = clay_pct + sand_pct + silt_pct
    clay_pct = clay_pct / total * 100
    sand_pct = sand_pct / total * 100
    silt_pct = silt_pct / total * 100

    # Ksat correlates with sand content
    ksat = 0.5 + (sand_pct / 100) * 50 + rng.normal(0, 2, n).clip(-5, 10)
    ksat = np.clip(ksat, 0.1, 60.0)

    # Depth
    depth_field = generate_correlated_field(
        lats, lons, seed=seed + 2, correlation_length_deg=0.05
    )
    depth_cm = 30 + depth_field * 170

    # Organic matter
    om_field = generate_correlated_field(
        lats, lons, seed=seed + 3, correlation_length_deg=0.04
    )
    organic_matter_pct = 1.0 + om_field * 8.0

    mukeys = [f"RI{i:06d}" for i in range(n)]

    return pd.DataFrame({
        "latitude": lats,
        "longitude": lons,
        "mukey": mukeys,
        "texture_class": textures,
        "drainage_class": drainage,
        "ksat_um_per_s": np.round(ksat, 2),
        "depth_cm": np.round(depth_cm, 1),
        "clay_pct": np.round(clay_pct, 1),
        "sand_pct": np.round(sand_pct, 1),
        "silt_pct": np.round(silt_pct, 1),
        "organic_matter_pct": np.round(organic_matter_pct, 2),
    })
