"""Mock terrain data generator (elevation, slope, aspect)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from hazard_platform.config.models import DomainConfig
from hazard_platform.mock._fields import generate_correlated_field, scale_field


def generate_mock_terrain(
    grid: pd.DataFrame,
    config: DomainConfig,
) -> pd.DataFrame:
    """Generate mock terrain data with spatially correlated elevation, slope, and aspect.

    Elevation follows a smoothed random field scaled to the domain's elevation range,
    with higher values tending toward the northwest (mimicking RI's actual gradient).

    Args:
        grid: Domain grid DataFrame with h3_index_res9, centroid_lat, centroid_lon.
        config: Domain configuration with mock terrain parameters.

    Returns:
        DataFrame with columns: latitude, longitude, elevation_m, slope_deg, aspect_deg.
    """
    terrain_cfg = config.mock.terrain
    seed = config.mock.seed
    lats = grid["centroid_lat"].values
    lons = grid["centroid_lon"].values

    elev_field = generate_correlated_field(
        lats, lons, seed=seed, correlation_length_deg=0.08
    )

    # NW-to-SE gradient (higher in NW for RI)
    lat_norm = (lats - lats.min()) / (lats.max() - lats.min() + 1e-10)
    lon_norm = (lons - lons.min()) / (lons.max() - lons.min() + 1e-10)
    gradient = 0.6 * lat_norm + 0.4 * (1.0 - lon_norm)
    gradient = (gradient - gradient.min()) / (gradient.max() - gradient.min() + 1e-10)

    blended = 0.5 * elev_field + 0.5 * gradient
    blended = (blended - blended.min()) / (blended.max() - blended.min() + 1e-10)

    elevation_m = scale_field(
        blended,
        low=terrain_cfg.elevation_range_m[0],
        high=terrain_cfg.elevation_range_m[1],
        mean=terrain_cfg.mean_elevation_m,
    )

    # Slope: steeper in higher elevations
    slope_field = generate_correlated_field(
        lats, lons, seed=seed + 1, correlation_length_deg=0.03
    )
    max_slope = np.where(elevation_m > 100, 20.0, np.where(elevation_m > 50, 12.0, 5.0))
    slope_deg = slope_field * max_slope

    # Aspect: 0-360 degrees
    aspect_field = generate_correlated_field(
        lats, lons, seed=seed + 2, correlation_length_deg=0.04
    )
    aspect_deg = aspect_field * 360.0

    return pd.DataFrame({
        "latitude": lats,
        "longitude": lons,
        "elevation_m": np.round(elevation_m, 2),
        "slope_deg": np.round(slope_deg, 2),
        "aspect_deg": np.round(aspect_deg, 1),
    })
