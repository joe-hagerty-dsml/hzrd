"""Mock coastal distance data generator."""

from __future__ import annotations

import numpy as np
import pandas as pd

from hazard_platform.config.models import DomainConfig
from hazard_platform.spatial.crs import transform_coords

# Approximate RI coastline reference points (lon, lat) for distance calculation
_RI_COASTLINE_POINTS = np.array([
    [-71.860, 41.150], [-71.790, 41.160], [-71.720, 41.170],
    [-71.650, 41.190], [-71.580, 41.190], [-71.520, 41.200],
    [-71.460, 41.210], [-71.400, 41.260], [-71.380, 41.320],
    [-71.370, 41.380], [-71.390, 41.440], [-71.410, 41.500],
    [-71.400, 41.580], [-71.380, 41.640], [-71.340, 41.700],
    [-71.320, 41.720], [-71.260, 41.690], [-71.200, 41.640],
    [-71.180, 41.580], [-71.190, 41.520], [-71.170, 41.470],
    [-71.160, 41.420], [-71.160, 41.360], [-71.210, 41.310],
    [-71.260, 41.250], [-71.320, 41.200], [-71.380, 41.160],
    [-71.460, 41.130], [-71.550, 41.110], [-71.650, 41.100],
    [-71.750, 41.120],
])


def generate_mock_coast(
    grid: pd.DataFrame,
    config: DomainConfig,
) -> pd.DataFrame:
    """Generate mock distance-to-coast data.

    Computes approximate distance to the nearest coastline point using
    projected coordinates for metric accuracy.

    Args:
        grid: Domain grid DataFrame with h3_index_res9, centroid_lat, centroid_lon.
        config: Domain configuration with mock coast parameters.

    Returns:
        DataFrame with columns: latitude, longitude, distance_to_coast_km,
        nearest_coast_bearing_deg, coastal_exposure_index.
    """
    coast_cfg = config.mock.coast
    lats = grid["centroid_lat"].values
    lons = grid["centroid_lon"].values
    n = len(grid)

    comp_crs = config.computation_crs
    storage_crs = config.storage_crs

    point_x, point_y = transform_coords(lons, lats, storage_crs, comp_crs)
    coast_x, coast_y = transform_coords(
        _RI_COASTLINE_POINTS[:, 0],
        _RI_COASTLINE_POINTS[:, 1],
        storage_crs,
        comp_crs,
    )

    distances_m = np.full(n, np.inf)
    nearest_coast_idx = np.zeros(n, dtype=int)

    for j in range(len(coast_x)):
        d = np.sqrt((point_x - coast_x[j]) ** 2 + (point_y - coast_y[j]) ** 2)
        closer = d < distances_m
        distances_m[closer] = d[closer]
        nearest_coast_idx[closer] = j

    distance_km = np.clip(distances_m / 1000.0, 0, coast_cfg.max_distance_km)

    # Bearing to nearest coast point
    dx = coast_x[nearest_coast_idx] - point_x
    dy = coast_y[nearest_coast_idx] - point_y
    bearing_rad = np.arctan2(dx, dy)
    bearing_deg = np.degrees(bearing_rad) % 360

    # Coastal exposure index: exponential decay
    exposure_index = np.exp(-distance_km / 10.0)

    return pd.DataFrame({
        "latitude": lats,
        "longitude": lons,
        "distance_to_coast_km": np.round(distance_km, 3),
        "nearest_coast_bearing_deg": np.round(bearing_deg, 1),
        "coastal_exposure_index": np.round(exposure_index, 4),
    })
