"""Shared utilities for generating spatially correlated random fields."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import gaussian_filter


def generate_correlated_field(
    lats: NDArray[np.float64],
    lons: NDArray[np.float64],
    seed: int,
    correlation_length_deg: float = 0.05,
    grid_resolution: int = 200,
) -> NDArray[np.float64]:
    """Generate a spatially correlated random field over irregular point locations.

    Creates a regular grid, generates white noise, applies Gaussian smoothing for
    spatial correlation, then interpolates to the given point locations.

    Args:
        lats: Latitude values of target points.
        lons: Longitude values of target points.
        seed: Random seed for reproducibility.
        correlation_length_deg: Spatial correlation length in degrees.
        grid_resolution: Number of grid points per axis for the intermediate grid.

    Returns:
        Array of spatially correlated random values in [0, 1] at each point location.
    """
    rng = np.random.default_rng(seed)

    lat_min, lat_max = float(np.min(lats)), float(np.max(lats))
    lon_min, lon_max = float(np.min(lons)), float(np.max(lons))

    lat_buf = (lat_max - lat_min) * 0.05
    lon_buf = (lon_max - lon_min) * 0.05

    lat_grid = np.linspace(lat_min - lat_buf, lat_max + lat_buf, grid_resolution)
    lon_grid = np.linspace(lon_min - lon_buf, lon_max + lon_buf, grid_resolution)

    noise = rng.standard_normal((grid_resolution, grid_resolution))

    lat_step = (lat_grid[-1] - lat_grid[0]) / (grid_resolution - 1)
    sigma_cells = correlation_length_deg / lat_step

    smoothed = gaussian_filter(noise, sigma=max(sigma_cells, 1.0))

    field_min = smoothed.min()
    field_max = smoothed.max()
    if field_max > field_min:
        smoothed = (smoothed - field_min) / (field_max - field_min)
    else:
        smoothed = np.full_like(smoothed, 0.5)

    lat_indices = np.searchsorted(lat_grid, lats).clip(0, grid_resolution - 1)
    lon_indices = np.searchsorted(lon_grid, lons).clip(0, grid_resolution - 1)

    return smoothed[lat_indices, lon_indices]


def scale_field(
    field: NDArray[np.float64],
    low: float,
    high: float,
    mean: float | None = None,
) -> NDArray[np.float64]:
    """Scale a [0, 1] field to a specified range, optionally adjusting the mean.

    Args:
        field: Values in [0, 1].
        low: Target minimum value.
        high: Target maximum value.
        mean: Optional target mean. If provided, the field is shifted to match.

    Returns:
        Scaled field values.
    """
    scaled = field * (high - low) + low

    if mean is not None:
        current_mean = np.mean(scaled)
        shift = mean - current_mean
        scaled = np.clip(scaled + shift, low, high)

    return scaled
