"""Shared utilities for generating spatially correlated random fields.

The smoothing width here is derived from the *extent of the points passed in*,
which makes the cost of this module scale inversely with how much data it is
given. That is backwards, and at small point counts it stops being a
performance problem and becomes a correctness one. See
:data:`MAX_SIGMA_FRACTION`.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import gaussian_filter

#: Largest Gaussian sigma allowed, as a fraction of ``grid_resolution``.
#:
#: Sigma is ``correlation_length_deg / grid_step``, and ``grid_step`` comes from
#: the span of the points handed in - so a caller passing a *subset* of its
#: points gets a smaller span, a smaller step and therefore a LARGER sigma. The
#: fewer points, the wider the kernel. Measured on the soil support pipeline
#: over a 0.1 degree test domain, where ``generate_mock_precipitation`` asks for
#: an intensity field over only the cells that rained that day:
#:
#: ===========  =============  ====================
#: points in    sigma (cells)  Gaussian radius (px)
#: ===========  =============  ====================
#: 15                  289              1 157
#: 4                   194                774
#: 2               109 117            436 466
#: ===========  =============  ====================
#:
#: The grid is 200 px wide. A kernel of radius 436 466 applied to a 200-element
#: axis took 0.69 s per call and 94 s for a run over 15 cells and 10 days - but
#: the real problem is what it returns. At that width every output pixel is the
#: array mean, so the field is constant to within floating-point round-off, and
#: the min-max stretch that follows then amplifies that round-off back into a
#: full [0, 1] range. The values were not a smooth field; they were rescaled
#: noise in the last bits of the mantissa.
#:
#: Capping sigma at ``grid_resolution / 8`` keeps the 4-sigma kernel inside half
#: the grid, which is the widest smoothing the grid can actually represent.
#: Beyond it there is no more information to be had, so the cap removes a
#: pathology rather than trading accuracy for speed.
MAX_SIGMA_FRACTION = 1.0 / 8.0

#: Minimum span, in degrees, used when the points handed in have no extent at
#: all - a single point, or several sharing a latitude. The span would otherwise
#: be 0, making ``grid_step`` 0 and sigma infinite.
MIN_SPAN_DEG = 1e-4

#: A normalized field is only stretched to [0, 1] when its range is at least
#: this, relative to its own magnitude. Below it the field is constant and the
#: stretch would be amplifying round-off; see :data:`MAX_SIGMA_FRACTION`.
FLAT_FIELD_RELATIVE_TOLERANCE = 1e-9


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
        correlation_length_deg: Spatial correlation length in degrees. Capped in
            effect at the widest smoothing the grid can represent; see
            :data:`MAX_SIGMA_FRACTION`.
        grid_resolution: Number of grid points per axis for the intermediate grid.

    Returns:
        Array of spatially correlated random values in [0, 1] at each point location.
        A field whose correlation length covers the whole domain comes back
        constant at 0.5 rather than as a stretched round-off pattern.
    """
    if grid_resolution < 2:
        raise ValueError(f"grid_resolution must be at least 2, got {grid_resolution}")
    lats = np.asarray(lats, dtype=np.float64)
    lons = np.asarray(lons, dtype=np.float64)
    if lats.size == 0:
        return np.zeros(0, dtype=np.float64)

    rng = np.random.default_rng(seed)

    lat_min, lat_max = float(np.min(lats)), float(np.max(lats))
    lon_min, lon_max = float(np.min(lons)), float(np.max(lons))

    # A degenerate extent - one point, or several on the same parallel - would
    # give a zero grid step and an infinite sigma.
    lat_span = max(lat_max - lat_min, MIN_SPAN_DEG)
    lon_span = max(lon_max - lon_min, MIN_SPAN_DEG)

    lat_buf = lat_span * 0.05
    lon_buf = lon_span * 0.05

    lat_grid = np.linspace(lat_min - lat_buf, lat_min + lat_span + lat_buf, grid_resolution)
    lon_grid = np.linspace(lon_min - lon_buf, lon_min + lon_span + lon_buf, grid_resolution)

    noise = rng.standard_normal((grid_resolution, grid_resolution))

    lat_step = (lat_grid[-1] - lat_grid[0]) / (grid_resolution - 1)
    sigma_cells = correlation_length_deg / lat_step
    sigma_cells = min(max(sigma_cells, 1.0), MAX_SIGMA_FRACTION * grid_resolution)

    smoothed = gaussian_filter(noise, sigma=sigma_cells)

    field_min = float(smoothed.min())
    field_max = float(smoothed.max())
    scale = max(abs(field_min), abs(field_max), 1.0)
    if field_max - field_min > FLAT_FIELD_RELATIVE_TOLERANCE * scale:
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
