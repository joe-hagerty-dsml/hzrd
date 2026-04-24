"""Coordinate reference system transformation utilities."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from pyproj import CRS, Transformer


def get_transformer(source_crs: str, target_crs: str) -> Transformer:
    """Create a pyproj Transformer between two CRS.

    Args:
        source_crs: Source CRS string (e.g., 'EPSG:4326').
        target_crs: Target CRS string (e.g., 'EPSG:32619').

    Returns:
        A pyproj Transformer instance.
    """
    return Transformer.from_crs(
        CRS.from_user_input(source_crs),
        CRS.from_user_input(target_crs),
        always_xy=True,
    )


def transform_coords(
    lons: NDArray[np.float64],
    lats: NDArray[np.float64],
    source_crs: str,
    target_crs: str,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Transform coordinate arrays between CRS.

    Args:
        lons: Array of longitudes (or x coordinates in source CRS).
        lats: Array of latitudes (or y coordinates in source CRS).
        source_crs: Source CRS string.
        target_crs: Target CRS string.

    Returns:
        Tuple of (x, y) arrays in the target CRS.
    """
    transformer = get_transformer(source_crs, target_crs)
    x, y = transformer.transform(lons, lats)
    return np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)


def validate_crs(crs_string: str) -> CRS:
    """Validate and parse a CRS string.

    Args:
        crs_string: CRS identifier string (e.g., 'EPSG:4326').

    Returns:
        Parsed CRS object.

    Raises:
        pyproj.exceptions.CRSError: If the CRS string is invalid.
    """
    return CRS.from_user_input(crs_string)
