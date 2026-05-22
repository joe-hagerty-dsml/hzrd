"""CRS registry and reprojection helpers for geometries and rasters.

Builds on :mod:`hazard_platform.spatial.crs` for the coordinate-array
``transform_coords`` and adds geometry / raster paths needed by the
foundation engines (polygon overlay, distance, raster sampling).
"""

from __future__ import annotations

import functools

from pyproj import CRS, Transformer
from shapely.geometry.base import BaseGeometry
from shapely.ops import transform as shapely_transform

from hazard_platform.spatial.crs import (  # re-export for convenience
    get_transformer,
    transform_coords,
    validate_crs,
)

__all__ = [
    "get_transformer",
    "transform_coords",
    "validate_crs",
    "reproject_geometry",
    "reproject_raster",
]


@functools.lru_cache(maxsize=128)
def _cached_transformer(source_crs: str, target_crs: str) -> Transformer:
    return Transformer.from_crs(
        CRS.from_user_input(source_crs),
        CRS.from_user_input(target_crs),
        always_xy=True,
    )


def reproject_geometry(
    geom: BaseGeometry,
    *,
    source_crs: str,
    target_crs: str,
) -> BaseGeometry:
    """Reproject a single shapely geometry from ``source_crs`` to ``target_crs``.

    Uses ``always_xy=True`` so callers can pass lon/lat in either direction
    consistently. Identity reprojection returns the input unchanged.
    """
    if source_crs == target_crs:
        return geom
    transformer = _cached_transformer(source_crs, target_crs)
    return shapely_transform(transformer.transform, geom)


def reproject_raster(
    raster,
    *,
    source_crs: str,
    target_crs: str,
    target_resolution_m: float | None = None,
):
    """Reproject an ``xarray.DataArray`` raster between CRS.

    Requires the ``rioxarray`` accessor (``raster.rio``). We accept
    DataArrays — not file paths — so the foundation layer stays free of
    a hard rasterio dependency. If ``rioxarray`` is not installed, callers
    are told how to enable the path.

    Args:
        raster: ``xarray.DataArray`` with a ``rio`` accessor.
        source_crs: CRS of ``raster`` (used only if the array lacks ``rio.crs``).
        target_crs: Target CRS string.
        target_resolution_m: Optional output resolution (in target-CRS units).

    Returns:
        A new ``xarray.DataArray`` in the target CRS.
    """
    try:
        import rioxarray  # noqa: F401  (registers the .rio accessor)
    except ImportError as exc:  # pragma: no cover - exercised in environments without rioxarray
        raise RuntimeError(
            "reproject_raster requires the 'rioxarray' package. "
            "Install it with `pip install rioxarray rasterio`."
        ) from exc
    if raster.rio.crs is None:
        raster = raster.rio.write_crs(source_crs)
    kwargs = {}
    if target_resolution_m is not None:
        kwargs["resolution"] = target_resolution_m
    return raster.rio.reproject(target_crs, **kwargs)
