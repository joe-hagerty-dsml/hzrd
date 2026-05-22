"""Raster <-> vector harmonization.

Accepts ``xarray.DataArray`` rasters (not file paths) so the foundation
layer stays free of a hard rasterio dependency. Two flavors:

- ``sample_raster_to_hex``: point sample at hex centroids (bilinear for
  continuous, nearest for categorical). The default for continuous data.
- ``aggregate_raster_to_polygon``: area-weighted aggregate of raster cells
  covered by each polygon (mean / sum / mode for categorical).

Both helpers assume the raster's spatial dims are ``y`` / ``lat`` and
``x`` / ``lon`` (xarray convention). A non-EPSG:4326 raster needs the
caller to attach ``rio.crs`` first.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd

ContinuousMethod = Literal["bilinear", "nearest"]
PolygonMethod = Literal["area_weighted_mean", "sum", "mode"]


def _detect_dims(raster) -> tuple[str, str]:
    dims = raster.dims
    y = next((d for d in ("y", "lat", "latitude") if d in dims), None)
    x = next((d for d in ("x", "lon", "longitude") if d in dims), None)
    if y is None or x is None:
        raise ValueError(
            f"Raster must have y/lat and x/lon dimensions; got dims={dims}"
        )
    return y, x


def sample_raster_to_hex(
    raster,
    hex_df: pd.DataFrame,
    *,
    method: ContinuousMethod = "bilinear",
    value_col: str = "value",
    hex_id_col: str = "h3_index_res9",
    lat_col: str = "centroid_lat",
    lon_col: str = "centroid_lon",
) -> pd.DataFrame:
    """Sample an ``xarray.DataArray`` raster at hex centroids.

    Args:
        raster: 2-D DataArray with y/lat + x/lon dims.
        hex_df: Frame with hex id + centroid lat/lon.
        method: ``"bilinear"`` for continuous fields, ``"nearest"`` for
            categorical / classified rasters.
        value_col: Name for the sampled column in the output frame.
        hex_id_col / lat_col / lon_col: Column names on ``hex_df``.

    Returns:
        DataFrame with ``hex_id_col`` + ``value_col``.
    """
    if method not in ("bilinear", "nearest"):
        raise ValueError(f"method must be 'bilinear' or 'nearest'; got {method!r}")
    if len(hex_df) == 0:
        return pd.DataFrame({hex_id_col: [], value_col: []})

    y_dim, x_dim = _detect_dims(raster)
    lats = hex_df[lat_col].to_numpy(dtype=np.float64)
    lons = hex_df[lon_col].to_numpy(dtype=np.float64)

    if method == "bilinear":
        # xarray.DataArray.interp does bilinear when method='linear'
        sampled = raster.interp(
            {y_dim: ("points", lats), x_dim: ("points", lons)},
            method="linear",
        ).values
    else:
        # interp(method='nearest') accepts the points shorthand; sel(method='nearest')
        # does not. Use interp for both so the codepath is symmetric.
        sampled = raster.interp(
            {y_dim: ("points", lats), x_dim: ("points", lons)},
            method="nearest",
        ).values

    return pd.DataFrame(
        {hex_id_col: hex_df[hex_id_col].to_numpy(), value_col: np.asarray(sampled)}
    )


def aggregate_raster_to_polygon(
    raster,
    polygon_gdf,
    *,
    method: PolygonMethod = "area_weighted_mean",
    polygon_id_col: str = "polygon_id",
    value_col: str = "value",
) -> pd.DataFrame:
    """Aggregate raster cells inside each polygon.

    Implementation strategy: rasterize each polygon to the input raster's
    pixel grid using ``shapely.contains``-based masking on the cell centres,
    then aggregate. This is slower than rasterio's burn step but keeps us
    rasterio-free for the foundation layer.

    Args:
        raster: 2-D ``xarray.DataArray`` with y/lat + x/lon dims and 1-D
            coordinate arrays on each.
        polygon_gdf: GeoDataFrame with a unique ``polygon_id_col``.
        method: ``"area_weighted_mean"``, ``"sum"``, or ``"mode"`` (for
            categorical rasters).
        polygon_id_col: Name of the polygon-id column.
        value_col: Name of the aggregated column in the output.

    Returns:
        DataFrame with one row per polygon: ``polygon_id_col`` + ``value_col``.
    """
    if method not in ("area_weighted_mean", "sum", "mode"):
        raise ValueError(
            f"method must be one of area_weighted_mean / sum / mode; got {method!r}"
        )

    y_dim, x_dim = _detect_dims(raster)
    ys = np.asarray(raster.coords[y_dim].values, dtype=np.float64)
    xs = np.asarray(raster.coords[x_dim].values, dtype=np.float64)
    grid_lon, grid_lat = np.meshgrid(xs, ys)  # shape (ny, nx)
    values = np.asarray(raster.values)

    # Build a flat boolean mask once per polygon via shapely.contains_xy
    import shapely

    records = []
    flat_lon = grid_lon.ravel()
    flat_lat = grid_lat.ravel()
    flat_val = values.ravel()

    for _, row in polygon_gdf.iterrows():
        geom = row.geometry
        mask = shapely.contains_xy(geom, flat_lon, flat_lat)
        sel = flat_val[mask]
        if sel.size == 0:
            agg = float("nan")
        elif method == "area_weighted_mean":
            # All raster cells are equal-sized so "area weighted" == arithmetic mean
            # in the raster's own CRS. Documenting that assumption here.
            agg = float(np.nanmean(sel))
        elif method == "sum":
            agg = float(np.nansum(sel))
        else:  # mode
            vals, counts = np.unique(sel[~np.isnan(sel)] if sel.dtype.kind == "f" else sel,
                                     return_counts=True)
            agg = float(vals[counts.argmax()]) if vals.size else float("nan")
        records.append({polygon_id_col: row[polygon_id_col], value_col: agg})

    return pd.DataFrame(records)
