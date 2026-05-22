"""Polygon overlay / spatial-filter helpers.

Supports four overlay modes:

- ``intersects``: cell touches the polygon at all
- ``contains``: polygon fully contains the cell centroid (alias for
  ``centroid_within`` when cell geometry is a point; alias for shapely
  ``contains`` when cell geometry is a polygon)
- ``centroid_within``: cell centroid lies inside the polygon (default;
  matches existing terrain pipeline behavior)
- ``buffered_intersects``: cell centroid within ``buffer_m`` metres of
  the polygon

The mode is stamped on every output row so downstream consumers can audit
how membership was computed.
"""

from __future__ import annotations

from typing import Iterable

import geopandas as gpd
import pandas as pd
from shapely.geometry import Point

VALID_MODES = frozenset(
    ["intersects", "contains", "centroid_within", "buffered_intersects"]
)


def _centroids_gdf(
    grid_df: pd.DataFrame,
    *,
    lat_col: str,
    lon_col: str,
    cell_id_col: str,
    source_crs: str,
) -> gpd.GeoDataFrame:
    geometry = [Point(lon, lat) for lat, lon in zip(grid_df[lat_col], grid_df[lon_col])]
    return gpd.GeoDataFrame(
        {cell_id_col: grid_df[cell_id_col].to_numpy()},
        geometry=geometry,
        crs=source_crs,
    )


def overlay_membership(
    grid_df: pd.DataFrame,
    polygon_gdf: gpd.GeoDataFrame,
    *,
    polygon_id_col: str,
    polygon_kind: str,
    mode: str = "centroid_within",
    buffer_m: float = 0.0,
    cell_id_col: str = "h3_index_res9",
    lat_col: str = "centroid_lat",
    lon_col: str = "centroid_lon",
    source_crs: str = "EPSG:4326",
    metric_crs: str = "EPSG:5070",
) -> pd.DataFrame:
    """Return a ``(cell_id, polygon_id)`` membership table.

    Args:
        grid_df: Frame with the cell id + centroid lat/lon columns.
        polygon_gdf: GeoDataFrame of polygons; must contain ``polygon_id_col``.
        polygon_id_col: Name of the unique polygon-id column.
        polygon_kind: Label for the kind of polygon (state / county /
            service_territory / feeder / watershed / municipality / custom).
            Stamped on every output row.
        mode: One of :data:`VALID_MODES`. Default ``centroid_within``.
        buffer_m: Buffer distance (in metric CRS units) for
            ``buffered_intersects``. Ignored for other modes.
        cell_id_col / lat_col / lon_col: Column names on ``grid_df``.
        source_crs / metric_crs: CRS handling. The metric CRS is used for any
            mode that needs metres (currently only ``buffered_intersects``).

    Returns:
        DataFrame with columns ``cell_id_col``, ``polygon_id``, ``polygon_kind``,
        ``overlay_mode``. One row per (cell, polygon) match. A cell that
        matches no polygon does not appear in the output.
    """
    if mode not in VALID_MODES:
        raise ValueError(f"mode must be in {sorted(VALID_MODES)}; got {mode!r}")
    if polygon_id_col not in polygon_gdf.columns:
        raise KeyError(f"polygon_gdf missing polygon id column {polygon_id_col!r}")
    if len(grid_df) == 0 or len(polygon_gdf) == 0:
        return pd.DataFrame(
            {cell_id_col: [], "polygon_id": [], "polygon_kind": [], "overlay_mode": []}
        )

    cells = _centroids_gdf(
        grid_df, lat_col=lat_col, lon_col=lon_col, cell_id_col=cell_id_col, source_crs=source_crs
    )

    if mode == "buffered_intersects":
        cells_m = cells.to_crs(metric_crs)
        polys_m = polygon_gdf.to_crs(metric_crs).copy()
        polys_m["geometry"] = polys_m.geometry.buffer(float(buffer_m))
        joined = gpd.sjoin(cells_m, polys_m[[polygon_id_col, polys_m.geometry.name]],
                           how="inner", predicate="intersects")
    elif mode in ("intersects", "contains"):
        polys = polygon_gdf[[polygon_id_col, polygon_gdf.geometry.name]].to_crs(source_crs)
        predicate = "within" if mode == "contains" else "intersects"
        joined = gpd.sjoin(cells, polys, how="inner", predicate=predicate)
    else:  # centroid_within
        polys = polygon_gdf[[polygon_id_col, polygon_gdf.geometry.name]].to_crs(source_crs)
        joined = gpd.sjoin(cells, polys, how="inner", predicate="within")

    if len(joined) == 0:
        return pd.DataFrame(
            {cell_id_col: [], "polygon_id": [], "polygon_kind": [], "overlay_mode": []}
        )

    out = pd.DataFrame(
        {
            cell_id_col: joined[cell_id_col].to_numpy(),
            "polygon_id": joined[polygon_id_col].astype(str).to_numpy(),
            "polygon_kind": polygon_kind,
            "overlay_mode": mode,
        }
    )
    return out.drop_duplicates(subset=[cell_id_col, "polygon_id"]).reset_index(drop=True)


def filter_by_polygon(
    grid_df: pd.DataFrame,
    polygon_gdf: gpd.GeoDataFrame,
    *,
    mode: str = "centroid_within",
    buffer_m: float = 0.0,
    cell_id_col: str = "h3_index_res9",
    lat_col: str = "centroid_lat",
    lon_col: str = "centroid_lon",
    source_crs: str = "EPSG:4326",
    metric_crs: str = "EPSG:5070",
) -> pd.DataFrame:
    """Return ``grid_df`` rows whose cells satisfy the overlay condition.

    Convenience wrapper around :func:`overlay_membership` for the common case
    of "keep only cells inside this polygon set".
    """
    membership = overlay_membership(
        grid_df,
        polygon_gdf,
        polygon_id_col=polygon_gdf.columns[0] if "polygon_id" not in polygon_gdf.columns else "polygon_id",
        polygon_kind="custom",
        mode=mode,
        buffer_m=buffer_m,
        cell_id_col=cell_id_col,
        lat_col=lat_col,
        lon_col=lon_col,
        source_crs=source_crs,
        metric_crs=metric_crs,
    )
    keep_ids = set(membership[cell_id_col].astype(str))
    return grid_df[grid_df[cell_id_col].astype(str).isin(keep_ids)].reset_index(drop=True)


def known_modes() -> Iterable[str]:
    return frozenset(VALID_MODES)
