"""Distance-transform helpers — per-cell nearest-feature distance in metres.

Uses ``geopandas.sjoin_nearest`` with the result projected into a metric CRS
so the returned distances are real metres regardless of the input geometry
CRS. Cells are anchored at their centroid (``centroid_lat``/``centroid_lon``)
which matches every other foundation table's spatial convention.
"""

from __future__ import annotations

from typing import Iterable

import geopandas as gpd
import pandas as pd
from shapely.geometry import Point

_KNOWN_FEATURE_KINDS = frozenset(
    [
        "coast",
        "open_water",
        "stream",
        "river",
        "lake",
        "road",
        "rail",
        "infrastructure",
    ]
)


def _grid_to_points_gdf(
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


def distance_to_features(
    grid_df: pd.DataFrame,
    features_gdf: gpd.GeoDataFrame,
    *,
    feature_kind: str,
    cell_id_col: str = "h3_index_res9",
    lat_col: str = "centroid_lat",
    lon_col: str = "centroid_lon",
    source_crs: str = "EPSG:4326",
    metric_crs: str = "EPSG:5070",
) -> pd.DataFrame:
    """Per-cell nearest-feature distance in metres.

    Args:
        grid_df: Frame with cell id + centroid lat/lon.
        features_gdf: ``geopandas.GeoDataFrame`` with the feature geometries.
        feature_kind: Label embedded in the output column name; must be a
            known kind (coast / open_water / stream / river / lake / road /
            rail / infrastructure).
        cell_id_col: Cell-id column on ``grid_df`` (default H3 res-9).
        lat_col / lon_col: Centroid columns on ``grid_df``.
        source_crs: CRS of the centroid columns.
        metric_crs: CRS used for the distance calculation. Default Albers
            equal-area (EPSG:5070) is appropriate for CONUS.

    Returns:
        DataFrame with two columns: the cell id and ``distance_to_<kind>_m``.
    """
    if feature_kind not in _KNOWN_FEATURE_KINDS:
        raise ValueError(
            f"feature_kind {feature_kind!r} not in known kinds: {sorted(_KNOWN_FEATURE_KINDS)}"
        )
    if len(grid_df) == 0:
        return pd.DataFrame({cell_id_col: [], f"distance_to_{feature_kind}_m": []})
    if len(features_gdf) == 0:
        # No features => infinite distance. Use NaN to flag the caller.
        out = grid_df[[cell_id_col]].copy()
        out[f"distance_to_{feature_kind}_m"] = pd.NA
        return out.reset_index(drop=True)

    cells_gdf = _grid_to_points_gdf(
        grid_df, lat_col=lat_col, lon_col=lon_col, cell_id_col=cell_id_col, source_crs=source_crs
    ).to_crs(metric_crs)
    feats = features_gdf.to_crs(metric_crs)
    feats = feats[[feats.geometry.name]].reset_index(drop=True)

    joined = gpd.sjoin_nearest(cells_gdf, feats, how="left", distance_col="_dist_m")
    out = pd.DataFrame(
        {
            cell_id_col: joined[cell_id_col].to_numpy(),
            f"distance_to_{feature_kind}_m": joined["_dist_m"].to_numpy(),
        }
    )
    # sjoin_nearest can return duplicates when multiple features tie. Keep the
    # first per cell.
    return out.drop_duplicates(subset=[cell_id_col], keep="first").reset_index(drop=True)


def distance_to_many(
    grid_df: pd.DataFrame,
    features_map: dict[str, gpd.GeoDataFrame],
    *,
    cell_id_col: str = "h3_index_res9",
    lat_col: str = "centroid_lat",
    lon_col: str = "centroid_lon",
    source_crs: str = "EPSG:4326",
    metric_crs: str = "EPSG:5070",
) -> pd.DataFrame:
    """Distance to many feature kinds joined into one wide frame.

    ``features_map`` is a dict like ``{"coast": coast_gdf, "stream": streams_gdf}``.
    The output has one row per cell with one ``distance_to_<kind>_m`` column
    per supplied kind.
    """
    out = grid_df[[cell_id_col]].drop_duplicates().reset_index(drop=True)
    for kind, gdf in features_map.items():
        d = distance_to_features(
            grid_df,
            gdf,
            feature_kind=kind,
            cell_id_col=cell_id_col,
            lat_col=lat_col,
            lon_col=lon_col,
            source_crs=source_crs,
            metric_crs=metric_crs,
        )
        out = out.merge(d, on=cell_id_col, how="left")
    return out


def known_feature_kinds() -> Iterable[str]:
    return frozenset(_KNOWN_FEATURE_KINDS)
