"""Pipeline for the Spatial Topology and Geometry framework (Level 1A).

Produces the 15 ``foundation.spatial_*`` tables for a domain. Most cells
in this output are static, so the envelope's ``date`` defaults to the
snapshot date supplied at run time.

The pipeline is pure pandas: it accepts a canonical grid frame plus
optional polygon / feature inputs and returns a dict keyed by short table
name. Inputs that aren't supplied produce empty tables (with the right
schema columns), letting downstream consumers stay declarative.

Inputs
------

``grid_df`` (required)
    Canonical 4km grid frame with ``grid_cell_id``, ``grid_row``,
    ``grid_col``, ``centroid_lat``, ``centroid_lon``. Optional
    ``h3_index_res9`` for hex outputs.

``hex_df`` (optional)
    Canonical H3 res-9 frame. Required for hex-derived tables.

``polygon_inputs`` (optional)
    Mapping ``{polygon_kind: (GeoDataFrame, id_col)}`` for each kind of
    polygon membership (state / county / watershed / service_territory /
    feeder / municipality / custom).

``feature_inputs`` (optional)
    Mapping ``{feature_kind: GeoDataFrame}`` for distance-to-features
    (coast / open_water / stream).
"""

from __future__ import annotations

import logging
import uuid

import h3
import numpy as np
import pandas as pd

from hazard_platform.foundation._base import (
    FoundationEnginePipeline,
    canonical_metadata_columns,
)
from hazard_platform.foundation.spatial import (
    distance as fs_distance,
    overlays as fs_overlays,
    topology as fs_topology,
    validation as fs_validation,
)
from hazard_platform.foundation.spatial.config import SpatialFrameworkConfig

logger = logging.getLogger(__name__)


_POLYGON_KIND_TO_TABLE = {
    "state": ("spatial_state_membership", "state_fips"),
    "county": ("spatial_county_membership", "county_fips"),
    "watershed": ("spatial_watershed_membership", "watershed_id"),
    "service_territory": ("spatial_service_territory_membership", "service_territory_id"),
    "feeder": ("spatial_feeder_membership", "feeder_id"),
}

_FEATURE_KIND_TO_TABLE = {
    "coast": "spatial_distance_to_coast",
    "open_water": "spatial_distance_to_open_water",
    "stream": "spatial_distance_to_stream",
}


class SpatialFrameworkPipeline(FoundationEnginePipeline):
    """Produce the 15 ``foundation.spatial_*`` tables from a domain spec."""

    name = "spatial"
    model_version = "0.1.0"

    def __init__(self, config: SpatialFrameworkConfig | None = None) -> None:
        self.config = config or SpatialFrameworkConfig()
        self.run_id = str(uuid.uuid4())

    # ------------------------------------------------------------------ run

    def run(
        self,
        grid_df: pd.DataFrame,
        *,
        hex_df: pd.DataFrame | None = None,
        polygon_inputs: dict[str, tuple] | None = None,
        feature_inputs: dict[str, object] | None = None,
        snapshot_date: pd.Timestamp | None = None,
        source_forcing: str = "silver",
        k_hex: int = 1,
        k_grid: int = 1,
    ) -> dict[str, pd.DataFrame]:
        """Run the spatial framework pipeline.

        Returns a dict keyed by short table name. Tables with no input data
        are returned empty (zero rows) but with the right column set so
        downstream consumers can ``concat`` / publish them uniformly.
        """
        fs_validation.validate_canonical_grid(grid_df)
        if hex_df is not None:
            fs_validation.validate_canonical_hex(hex_df)

        polygon_inputs = polygon_inputs or {}
        feature_inputs = feature_inputs or {}
        if snapshot_date is None:
            snapshot_date = pd.Timestamp.now("UTC").normalize()
        snapshot_date = pd.to_datetime(snapshot_date)

        outputs: dict[str, pd.DataFrame] = {}
        outputs["spatial_canonical_grid"] = self._table_canonical_grid(
            grid_df, snapshot_date, source_forcing,
        )
        if hex_df is not None:
            outputs["spatial_canonical_hex"] = self._table_canonical_hex(
                hex_df, snapshot_date, source_forcing,
            )
            outputs["spatial_grid_hex_crosswalk"] = self._table_grid_hex_crosswalk(
                hex_df, snapshot_date, source_forcing,
            )
            outputs["spatial_neighbor_graph_hex"] = self._table_hex_neighbors(
                hex_df, snapshot_date, source_forcing, k=k_hex,
            )

        outputs["spatial_neighbor_graph_grid"] = self._table_grid_neighbors(
            grid_df, snapshot_date, source_forcing, k=k_grid,
        )

        # Polygon memberships ------------------------------------------------
        membership_rows: list[pd.DataFrame] = []
        for kind, payload in polygon_inputs.items():
            poly_gdf, id_col = payload
            if kind not in _POLYGON_KIND_TO_TABLE:
                # Fall back to the polygon-overlay-index table for unknown kinds.
                table_name = "spatial_polygon_overlay_index"
                value_field = None
            else:
                table_name, value_field = _POLYGON_KIND_TO_TABLE[kind]

            membership = fs_overlays.overlay_membership(
                hex_df if hex_df is not None else grid_df,
                poly_gdf,
                polygon_id_col=id_col,
                polygon_kind=kind,
                mode=self.config.polygon_overlay_mode,
                cell_id_col="h3_index_res9" if hex_df is not None else "grid_cell_id",
            )
            outputs[table_name] = self._wrap_membership(
                membership,
                value_field=value_field,
                snapshot_date=snapshot_date,
                source_forcing=source_forcing,
                hex_df=hex_df,
                grid_df=grid_df,
            )
            if table_name != "spatial_polygon_overlay_index":
                membership_rows.append(
                    membership.assign(
                        polygon_kind=kind,
                        overlay_mode=self.config.polygon_overlay_mode,
                    )
                )

        # Always emit the polygon overlay index — even when empty.
        if "spatial_polygon_overlay_index" not in outputs:
            combined = (
                pd.concat(membership_rows, ignore_index=True)
                if membership_rows
                else pd.DataFrame(
                    columns=["h3_index_res9", "polygon_id", "polygon_kind", "overlay_mode"]
                )
            )
            outputs["spatial_polygon_overlay_index"] = self._wrap_overlay_index(
                combined, snapshot_date, source_forcing, hex_df=hex_df, grid_df=grid_df,
            )

        # Distance to features ----------------------------------------------
        for kind, gdf in feature_inputs.items():
            if kind not in _FEATURE_KIND_TO_TABLE:
                logger.warning("spatial pipeline: unknown feature_kind %r — skipping", kind)
                continue
            table_name = _FEATURE_KIND_TO_TABLE[kind]
            d = fs_distance.distance_to_features(
                hex_df if hex_df is not None else grid_df,
                gdf,
                feature_kind=kind,
                cell_id_col="h3_index_res9" if hex_df is not None else "grid_cell_id",
            )
            outputs[table_name] = self._wrap_distance(
                d,
                kind=kind,
                snapshot_date=snapshot_date,
                source_forcing=source_forcing,
                hex_df=hex_df,
                grid_df=grid_df,
            )

        outputs["spatial_geometry_quality_summary"] = self._table_quality_summary(
            grid_df, hex_df, snapshot_date, source_forcing,
        )

        logger.info(
            "Spatial pipeline produced %d tables (run_id=%s)", len(outputs), self.run_id,
        )
        return outputs

    # ------------------------------------------------------------------ helpers

    def _envelope(
        self,
        cell_ids: np.ndarray,
        lat: np.ndarray,
        lon: np.ndarray,
        *,
        snapshot_date: pd.Timestamp,
        source_forcing: str,
        is_hex: bool,
    ) -> dict[str, np.ndarray | object]:
        n = len(cell_ids)
        meta = canonical_metadata_columns(
            n_rows=n,
            run_id=self.run_id,
            model_version=self.model_version,
            config_version=self.config.framework_version,
            source_forcing=source_forcing,
            canonical_crs=self.config.storage_crs,
        )
        return {
            "grid_cell_id": cell_ids if not is_hex else np.array([""] * n, dtype=object),
            "hex_id": cell_ids if is_hex else np.array([""] * n, dtype=object),
            "geometry": np.array([None] * n, dtype=object),
            "centroid_lat": lat,
            "centroid_lon": lon,
            "date": np.full(n, snapshot_date.date()),
            **meta,
        }

    def _table_canonical_grid(self, grid_df, snapshot_date, source_forcing):
        n = len(grid_df)
        env = self._envelope(
            grid_df["grid_cell_id"].to_numpy(),
            grid_df["centroid_lat"].to_numpy(dtype=np.float64),
            grid_df["centroid_lon"].to_numpy(dtype=np.float64),
            snapshot_date=snapshot_date,
            source_forcing=source_forcing,
            is_hex=False,
        )
        return pd.DataFrame(
            {
                **env,
                "grid_resolution_m": np.full(n, self.config.canonical_grid_resolution_m),
                "source_crs": self.config.storage_crs,
            }
        )

    def _table_canonical_hex(self, hex_df, snapshot_date, source_forcing):
        n = len(hex_df)
        h3_res = int(h3.get_resolution(hex_df["h3_index_res9"].iloc[0])) if n else 9
        env = self._envelope(
            hex_df["h3_index_res9"].to_numpy(),
            hex_df["centroid_lat"].to_numpy(dtype=np.float64),
            hex_df["centroid_lon"].to_numpy(dtype=np.float64),
            snapshot_date=snapshot_date,
            source_forcing=source_forcing,
            is_hex=True,
        )
        return pd.DataFrame(
            {
                **env,
                "hex_resolution_m": np.full(n, self.config.canonical_hex_resolution_m),
                "h3_resolution": np.full(n, h3_res, dtype=np.int64),
            }
        )

    def _table_grid_hex_crosswalk(self, hex_df, snapshot_date, source_forcing):
        if "grid_cell_id" not in hex_df.columns:
            return self._empty_table(
                ["source_grid_cell_id", "target_hex_id", "area_weight"]
            )
        n = len(hex_df)
        env = self._envelope(
            hex_df["h3_index_res9"].to_numpy(),
            hex_df["centroid_lat"].to_numpy(dtype=np.float64),
            hex_df["centroid_lon"].to_numpy(dtype=np.float64),
            snapshot_date=snapshot_date,
            source_forcing=source_forcing,
            is_hex=True,
        )
        # When multiple hexes fall in the same grid cell, weight = 1/count
        counts = hex_df.groupby("grid_cell_id")["h3_index_res9"].transform("count").to_numpy()
        weights = 1.0 / np.maximum(counts.astype(np.float64), 1.0)
        return pd.DataFrame(
            {
                **env,
                "source_grid_cell_id": hex_df["grid_cell_id"].to_numpy(),
                "target_hex_id": hex_df["h3_index_res9"].to_numpy(),
                "area_weight": weights,
            }
        )

    def _table_hex_neighbors(self, hex_df, snapshot_date, source_forcing, *, k):
        edges = fs_topology.build_hex_neighbor_graph(hex_df, k=k)
        if edges.empty:
            return self._empty_table(["neighbor_hex_id", "k_hop", "edge_weight"])
        centroids = hex_df.set_index("h3_index_res9")[["centroid_lat", "centroid_lon"]]
        lat = edges["hex_id"].map(centroids["centroid_lat"]).to_numpy(dtype=np.float64)
        lon = edges["hex_id"].map(centroids["centroid_lon"]).to_numpy(dtype=np.float64)
        env = self._envelope(
            edges["hex_id"].to_numpy(),
            lat,
            lon,
            snapshot_date=snapshot_date,
            source_forcing=source_forcing,
            is_hex=True,
        )
        return pd.DataFrame(
            {
                **env,
                "neighbor_hex_id": edges["neighbor_hex_id"].to_numpy(),
                "k_hop": edges["k_hop"].to_numpy(dtype=np.int64),
                "edge_weight": edges["edge_weight"].to_numpy(dtype=np.float64),
            }
        )

    def _table_grid_neighbors(self, grid_df, snapshot_date, source_forcing, *, k):
        edges = fs_topology.build_grid_neighbor_graph(grid_df, k=k)
        if edges.empty:
            return self._empty_table(["neighbor_grid_cell_id", "k_hop", "edge_weight"])
        centroids = grid_df.set_index("grid_cell_id")[["centroid_lat", "centroid_lon"]]
        lat = edges["grid_cell_id"].map(centroids["centroid_lat"]).to_numpy(dtype=np.float64)
        lon = edges["grid_cell_id"].map(centroids["centroid_lon"]).to_numpy(dtype=np.float64)
        env = self._envelope(
            edges["grid_cell_id"].to_numpy(),
            lat,
            lon,
            snapshot_date=snapshot_date,
            source_forcing=source_forcing,
            is_hex=False,
        )
        return pd.DataFrame(
            {
                **env,
                "neighbor_grid_cell_id": edges["neighbor_grid_cell_id"].to_numpy(),
                "k_hop": edges["k_hop"].to_numpy(dtype=np.int64),
                "edge_weight": edges["edge_weight"].to_numpy(dtype=np.float64),
            }
        )

    def _wrap_membership(
        self, membership_df, *, value_field, snapshot_date, source_forcing, hex_df, grid_df,
    ):
        if membership_df.empty:
            extras = [value_field] if value_field else []
            return self._empty_table(extras)
        anchor = hex_df if hex_df is not None else grid_df
        anchor_id = "h3_index_res9" if hex_df is not None else "grid_cell_id"
        centroids = anchor.set_index(anchor_id)[["centroid_lat", "centroid_lon"]]
        lat = membership_df[anchor_id].map(centroids["centroid_lat"]).to_numpy(dtype=np.float64)
        lon = membership_df[anchor_id].map(centroids["centroid_lon"]).to_numpy(dtype=np.float64)
        env = self._envelope(
            membership_df[anchor_id].to_numpy(),
            lat,
            lon,
            snapshot_date=snapshot_date,
            source_forcing=source_forcing,
            is_hex=hex_df is not None,
        )
        cols = {**env}
        if value_field:
            cols[value_field] = membership_df["polygon_id"].to_numpy()
        return pd.DataFrame(cols)

    def _wrap_overlay_index(self, membership_df, snapshot_date, source_forcing, *, hex_df, grid_df):
        if membership_df.empty:
            return self._empty_table(["polygon_kind", "polygon_id", "overlay_mode"])
        anchor = hex_df if hex_df is not None else grid_df
        anchor_id = "h3_index_res9" if hex_df is not None else "grid_cell_id"
        centroids = anchor.set_index(anchor_id)[["centroid_lat", "centroid_lon"]]
        lat = membership_df[anchor_id].map(centroids["centroid_lat"]).to_numpy(dtype=np.float64)
        lon = membership_df[anchor_id].map(centroids["centroid_lon"]).to_numpy(dtype=np.float64)
        env = self._envelope(
            membership_df[anchor_id].to_numpy(),
            lat,
            lon,
            snapshot_date=snapshot_date,
            source_forcing=source_forcing,
            is_hex=hex_df is not None,
        )
        return pd.DataFrame(
            {
                **env,
                "polygon_kind": membership_df["polygon_kind"].to_numpy(),
                "polygon_id": membership_df["polygon_id"].to_numpy(),
                "overlay_mode": membership_df["overlay_mode"].to_numpy(),
            }
        )

    def _wrap_distance(
        self, dist_df, *, kind, snapshot_date, source_forcing, hex_df, grid_df,
    ):
        if dist_df.empty:
            return self._empty_table([f"distance_to_{kind}_m"])
        anchor = hex_df if hex_df is not None else grid_df
        anchor_id = "h3_index_res9" if hex_df is not None else "grid_cell_id"
        centroids = anchor.set_index(anchor_id)[["centroid_lat", "centroid_lon"]]
        lat = dist_df[anchor_id].map(centroids["centroid_lat"]).to_numpy(dtype=np.float64)
        lon = dist_df[anchor_id].map(centroids["centroid_lon"]).to_numpy(dtype=np.float64)
        env = self._envelope(
            dist_df[anchor_id].to_numpy(),
            lat,
            lon,
            snapshot_date=snapshot_date,
            source_forcing=source_forcing,
            is_hex=hex_df is not None,
        )
        return pd.DataFrame(
            {
                **env,
                f"distance_to_{kind}_m": dist_df[f"distance_to_{kind}_m"].to_numpy(),
            }
        )

    def _table_quality_summary(self, grid_df, hex_df, snapshot_date, source_forcing):
        n_invalid = 0
        if hex_df is not None and "geometry" in hex_df.columns:
            try:
                from hazard_platform.foundation.spatial.geometry import is_valid

                n_invalid = int(sum(not is_valid(g) for g in hex_df["geometry"]))
            except Exception:  # pragma: no cover - defensive
                n_invalid = 0
        env = self._envelope(
            np.array(["DOMAIN_SUMMARY"]),
            np.array([float(grid_df["centroid_lat"].mean())]),
            np.array([float(grid_df["centroid_lon"].mean())]),
            snapshot_date=snapshot_date,
            source_forcing=source_forcing,
            is_hex=False,
        )
        return pd.DataFrame(
            {
                **env,
                "invalid_geometry_count": np.array([n_invalid], dtype=np.int64),
                "repair_method": np.array(["shapely.make_valid"], dtype=object),
                "source_geometry": np.array([None], dtype=object),
            }
        )

    def _empty_table(self, value_cols: list[str]) -> pd.DataFrame:
        env = self._envelope(
            np.array([], dtype=object),
            np.array([], dtype=np.float64),
            np.array([], dtype=np.float64),
            snapshot_date=pd.Timestamp.now("UTC"),
            source_forcing="empty",
            is_hex=False,
        )
        cols = {**env}
        for c in value_cols:
            cols[c] = np.array([], dtype=object)
        return pd.DataFrame(cols)
