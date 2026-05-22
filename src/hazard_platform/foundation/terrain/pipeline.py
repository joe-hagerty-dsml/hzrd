"""Pipeline for the Terrain Exposure and Shelter foundation engine.

Consumes silver-layer terrain, landcover, and coast DataFrames plus an
optional externally-sourced flow-accumulation table, and returns a dict of
pandas DataFrames keyed by short foundation table name (e.g.,
``"grid_static_terrain_elevation"``). The caller is responsible for
publishing each DataFrame as a Delta table under
``foundation.<table_name>``.

The pipeline is pure pandas/numpy — no Spark dependency.
"""

from __future__ import annotations

import logging
import uuid

import numpy as np
import pandas as pd

from hazard_platform.foundation._base import (
    FoundationEnginePipeline,
    canonical_metadata_columns,
)
from hazard_platform.foundation.terrain import kernels
from hazard_platform.foundation.terrain.config import TerrainFoundationConfig

logger = logging.getLogger(__name__)

_SPATIAL_COLS = (
    "h3_index_res9",
    "grid_cell_id",
    "h3_res7",
    "h3_res8",
    "centroid_lat",
    "centroid_lon",
)


class TerrainFoundationPipeline(FoundationEnginePipeline):
    """Produce the 13 ``foundation.grid_static_*`` terrain tables from silver inputs."""

    name = "terrain"
    model_version = "0.1.0"

    def __init__(self, config: TerrainFoundationConfig | None = None) -> None:
        self.config = config or TerrainFoundationConfig()
        self.run_id = str(uuid.uuid4())

    def run(
        self,
        terrain_df: pd.DataFrame,
        landcover_df: pd.DataFrame,
        coast_df: pd.DataFrame | None = None,
        *,
        coast_geometry_gdf=None,
        flow_accumulation: pd.DataFrame | None = None,
        source_forcing: str = "silver",
    ) -> dict[str, pd.DataFrame]:
        """Run the terrain foundation engine.

        Args:
            terrain_df: ``silver.terrain`` frame with elevation / slope / aspect
                and canonical spatial columns.
            landcover_df: ``silver.landcover`` frame with ``nlcd_class``.
            coast_df: ``silver.coast`` frame with ``distance_to_coast_km``.
                Required unless ``coast_geometry_gdf`` is supplied.
            coast_geometry_gdf: Optional raw coast geometry as a
                ``geopandas.GeoDataFrame``. When supplied, distance-to-coast
                is computed via
                :func:`hazard_platform.foundation.spatial.distance_to_features`
                rather than read from ``coast_df``. This is the path the spec
                prescribes; ``coast_df`` is kept for backward compatibility.
            flow_accumulation: Optional frame with ``h3_index_res9`` +
                ``flow_accumulation`` to drive TWI. When absent, a flat default
                from config is used.
            source_forcing: Provenance label for the row metadata.

        Returns:
            Dict mapping short table name (e.g. ``"grid_static_terrain_elevation"``)
            to a pandas DataFrame conforming to the matching foundation StructType.
        """
        logger.info("Terrain foundation pipeline start (run_id=%s)", self.run_id)
        if coast_geometry_gdf is not None:
            coast_df = self._coast_df_from_geometry(terrain_df, coast_geometry_gdf)
        if coast_df is None:
            raise ValueError(
                "TerrainFoundationPipeline.run requires either coast_df or "
                "coast_geometry_gdf"
            )
        joined = self._join_silver_inputs(terrain_df, landcover_df, coast_df)
        joined = self._attach_flow_accumulation(joined, flow_accumulation)
        n = len(joined)
        if n == 0:
            logger.warning("Terrain pipeline: no rows after joining inputs")
            return {}

        cfg = self.config

        slope = joined["slope_deg"].to_numpy(dtype=np.float64)
        aspect = joined["aspect_deg"].to_numpy(dtype=np.float64)
        elevation = joined["elevation_m"].to_numpy(dtype=np.float64)
        nlcd = joined["nlcd_class"].to_numpy()
        dist_coast = joined["distance_to_coast_km"].to_numpy(dtype=np.float64)
        lat = joined["centroid_lat"].to_numpy(dtype=np.float64)
        lon = joined["centroid_lon"].to_numpy(dtype=np.float64)
        flow_accum = joined["_flow_accumulation"].to_numpy(dtype=np.float64)

        coastal_exp = kernels.coastal_exposure(dist_coast, cfg.coastal_decay_lambda_km_inv)
        z0 = kernels.roughness_length(nlcd, cfg.roughness_by_nlcd, cfg.roughness_default)
        wind_exp = kernels.wind_exposure(
            slope,
            aspect,
            nlcd,
            coastal_exp,
            nlcd_cover_exposure=cfg.wind_exposure_by_nlcd,
            default_cover_exposure=cfg.wind_exposure_default,
            prevailing_wind_direction_deg=cfg.prevailing_wind_direction_deg,
            w_slope=cfg.wind_exposure_weight_slope,
            w_aspect=cfg.wind_exposure_weight_aspect,
            w_cover=cfg.wind_exposure_weight_cover,
            w_coastal=cfg.wind_exposure_weight_coastal,
        )
        wind_shel = kernels.wind_shelter(wind_exp)
        solar_exp = kernels.solar_exposure(slope, aspect, lat)
        twi = kernels.topographic_wetness_index(flow_accum, slope, cfg.twi_epsilon)
        relief = kernels.relief_position(
            elevation, float(elevation.mean()), cfg.relief_position_range_m,
        )
        land_water = kernels.land_water_class_from_nlcd(nlcd)
        open_water = kernels.open_water_fraction_from_nlcd(nlcd)

        # Build canonical spatial + temporal + metadata envelope once.
        dates = pd.to_datetime(joined["valid_from"]).dt.date.to_numpy()
        spatial = {
            "grid_cell_id": joined["grid_cell_id"].to_numpy(),
            "hex_id": joined["h3_index_res9"].to_numpy(),
            "geometry": np.array([None] * n, dtype=object),
            "centroid_lat": lat,
            "centroid_lon": lon,
        }
        meta = canonical_metadata_columns(
            n_rows=n,
            run_id=self.run_id,
            model_version=self.model_version,
            config_version=cfg.config_version,
            source_forcing=source_forcing,
        )

        def _assemble(value_cols: dict[str, np.ndarray]) -> pd.DataFrame:
            return pd.DataFrame(
                {**spatial, "date": dates, **value_cols, **meta}
            )

        outputs: dict[str, pd.DataFrame] = {
            "grid_static_terrain_elevation": _assemble({"elevation_m": elevation}),
            "grid_static_terrain_slope": _assemble({"slope_deg": slope}),
            "grid_static_terrain_aspect": _assemble({"aspect_deg": aspect}),
            "grid_static_flow_accumulation": _assemble({"flow_accumulation": flow_accum}),
            "grid_static_topographic_wetness_index": _assemble({"twi": twi}),
            "grid_static_relief_position": _assemble({"relief_position": relief}),
            "grid_static_wind_exposure": _assemble({"wind_exposure": wind_exp}),
            "grid_static_wind_shelter": _assemble({"wind_shelter": wind_shel}),
            "grid_static_solar_exposure": _assemble({"solar_exposure": solar_exp}),
            "grid_static_roughness_length": _assemble({"z0_m": z0}),
            "grid_static_land_water_class": _assemble({"land_water_class": land_water}),
            "grid_static_coastal_exposure": _assemble(
                {
                    "coastal_exposure": coastal_exp,
                    "distance_to_coast_km": dist_coast,
                }
            ),
            "grid_static_open_water_adjacency": _assemble({"open_water_fraction": open_water}),
        }
        logger.info("Terrain foundation pipeline done: %d tables, %d rows each", len(outputs), n)
        return outputs

    # ------------------------------------------------------------------ helpers

    def _join_silver_inputs(
        self,
        terrain_df: pd.DataFrame,
        landcover_df: pd.DataFrame,
        coast_df: pd.DataFrame,
    ) -> pd.DataFrame:
        """Inner-join silver inputs on ``h3_index_res9``.

        Canonical spatial columns come from the terrain frame; landcover and
        coast frames contribute only their value columns.
        """
        terrain_cols = [
            *_SPATIAL_COLS,
            "elevation_m",
            "slope_deg",
            "aspect_deg",
            "valid_from",
        ]
        missing = [c for c in terrain_cols if c not in terrain_df.columns]
        if missing:
            raise KeyError(f"terrain_df missing required columns: {missing}")
        t = terrain_df[terrain_cols]
        lc = landcover_df[["h3_index_res9", "nlcd_class"]]
        co = coast_df[["h3_index_res9", "distance_to_coast_km"]]
        return (
            t.merge(lc, on="h3_index_res9", how="inner")
            .merge(co, on="h3_index_res9", how="inner")
            .reset_index(drop=True)
        )

    def _coast_df_from_geometry(self, terrain_df: pd.DataFrame, coast_gdf) -> pd.DataFrame:
        """Compute ``distance_to_coast_km`` from raw coast geometry.

        Delegates the distance transform to
        :func:`hazard_platform.foundation.spatial.distance.distance_to_features`
        and converts metres to kilometres so the rest of the terrain pipeline
        stays on its existing API.
        """
        from hazard_platform.foundation.spatial.distance import distance_to_features

        cells = terrain_df[["h3_index_res9", "centroid_lat", "centroid_lon"]].drop_duplicates(
            "h3_index_res9"
        )
        d = distance_to_features(cells, coast_gdf, feature_kind="coast")
        d["distance_to_coast_km"] = d["distance_to_coast_m"] / 1000.0
        return d[["h3_index_res9", "distance_to_coast_km"]]

    def _attach_flow_accumulation(
        self,
        joined: pd.DataFrame,
        flow_accumulation: pd.DataFrame | None,
    ) -> pd.DataFrame:
        """Populate the ``_flow_accumulation`` column from FA input or default."""
        default = self.config.twi_default_flow_accumulation
        if flow_accumulation is None or len(flow_accumulation) == 0:
            result = joined.copy()
            result["_flow_accumulation"] = default
            return result
        fa = flow_accumulation[["h3_index_res9", "flow_accumulation"]]
        merged = joined.merge(fa, on="h3_index_res9", how="left")
        merged["_flow_accumulation"] = merged["flow_accumulation"].fillna(default)
        return merged.drop(columns="flow_accumulation")
