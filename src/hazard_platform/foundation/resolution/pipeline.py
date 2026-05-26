"""Pipeline for the Multi-Scale Resolution framework (Level 1C).

Phase 5c (2026-05-26): produces the 4 ``foundation.resolution_*`` tables for a
domain:

- ``resolution_registry`` — the source catalog (one row per registered source).
- ``grid_hex_resolution_crosswalk`` — coarse-grid -> fine-hex apportionment
  weights (sum to 1.0 per source cell).
- ``resolution_downscaling_quality_summary`` — per (variable, method) RMSE /
  bias of the downscaled hex field vs its source-cell value.
- ``resolution_aggregation_quality_summary`` — per (variable, agg_method)
  hex count and within-group heterogeneity (``max_residual``).

Pure pandas, mirroring :class:`SpatialFrameworkPipeline`. Inputs that aren't
supplied produce empty tables with the right column set. Downscaling /
aggregation diagnostics are only computed when their inputs are passed.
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
from hazard_platform.foundation.resolution import conservation as fr_conservation
from hazard_platform.foundation.resolution import crosswalks as fr_crosswalks
from hazard_platform.foundation.resolution import downscaling as fr_downscaling
from hazard_platform.foundation.resolution import upscaling as fr_upscaling
from hazard_platform.foundation.resolution import validation as fr_validation
from hazard_platform.foundation.resolution.config import ResolutionFrameworkConfig
from hazard_platform.foundation.resolution.registry import ResolutionRegistry

logger = logging.getLogger(__name__)


class ResolutionFrameworkPipeline(FoundationEnginePipeline):
    """Produce the 4 ``foundation.resolution_*`` tables from a domain spec."""

    name = "resolution"
    model_version = "0.1.0"

    def __init__(self, config: ResolutionFrameworkConfig | None = None) -> None:
        self.config = config or ResolutionFrameworkConfig()
        self.registry = ResolutionRegistry(self.config.sources)
        self.run_id = str(uuid.uuid4())

    # ------------------------------------------------------------------ run

    def run(
        self,
        grid_df: pd.DataFrame,
        *,
        hex_df: pd.DataFrame | None = None,
        source_met_df: pd.DataFrame | None = None,
        downscale_vars: list[tuple[str, str]] | None = None,
        aggregation_inputs: pd.DataFrame | None = None,
        aggregate_vars: list[tuple[str, str]] | None = None,
        snapshot_date: pd.Timestamp | None = None,
        source_forcing: str = "silver",
    ) -> dict[str, pd.DataFrame]:
        """Run the resolution framework pipeline.

        Args:
            grid_df: Canonical coarse grid (``grid_cell_id`` + centroids).
            hex_df: Canonical fine hex frame; required for the crosswalk.
            source_met_df: Coarse per-cell met frame for the downscaling
                diagnostic (``grid_cell_id`` + centroids + the variables).
            downscale_vars: ``[(variable, method), ...]`` to downscale + score.
            aggregation_inputs: Hex frame with a ``polygon_id`` grouping column
                + the variables for the aggregation diagnostic.
            aggregate_vars: ``[(variable, agg_method), ...]`` to aggregate + score.
        """
        if snapshot_date is None:
            snapshot_date = pd.Timestamp.now("UTC").normalize()
        snapshot_date = pd.to_datetime(snapshot_date)
        grid_centroid = (
            float(grid_df["centroid_lat"].mean()),
            float(grid_df["centroid_lon"].mean()),
        )

        outputs: dict[str, pd.DataFrame] = {}
        outputs["resolution_registry"] = self._table_registry(
            snapshot_date, source_forcing, grid_centroid,
        )

        if hex_df is not None:
            outputs["grid_hex_resolution_crosswalk"] = self._table_crosswalk(
                grid_df, hex_df, snapshot_date, source_forcing,
            )

        outputs["resolution_downscaling_quality_summary"] = self._table_downscaling_quality(
            source_met_df, hex_df, downscale_vars, snapshot_date, source_forcing, grid_centroid,
        )
        outputs["resolution_aggregation_quality_summary"] = self._table_aggregation_quality(
            aggregation_inputs, aggregate_vars, snapshot_date, source_forcing, grid_centroid,
        )

        logger.info(
            "Resolution pipeline produced %d tables (run_id=%s)", len(outputs), self.run_id,
        )
        return outputs

    # ------------------------------------------------------------------ helpers

    def _envelope(
        self,
        cell_ids: np.ndarray,
        hex_ids: np.ndarray,
        lat: np.ndarray,
        lon: np.ndarray,
        *,
        snapshot_date: pd.Timestamp,
        source_forcing: str,
    ) -> dict[str, object]:
        n = len(cell_ids)
        meta = canonical_metadata_columns(
            n_rows=n,
            run_id=self.run_id,
            model_version=self.model_version,
            config_version=self.config.framework_version,
            source_forcing=source_forcing,
        )
        return {
            "grid_cell_id": cell_ids,
            "hex_id": hex_ids,
            "geometry": np.array([None] * n, dtype=object),
            "centroid_lat": lat,
            "centroid_lon": lon,
            "date": np.full(n, snapshot_date.date()),
            **meta,
        }

    def _table_registry(self, snapshot_date, source_forcing, grid_centroid):
        descs = self.registry.descriptors()
        n = len(descs)
        env = self._envelope(
            np.array([f"SOURCE:{d.source_name}" for d in descs], dtype=object),
            np.array([""] * n, dtype=object),
            np.full(n, grid_centroid[0]),
            np.full(n, grid_centroid[1]),
            snapshot_date=snapshot_date,
            source_forcing=source_forcing,
        )
        return pd.DataFrame(
            {
                **env,
                "source_name": [d.source_name for d in descs],
                "native_resolution_m": [d.native_resolution_m for d in descs],
                "temporal_cadence": [d.temporal_cadence for d in descs],
                "source_crs": [d.source_crs for d in descs],
                "resampling_method": [d.resampling_method for d in descs],
                "conservation_rule": [d.conservation_rule for d in descs],
            }
        )

    def _table_crosswalk(self, grid_df, hex_df, snapshot_date, source_forcing):
        xwalk = fr_crosswalks.build_resolution_crosswalk(grid_df, hex_df)
        fr_validation.validate_crosswalk(xwalk)
        if xwalk.empty:
            return self._empty_table(
                ["source_grid_cell_id", "target_hex_id", "area_weight"]
            )
        centroids = hex_df.set_index("h3_index_res9")[["centroid_lat", "centroid_lon"]]
        lat = xwalk["target_hex_id"].map(centroids["centroid_lat"]).to_numpy(dtype=np.float64)
        lon = xwalk["target_hex_id"].map(centroids["centroid_lon"]).to_numpy(dtype=np.float64)
        env = self._envelope(
            np.array([""] * len(xwalk), dtype=object),
            xwalk["target_hex_id"].to_numpy(),
            lat,
            lon,
            snapshot_date=snapshot_date,
            source_forcing=source_forcing,
        )
        return pd.DataFrame(
            {
                **env,
                "source_grid_cell_id": xwalk["source_grid_cell_id"].to_numpy(),
                "target_hex_id": xwalk["target_hex_id"].to_numpy(),
                "area_weight": xwalk["area_weight"].to_numpy(dtype=np.float64),
            }
        )

    def _table_downscaling_quality(
        self, source_met_df, hex_df, downscale_vars, snapshot_date, source_forcing, grid_centroid,
    ):
        cols = ["variable", "downscale_method", "rmse", "bias"]
        if source_met_df is None or hex_df is None or not downscale_vars:
            return self._empty_table(cols)

        rows = []
        for variable, method in downscale_vars:
            ds = fr_downscaling.downscale_to_hex(
                source_met_df,
                source_resolution_m=float(self.config.canonical_met_resolution_m),
                target_hex_df=hex_df,
                variable=variable,
                method=method,
            )
            if ds.empty:
                rmse = bias = float("nan")
            else:
                diff = ds[variable].to_numpy(dtype=np.float64) - ds["source_value"].to_numpy(
                    dtype=np.float64
                )
                rmse = float(np.sqrt(np.nanmean(diff**2)))
                bias = float(np.nanmean(diff))
            rows.append({"variable": variable, "downscale_method": method,
                         "rmse": rmse, "bias": bias})

        return self._wrap_summary(rows, cols, snapshot_date, source_forcing, grid_centroid)

    def _table_aggregation_quality(
        self, aggregation_inputs, aggregate_vars, snapshot_date, source_forcing, grid_centroid,
    ):
        cols = ["variable", "agg_method", "source_count", "max_residual"]
        if aggregation_inputs is None or not aggregate_vars:
            return self._empty_table(cols)

        rows = []
        for variable, agg_method in aggregate_vars:
            agg = fr_upscaling.aggregate_to_polygon(
                aggregation_inputs, variable=variable, agg_method=agg_method,
            )
            source_count = int(agg["source_count"].sum()) if len(agg) else 0
            # Within-group heterogeneity collapsed by the aggregation: the
            # largest per-group (max - min) span across groups.
            if len(aggregation_inputs):
                spans = aggregation_inputs.groupby("polygon_id")[variable].agg(
                    lambda s: float(s.max() - s.min())
                )
                max_residual = float(spans.max()) if len(spans) else 0.0
            else:
                max_residual = 0.0
            rows.append({"variable": variable, "agg_method": agg_method,
                         "source_count": source_count, "max_residual": max_residual})

        return self._wrap_summary(rows, cols, snapshot_date, source_forcing, grid_centroid)

    def _wrap_summary(self, rows, value_cols, snapshot_date, source_forcing, grid_centroid):
        if not rows:
            return self._empty_table(value_cols)
        n = len(rows)
        env = self._envelope(
            np.array(["DOMAIN_SUMMARY"] * n, dtype=object),
            np.array([""] * n, dtype=object),
            np.full(n, grid_centroid[0]),
            np.full(n, grid_centroid[1]),
            snapshot_date=snapshot_date,
            source_forcing=source_forcing,
        )
        frame = pd.DataFrame(rows)
        return pd.DataFrame({**env, **{c: frame[c].to_numpy() for c in value_cols}})

    def _empty_table(self, value_cols: list[str]) -> pd.DataFrame:
        env = self._envelope(
            np.array([], dtype=object),
            np.array([], dtype=object),
            np.array([], dtype=np.float64),
            np.array([], dtype=np.float64),
            snapshot_date=pd.Timestamp.now("UTC"),
            source_forcing="empty",
        )
        cols = {**env}
        for c in value_cols:
            cols[c] = np.array([], dtype=object)
        return pd.DataFrame(cols)

    # Expose the conservation check so jobs/tests can assert mass conservation
    # of a nearest-method downscale without re-importing the module.
    validate_mass_conservation = staticmethod(fr_conservation.validate_mass_conservation)
