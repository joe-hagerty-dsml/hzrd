"""Pipeline for the Observation / Remote Sensing Fusion framework (Level 1D).

Phase 5d (2026-05-26): produces the 4 ``foundation.remote_sensing_*`` tables:

- ``remote_sensing_source_registry`` — the sensor/product catalog.
- ``remote_sensing_observation_summary`` — per-source observations after QA
  masking + temporal/spatial gap-fill, with flags + confidence.
- ``remote_sensing_quality_summary`` — per (sensor, product) pass / missing
  fraction measured right after masking.
- ``remote_sensing_fusion_log`` — per variable, the fusion method, the
  contributing sensors, and their normalized blend weights.

Pure pandas, mirroring :class:`ResolutionFrameworkPipeline`. With no
``observations`` frame, only the registry is populated; the other three return
empty (correctly-typed) tables.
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
from hazard_platform.foundation.remote_sensing import compositing as rs_compositing
from hazard_platform.foundation.remote_sensing import fusion as rs_fusion
from hazard_platform.foundation.remote_sensing import gap_fill as rs_gap_fill
from hazard_platform.foundation.remote_sensing import qa_masks as rs_qa_masks
from hazard_platform.foundation.remote_sensing import validation as rs_validation
from hazard_platform.foundation.remote_sensing.config import RemoteSensingFrameworkConfig
from hazard_platform.foundation.remote_sensing.sensors import SensorRegistry

logger = logging.getLogger(__name__)


class RemoteSensingFrameworkPipeline(FoundationEnginePipeline):
    """Produce the 4 ``foundation.remote_sensing_*`` tables from observations."""

    name = "remote_sensing"
    model_version = "0.1.0"

    def __init__(self, config: RemoteSensingFrameworkConfig | None = None) -> None:
        self.config = config or RemoteSensingFrameworkConfig()
        self.registry = SensorRegistry(self.config.products)
        self.run_id = str(uuid.uuid4())

    # ------------------------------------------------------------------ run

    def run(
        self,
        grid_df: pd.DataFrame,
        *,
        observations: pd.DataFrame | None = None,
        composite_window: str | None = None,
        gap_fill_spatial: bool = True,
        snapshot_date: pd.Timestamp | None = None,
        source_forcing: str = "silver",
    ) -> dict[str, pd.DataFrame]:
        """Run the remote sensing framework pipeline.

        Args:
            grid_df: Canonical grid/hex frame (for the domain centroid).
            observations: Long per-source observation frame (canonical schema).
            composite_window: If set (e.g. '8d'), composite per source before
                fusing; otherwise observations are used at native cadence.
            gap_fill_spatial: Run inverse-distance spatial gap-fill after the
                temporal fill.
            snapshot_date: Envelope date for the non-observation tables.
        """
        if snapshot_date is None:
            snapshot_date = pd.Timestamp.now("UTC").normalize()
        snapshot_date = pd.to_datetime(snapshot_date)
        grid_centroid = (
            float(grid_df["centroid_lat"].mean()),
            float(grid_df["centroid_lon"].mean()),
        )

        outputs: dict[str, pd.DataFrame] = {}
        outputs["remote_sensing_source_registry"] = self._table_registry(
            snapshot_date, source_forcing, grid_centroid,
        )

        if observations is None or len(observations) == 0:
            outputs["remote_sensing_observation_summary"] = self._empty_table(
                _OBSERVATION_VALUE_COLS
            )
            outputs["remote_sensing_quality_summary"] = self._empty_table(
                _QUALITY_VALUE_COLS
            )
            outputs["remote_sensing_fusion_log"] = self._empty_table(_FUSION_VALUE_COLS)
            logger.info("Remote sensing pipeline produced %d tables (no obs)", len(outputs))
            return outputs

        rs_validation.validate_observation_frame(observations)
        masked = rs_qa_masks.apply_qa_masks(observations, masks=self.config.active_masks)

        outputs["remote_sensing_quality_summary"] = self._table_quality_summary(
            masked, snapshot_date, source_forcing, grid_centroid,
        )

        processed = masked
        if composite_window:
            # Composite per source so each sensor keeps its own row identity.
            processed = self._composite_per_source(processed, composite_window)
        processed = rs_gap_fill.fill_temporal_gaps(
            processed, method=self.config.default_gap_fill_method,
        )
        if gap_fill_spatial:
            processed = rs_gap_fill.fill_spatial_gaps(processed)

        outputs["remote_sensing_observation_summary"] = self._table_observation_summary(
            processed, source_forcing,
        )
        _, fusion_log = rs_fusion.fuse_observations(processed)
        outputs["remote_sensing_fusion_log"] = self._table_fusion_log(
            fusion_log, snapshot_date, source_forcing, grid_centroid,
        )

        logger.info(
            "Remote sensing pipeline produced %d tables (run_id=%s)", len(outputs), self.run_id,
        )
        return outputs

    # ------------------------------------------------------------------ helpers

    def _composite_per_source(self, df: pd.DataFrame, window: str) -> pd.DataFrame:
        """Composite each sensor/product stream to ``window``, keeping metadata."""
        frames = []
        keep = ["h3_index_res9", "centroid_lat", "centroid_lon", "source_sensor",
                "source_product", "variable", "observation_confidence"]
        for _, group in df.groupby(["source_sensor", "source_product"]):
            comp = rs_compositing.composite_window(
                group, window=window, method="mean",
                group_cols=("h3_index_res9", "variable"),
            )
            comp = comp.rename(columns={"window_start": "date"})
            meta = (
                group[keep]
                .drop_duplicates(["h3_index_res9", "variable"])
                .set_index(["h3_index_res9", "variable"])
            )
            comp = comp.join(
                meta[["centroid_lat", "centroid_lon", "source_sensor",
                      "source_product", "observation_confidence"]],
                on=["h3_index_res9", "variable"],
            )
            frames.append(comp)
        return pd.concat(frames, ignore_index=True)

    def _envelope(
        self,
        cell_ids: np.ndarray,
        hex_ids: np.ndarray,
        lat: np.ndarray,
        lon: np.ndarray,
        dates: np.ndarray,
        *,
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
            "date": dates,
            **meta,
        }

    def _table_registry(self, snapshot_date, source_forcing, grid_centroid):
        descs = self.registry.descriptors()
        n = len(descs)
        cell_ids = [f"SENSOR:{d.source_sensor}:{d.source_product}" for d in descs]
        env = self._envelope(
            np.array(cell_ids, dtype=object),
            np.array([""] * n, dtype=object),
            np.full(n, grid_centroid[0]),
            np.full(n, grid_centroid[1]),
            np.full(n, snapshot_date.date()),
            source_forcing=source_forcing,
        )
        return pd.DataFrame(
            {
                **env,
                "source_sensor": [d.source_sensor for d in descs],
                "source_product": [d.source_product for d in descs],
                "native_resolution_m": [d.native_resolution_m for d in descs],
                "temporal_cadence": [d.temporal_cadence for d in descs],
            }
        )

    def _table_quality_summary(self, masked, snapshot_date, source_forcing, grid_centroid):
        rows = []
        for (sensor, product), group in masked.groupby(["source_sensor", "source_product"]):
            total = len(group)
            missing = int(group["observation_value"].isna().sum())
            has_quality = (
                "retrieval_quality" in group.columns
                and not group["retrieval_quality"].isna().all()
            )
            quality = group["retrieval_quality"].mode().iloc[0] if has_quality else "good"
            rows.append(
                {
                    "source_sensor": sensor,
                    "source_product": product,
                    "retrieval_quality": quality,
                    "pass_fraction": (total - missing) / total if total else float("nan"),
                    "missing_fraction": missing / total if total else float("nan"),
                }
            )
        return self._wrap_summary(
            rows, _QUALITY_VALUE_COLS, snapshot_date, source_forcing, grid_centroid,
        )

    def _table_observation_summary(self, processed, source_forcing):
        df = processed.copy()
        n = len(df)
        if n == 0:
            return self._empty_table(_OBSERVATION_VALUE_COLS)
        dates = pd.to_datetime(df["date"])
        obs_time = (
            pd.to_datetime(df["observation_time"]) if "observation_time" in df.columns else dates
        )
        env = self._envelope(
            np.array([""] * n, dtype=object),
            df["h3_index_res9"].to_numpy(),
            df["centroid_lat"].to_numpy(dtype=np.float64),
            df["centroid_lon"].to_numpy(dtype=np.float64),
            dates.dt.date.to_numpy(),
            source_forcing=source_forcing,
        )

        def _flag(name: str) -> np.ndarray:
            series = df.get(name, pd.Series(0, index=df.index))
            return series.to_numpy(dtype=np.int64)

        retrieval = (
            df["retrieval_quality"].to_numpy()
            if "retrieval_quality" in df.columns
            else np.array(["good"] * n, dtype=object)
        )
        return pd.DataFrame(
            {
                **env,
                "source_sensor": df["source_sensor"].to_numpy(),
                "source_product": df["source_product"].to_numpy(),
                "variable": df["variable"].to_numpy(),
                "observation_value": df["observation_value"].to_numpy(dtype=np.float64),
                "observation_time": obs_time.to_numpy(),
                "retrieval_quality": retrieval,
                "cloud_flag": _flag("cloud_flag"),
                "snow_flag": _flag("snow_flag"),
                "water_flag": _flag("water_flag"),
                "interpolation_flag": _flag("interpolation_flag"),
                "observation_confidence": df["observation_confidence"].to_numpy(dtype=np.float64),
            }
        )

    def _table_fusion_log(self, fusion_log, snapshot_date, source_forcing, grid_centroid):
        rows = fusion_log.to_dict("records") if len(fusion_log) else []
        return self._wrap_summary(
            rows, _FUSION_VALUE_COLS, snapshot_date, source_forcing, grid_centroid,
        )

    def _wrap_summary(self, rows, value_cols, snapshot_date, source_forcing, grid_centroid):
        if not rows:
            return self._empty_table(value_cols)
        n = len(rows)
        env = self._envelope(
            np.array(["DOMAIN_SUMMARY"] * n, dtype=object),
            np.array([""] * n, dtype=object),
            np.full(n, grid_centroid[0]),
            np.full(n, grid_centroid[1]),
            np.full(n, snapshot_date.date()),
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
            np.array([], dtype=object),
            source_forcing="empty",
        )
        cols = {**env}
        for c in value_cols:
            cols[c] = np.array([], dtype=object)
        return pd.DataFrame(cols)


_OBSERVATION_VALUE_COLS = [
    "source_sensor", "source_product", "variable", "observation_value",
    "observation_time", "retrieval_quality", "cloud_flag", "snow_flag",
    "water_flag", "interpolation_flag", "observation_confidence",
]
_QUALITY_VALUE_COLS = [
    "source_sensor", "source_product", "retrieval_quality",
    "pass_fraction", "missing_fraction",
]
_FUSION_VALUE_COLS = ["variable", "fusion_method", "source_sensors", "blend_weights"]
