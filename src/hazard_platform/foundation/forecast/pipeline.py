"""Pipeline for the Forecast Translation foundation engine.

Consumes a long-format ``forecast_data`` DataFrame keyed by
``(h3_index_res9, forecast_issue_time, forecast_valid_time, ensemble_member,
variable)`` and produces 7 foundation tables:

- ``foundation.forecast_forcing_short_term``  — rows with horizon <= short_term_max_hours
- ``foundation.forecast_forcing_medium_term`` — rows with short < horizon <= medium
- ``foundation.forecast_forcing_long_term``   — rows with horizon > medium_term_max_hours
- ``foundation.forecast_horizon_index``       — one row per (issue_time, bucket)
- ``foundation.forecast_state_initialization``— one row per (cell, variable)
- ``foundation.forecast_ensemble_metadata``   — one row per (ensemble_system, init_cycle)
- ``foundation.forecast_quality_summary``     — one row per qc_group

Pure pandas/numpy. Spark orchestration lives in
``jobs/run_foundation_forecast_translation.py``.
"""

from __future__ import annotations

import logging
import uuid

import numpy as np
import pandas as pd

from hazard_platform.foundation._base import (
    CANONICAL_MODE_HISTORICAL,
    CANONICAL_MODE_LONG_TERM,
    CANONICAL_MODE_MEDIUM_TERM,
    CANONICAL_MODE_SHORT_TERM,
    FoundationEnginePipeline,
    canonical_metadata_columns,
)
from hazard_platform.foundation.forecast import kernels
from hazard_platform.foundation.forecast.config import ForecastFoundationConfig

logger = logging.getLogger(__name__)

_SPATIAL_COLS = (
    "h3_index_res9",
    "grid_cell_id",
    "h3_res7",
    "h3_res8",
    "centroid_lat",
    "centroid_lon",
)
_FORECAST_REQUIRED = (
    *_SPATIAL_COLS,
    "forecast_issue_time",
    "forecast_valid_time",
    "variable",
    "value",
)

# Map kernel bucket label to the canonical mode constant.
_BUCKET_TO_MODE = {
    kernels.HORIZON_SHORT_TERM: CANONICAL_MODE_SHORT_TERM,
    kernels.HORIZON_MEDIUM_TERM: CANONICAL_MODE_MEDIUM_TERM,
    kernels.HORIZON_LONG_TERM: CANONICAL_MODE_LONG_TERM,
    kernels.HORIZON_HISTORICAL: CANONICAL_MODE_HISTORICAL,
}

# Bucket labels that map to per-bucket forcing tables.
_FORCING_BUCKETS = (
    kernels.HORIZON_SHORT_TERM,
    kernels.HORIZON_MEDIUM_TERM,
    kernels.HORIZON_LONG_TERM,
)


class ForecastFoundationPipeline(FoundationEnginePipeline):
    """Forecast translation engine."""

    name = "forecast"
    model_version = "0.1.0"

    def __init__(self, config: ForecastFoundationConfig | None = None) -> None:
        self.config = config or ForecastFoundationConfig()
        self.run_id = str(uuid.uuid4())

    def run(
        self,
        forecast_data: pd.DataFrame,
        *,
        historical_state: pd.DataFrame | None = None,
        source_forcing: str = "ensemble",
    ) -> dict[str, pd.DataFrame]:
        """Run the forecast translation engine.

        Args:
            forecast_data: Long-format frame with spatial keys, the forecast
                temporal triple (issue/valid/horizon), and a ``variable``/
                ``value`` pair. Optional columns: ``ensemble_member``,
                ``scenario_type``, ``ensemble_system``, ``init_cycle``,
                ``quality_flag``, ``qc_group``, ``forecast_horizon_hours``.
            historical_state: Optional frame providing the most recent
                analyzed state per ``(h3_index_res9, variable)``. Columns:
                ``h3_index_res9, variable, date, value``.
            source_forcing: Provenance label written into row metadata.
        """
        logger.info("Forecast foundation pipeline start (run_id=%s)", self.run_id)
        self._validate_inputs(forecast_data)
        if len(forecast_data) == 0:
            logger.warning("Forecast pipeline: no forecast rows")
            return {}

        cfg = self.config
        df = forecast_data.copy()
        df["forecast_issue_time"] = pd.to_datetime(df["forecast_issue_time"])
        df["forecast_valid_time"] = pd.to_datetime(df["forecast_valid_time"])

        # Compute horizon hours when missing.
        if "forecast_horizon_hours" not in df.columns:
            df["forecast_horizon_hours"] = (
                df["forecast_valid_time"] - df["forecast_issue_time"]
            ).dt.total_seconds() / 3600.0

        df["forecast_horizon_hours"] = df["forecast_horizon_hours"].astype(np.float64)
        df["_bucket"] = kernels.horizon_bucket_from_hours(
            df["forecast_horizon_hours"].to_numpy(),
            short_term_max_hours=cfg.short_term_max_hours,
            medium_term_max_hours=cfg.medium_term_max_hours,
        )

        # Defaults for optional metadata fields.
        if "ensemble_member" not in df.columns:
            df["ensemble_member"] = np.nan
        if "scenario_type" not in df.columns:
            df["scenario_type"] = None
        if "quality_flag" not in df.columns:
            df["quality_flag"] = "ok"
        if "qc_group" not in df.columns:
            df["qc_group"] = cfg.default_qc_group
        if "ensemble_system" not in df.columns:
            df["ensemble_system"] = "unknown"
        if "init_cycle" not in df.columns:
            df["init_cycle"] = df["forecast_issue_time"].dt.strftime("%Y-%m-%dT%H:00")

        outputs: dict[str, pd.DataFrame] = {}
        for bucket in _FORCING_BUCKETS:
            outputs[f"forecast_forcing_{bucket}"] = self._build_forcing_table(
                df[df["_bucket"] == bucket], bucket, source_forcing,
            )

        outputs["forecast_horizon_index"] = self._build_horizon_index(df, source_forcing)
        outputs["forecast_state_initialization"] = self._build_state_initialization(
            df, historical_state, source_forcing,
        )
        outputs["forecast_ensemble_metadata"] = self._build_ensemble_metadata(
            df, source_forcing,
        )
        outputs["forecast_quality_summary"] = self._build_quality_summary(df, source_forcing)

        logger.info(
            "Forecast done: %s",
            ", ".join(f"{k}={len(v)}" for k, v in outputs.items()),
        )
        return outputs

    # ------------------------------------------------------------------ helpers

    @staticmethod
    def _validate_inputs(df: pd.DataFrame) -> None:
        missing = [c for c in _FORECAST_REQUIRED if c not in df.columns]
        if missing:
            raise KeyError(f"forecast_data missing required columns: {missing}")

    def _build_forcing_table(
        self,
        bucket_df: pd.DataFrame,
        bucket: str,
        source_forcing: str,
    ) -> pd.DataFrame:
        if bucket_df.empty:
            return pd.DataFrame()
        n = len(bucket_df)
        meta = canonical_metadata_columns(
            n_rows=n,
            run_id=self.run_id,
            model_version=self.model_version,
            config_version=self.config.config_version,
            source_forcing=source_forcing,
            mode=_BUCKET_TO_MODE[bucket],
        )
        # Per-row temporal/forecast columns override the canonical defaults.
        meta["forecast_issue_time"] = bucket_df["forecast_issue_time"].to_numpy()
        meta["forecast_valid_time"] = bucket_df["forecast_valid_time"].to_numpy()
        meta["forecast_horizon_hours"] = bucket_df["forecast_horizon_hours"].to_numpy()
        meta["scenario_type"] = bucket_df["scenario_type"].to_numpy()
        meta["ensemble_member"] = bucket_df["ensemble_member"].to_numpy()

        return pd.DataFrame(
            {
                "grid_cell_id": bucket_df["grid_cell_id"].to_numpy(),
                "hex_id": bucket_df["h3_index_res9"].to_numpy(),
                "geometry": [None] * n,
                "centroid_lat": bucket_df["centroid_lat"].to_numpy(),
                "centroid_lon": bucket_df["centroid_lon"].to_numpy(),
                "date": pd.to_datetime(bucket_df["forecast_valid_time"]).dt.date.to_numpy(),
                "variable": bucket_df["variable"].to_numpy(),
                "value": bucket_df["value"].to_numpy(),
                **meta,
            }
        )

    def _build_horizon_index(
        self,
        df: pd.DataFrame,
        source_forcing: str,
    ) -> pd.DataFrame:
        ranges = kernels.horizon_index_ranges(
            df["forecast_issue_time"].to_numpy(),
            df["forecast_valid_time"].to_numpy(),
            df["_bucket"].to_numpy(),
        )
        if not ranges:
            return pd.DataFrame()
        rows = []
        for (issue, bucket), (start, end) in ranges.items():
            rows.append(
                {
                    "issue_time": issue,
                    "bucket": bucket,
                    "horizon_start": start,
                    "horizon_end": end,
                }
            )
        rd = pd.DataFrame(rows)
        n = len(rd)
        meta = canonical_metadata_columns(
            n_rows=n,
            run_id=self.run_id,
            model_version=self.model_version,
            config_version=self.config.config_version,
            source_forcing=source_forcing,
            mode=CANONICAL_MODE_HISTORICAL,
        )
        meta["forecast_issue_time"] = rd["issue_time"].to_numpy()
        return pd.DataFrame(
            {
                "grid_cell_id": ["__all__"] * n,
                "hex_id": ["__all__"] * n,
                "geometry": [None] * n,
                "centroid_lat": np.full(n, np.nan),
                "centroid_lon": np.full(n, np.nan),
                "date": pd.to_datetime(rd["horizon_start"]).dt.date.to_numpy(),
                "horizon_bucket": rd["bucket"].to_numpy(),
                "horizon_start": rd["horizon_start"].to_numpy(),
                "horizon_end": rd["horizon_end"].to_numpy(),
                **meta,
            }
        )

    def _build_state_initialization(
        self,
        df: pd.DataFrame,
        historical_state: pd.DataFrame | None,
        source_forcing: str,
    ) -> pd.DataFrame:
        if historical_state is None or len(historical_state) == 0:
            return pd.DataFrame()
        # Earliest forecast issue per cell determines the init time.
        earliest_issue = (
            df.groupby(["h3_index_res9", "variable"])["forecast_issue_time"]
            .min()
            .reset_index()
        )
        spatial = (
            df[list(_SPATIAL_COLS)].drop_duplicates(subset="h3_index_res9").set_index("h3_index_res9")
        )

        records = []
        hist = historical_state.copy()
        hist["date"] = pd.to_datetime(hist["date"])
        for _, row in earliest_issue.iterrows():
            hex_id = row["h3_index_res9"]
            variable = row["variable"]
            issue_time = row["forecast_issue_time"]
            cell_hist = hist[
                (hist["h3_index_res9"] == hex_id) & (hist["variable"] == variable)
            ]
            if cell_hist.empty:
                init_value = float("nan")
                init_time = pd.NaT
                init_source = "missing_history"
            else:
                init_value, init_time_dt64 = kernels.state_initialize(
                    cell_hist["date"].to_numpy(),
                    cell_hist["value"].to_numpy(),
                    np.datetime64(issue_time),
                )
                init_time = pd.Timestamp(init_time_dt64) if not np.isnat(init_time_dt64) else pd.NaT
                init_source = "historical" if not np.isnan(init_value) else "missing_history"
            spatial_row = spatial.loc[hex_id]
            records.append(
                {
                    "grid_cell_id": spatial_row["grid_cell_id"],
                    "hex_id": hex_id,
                    "centroid_lat": spatial_row["centroid_lat"],
                    "centroid_lon": spatial_row["centroid_lon"],
                    "variable": variable,
                    "initial_value": init_value,
                    "init_source": init_source,
                    "init_time": init_time,
                    "issue_time": issue_time,
                }
            )

        if not records:
            return pd.DataFrame()
        rd = pd.DataFrame(records)
        n = len(rd)
        meta = canonical_metadata_columns(
            n_rows=n,
            run_id=self.run_id,
            model_version=self.model_version,
            config_version=self.config.config_version,
            source_forcing=source_forcing,
            mode=CANONICAL_MODE_HISTORICAL,
        )
        meta["forecast_issue_time"] = rd["issue_time"].to_numpy()
        return pd.DataFrame(
            {
                "grid_cell_id": rd["grid_cell_id"].to_numpy(),
                "hex_id": rd["hex_id"].to_numpy(),
                "geometry": [None] * n,
                "centroid_lat": rd["centroid_lat"].to_numpy(),
                "centroid_lon": rd["centroid_lon"].to_numpy(),
                "date": pd.to_datetime(rd["init_time"]).dt.date.to_numpy(),
                "variable": rd["variable"].to_numpy(),
                "initial_value": rd["initial_value"].to_numpy(),
                "init_source": rd["init_source"].to_numpy(),
                **meta,
            }
        )

    def _build_ensemble_metadata(
        self,
        df: pd.DataFrame,
        source_forcing: str,
    ) -> pd.DataFrame:
        grouped = (
            df.groupby(["ensemble_system", "init_cycle"])["ensemble_member"]
            .nunique()
            .reset_index(name="member_count")
        )
        if grouped.empty:
            return pd.DataFrame()
        n = len(grouped)
        meta = canonical_metadata_columns(
            n_rows=n,
            run_id=self.run_id,
            model_version=self.model_version,
            config_version=self.config.config_version,
            source_forcing=source_forcing,
            mode=CANONICAL_MODE_HISTORICAL,
        )
        return pd.DataFrame(
            {
                "grid_cell_id": ["__all__"] * n,
                "hex_id": ["__all__"] * n,
                "geometry": [None] * n,
                "centroid_lat": np.full(n, np.nan),
                "centroid_lon": np.full(n, np.nan),
                "date": [pd.Timestamp.now("UTC").date()] * n,
                "ensemble_system": grouped["ensemble_system"].to_numpy(),
                "member_count": grouped["member_count"].astype(np.int64).to_numpy(),
                "init_cycle": grouped["init_cycle"].to_numpy(),
                **meta,
            }
        )

    def _build_quality_summary(
        self,
        df: pd.DataFrame,
        source_forcing: str,
    ) -> pd.DataFrame:
        summary = kernels.quality_summary_by_group(
            df["quality_flag"].to_numpy(),
            df["qc_group"].to_numpy(),
        )
        if not summary:
            return pd.DataFrame()
        rows = [
            {"qc_group": g, "pass_fraction": pf, "fail_reasons": fr}
            for g, (pf, fr) in summary.items()
        ]
        rd = pd.DataFrame(rows)
        n = len(rd)
        meta = canonical_metadata_columns(
            n_rows=n,
            run_id=self.run_id,
            model_version=self.model_version,
            config_version=self.config.config_version,
            source_forcing=source_forcing,
            mode=CANONICAL_MODE_HISTORICAL,
        )
        return pd.DataFrame(
            {
                "grid_cell_id": ["__all__"] * n,
                "hex_id": ["__all__"] * n,
                "geometry": [None] * n,
                "centroid_lat": np.full(n, np.nan),
                "centroid_lon": np.full(n, np.nan),
                "date": [pd.Timestamp.now("UTC").date()] * n,
                "qc_group": rd["qc_group"].to_numpy(),
                "pass_fraction": rd["pass_fraction"].to_numpy(),
                "fail_reasons": rd["fail_reasons"].to_numpy(),
                **meta,
            }
        )
