"""Pipeline for the Climatology / Anomaly / Event foundation engine.

Consumes a long-format ``observations`` DataFrame keyed by
``(h3_index_res9, date, variable)`` and produces the 8 foundation tables:

- ``foundation.grid_monthly_climatology``    — cell x variable x month
- ``foundation.grid_seasonal_climatology``   — cell x variable x season
- ``foundation.grid_daily_percentiles``      — same cardinality as observations
- ``foundation.grid_daily_anomalies``        — same cardinality as observations
- ``foundation.grid_daily_thresholds``       — observations restricted to variables with thresholds
- ``foundation.grid_event_segments``         — one row per detected event
- ``foundation.grid_return_period_proxy``    — cell x variable (summary)
- ``foundation.grid_extreme_event_counts``   — cell x variable (summary)

The pipeline is pure pandas/numpy. Spark orchestration lives in
``jobs/run_foundation_climatology.py``.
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
from hazard_platform.foundation.climatology import kernels
from hazard_platform.foundation.climatology.config import ClimatologyFoundationConfig

logger = logging.getLogger(__name__)

_SPATIAL_COLS = (
    "h3_index_res9",
    "grid_cell_id",
    "h3_res7",
    "h3_res8",
    "centroid_lat",
    "centroid_lon",
)
_OBS_REQUIRED = (*_SPATIAL_COLS, "date", "variable", "value")


class ClimatologyFoundationPipeline(FoundationEnginePipeline):
    """Climatology / anomaly / event-segmentation engine."""

    name = "climatology"
    model_version = "0.1.0"

    def __init__(self, config: ClimatologyFoundationConfig | None = None) -> None:
        self.config = config or ClimatologyFoundationConfig()
        self.run_id = str(uuid.uuid4())

    def run(
        self,
        observations: pd.DataFrame,
        *,
        thresholds: dict[str, float] | None = None,
        source_forcing: str = "silver",
    ) -> dict[str, pd.DataFrame]:
        """Run the climatology engine.

        Args:
            observations: Long-format frame with the spatial keys, ``date``,
                ``variable``, and ``value`` columns. May contain multiple
                variables and multiple cells.
            thresholds: Optional mapping ``{variable: threshold}``. Variables
                without thresholds are skipped for ``threshold_surfaces`` and
                ``event_segments``.
            source_forcing: Provenance label for the row metadata.

        Returns:
            Dict from short table name (e.g. ``"grid_monthly_climatology"``)
            to pandas DataFrame matching the foundation StructType.
        """
        logger.info("Climatology foundation pipeline start (run_id=%s)", self.run_id)
        self._validate_inputs(observations)
        if len(observations) == 0:
            logger.warning("Climatology pipeline: no observations provided")
            return {}

        cfg = self.config
        thresholds = dict(thresholds or {})
        obs = observations.copy()
        obs["date"] = pd.to_datetime(obs["date"])
        obs = obs.sort_values([*_SPATIAL_COLS, "variable", "date"]).reset_index(drop=True)
        obs["month"] = obs["date"].dt.month.astype(np.int64)
        obs["season"] = kernels.season_from_month(obs["month"].to_numpy())

        spatial_lookup = self._build_spatial_lookup(obs)
        snapshot_date = obs["date"].max().date()

        per_table: dict[str, list[pd.DataFrame]] = {
            "grid_monthly_climatology": [],
            "grid_seasonal_climatology": [],
            "grid_daily_anomalies": [],
            "grid_daily_percentiles": [],
            "grid_daily_thresholds": [],
            "grid_event_segments": [],
            "grid_return_period_proxy": [],
            "grid_extreme_event_counts": [],
        }

        for (hex_id, variable), group in obs.groupby(["h3_index_res9", "variable"], sort=False):
            spatial = spatial_lookup[hex_id]
            self._process_cell_variable(
                hex_id=hex_id,
                variable=str(variable),
                group=group,
                spatial=spatial,
                threshold=thresholds.get(str(variable)),
                snapshot_date=snapshot_date,
                cfg=cfg,
                per_table=per_table,
            )

        # Concatenate, attach canonical envelope, and finalize.
        outputs: dict[str, pd.DataFrame] = {}
        for table_name, frames in per_table.items():
            if not frames:
                outputs[table_name] = pd.DataFrame()
                continue
            df = pd.concat(frames, ignore_index=True)
            outputs[table_name] = self._attach_envelope(df, source_forcing)
        logger.info(
            "Climatology done: %s",
            ", ".join(f"{k}={len(v)}" for k, v in outputs.items()),
        )
        return outputs

    # ------------------------------------------------------------------ helpers

    @staticmethod
    def _validate_inputs(observations: pd.DataFrame) -> None:
        missing = [c for c in _OBS_REQUIRED if c not in observations.columns]
        if missing:
            raise KeyError(f"observations missing required columns: {missing}")

    @staticmethod
    def _build_spatial_lookup(obs: pd.DataFrame) -> dict[str, dict[str, object]]:
        cols = list(_SPATIAL_COLS)
        per_cell = obs[cols].drop_duplicates(subset="h3_index_res9").set_index("h3_index_res9")
        return {hex_id: row.to_dict() for hex_id, row in per_cell.iterrows()}

    def _process_cell_variable(
        self,
        *,
        hex_id: str,
        variable: str,
        group: pd.DataFrame,
        spatial: dict[str, object],
        threshold: float | None,
        snapshot_date: pd.Timestamp,
        cfg: ClimatologyFoundationConfig,
        per_table: dict[str, list[pd.DataFrame]],
    ) -> None:
        values = group["value"].to_numpy(dtype=np.float64)
        months = group["month"].to_numpy(dtype=np.int64)
        seasons = group["season"].to_numpy()
        dates = group["date"].dt.date.to_numpy()

        # Climatology summaries.
        clim_mean = kernels.monthly_climatology(values, months)
        clim_std = kernels.monthly_climatology_std(values, months)
        per_table["grid_monthly_climatology"].append(
            self._row_climatology_monthly(
                hex_id, spatial, variable, snapshot_date, clim_mean, clim_std,
            )
        )
        seasonal_mean = kernels.seasonal_climatology(values, seasons)
        seasonal_std = kernels.seasonal_climatology_std(values, seasons)
        per_table["grid_seasonal_climatology"].append(
            self._row_climatology_seasonal(
                hex_id, spatial, variable, snapshot_date, seasonal_mean, seasonal_std,
            )
        )

        # Per-timestep enrichments.
        anom = kernels.anomaly(values, months, clim_mean)
        z = kernels.z_anomaly(values, months, clim_mean, clim_std)
        per_table["grid_daily_anomalies"].append(
            self._row_anomaly_surfaces(hex_id, spatial, variable, dates, anom, z)
        )

        pct = kernels.empirical_percentile(values)
        per_table["grid_daily_percentiles"].append(
            self._row_percentile_surfaces(hex_id, spatial, variable, dates, values, pct)
        )

        # Threshold-derived outputs (only when a threshold is configured).
        if threshold is not None:
            exceed = kernels.threshold_exceedance(values, threshold)
            per_table["grid_daily_thresholds"].append(
                self._row_threshold_surfaces(
                    hex_id, spatial, variable, dates, threshold, exceed,
                )
            )
            event_ids = kernels.event_segments(exceed, gap_tolerance=cfg.event_gap_tolerance_days)
            features = kernels.event_features(values, event_ids)
            if features:
                per_table["grid_event_segments"].append(
                    self._row_event_segments(
                        hex_id, spatial, variable, dates, features,
                    )
                )
            per_table["grid_extreme_event_counts"].append(
                self._row_extreme_event_counts(
                    hex_id, spatial, variable, snapshot_date, features, len(values),
                )
            )

        # Return period summary (uses largest observed value).
        n_years = max(1.0, (group["date"].max() - group["date"].min()).days / 365.25)
        rp = kernels.return_period_proxy(values, n_years=n_years)
        per_table["grid_return_period_proxy"].append(
            self._row_return_period(
                hex_id, spatial, variable, snapshot_date, float(np.nanmax(rp)),
            )
        )

    # ----- per-table row builders --------------------------------------------

    def _row_climatology_monthly(
        self,
        hex_id: str,
        spatial: dict[str, object],
        variable: str,
        snapshot_date: pd.Timestamp,
        mean: np.ndarray,
        std: np.ndarray,
    ) -> pd.DataFrame:
        n = 12
        return self._with_spatial_and_date(
            hex_id, spatial, snapshot_date, n,
            extra={
                "variable": [variable] * n,
                "month": np.arange(1, 13, dtype=np.int64),
                "mean": mean,
                "std": std,
            },
        )

    def _row_climatology_seasonal(
        self,
        hex_id: str,
        spatial: dict[str, object],
        variable: str,
        snapshot_date: pd.Timestamp,
        mean: dict[str, float],
        std: dict[str, float],
    ) -> pd.DataFrame:
        seasons = list(kernels.SEASONS)
        n = len(seasons)
        return self._with_spatial_and_date(
            hex_id, spatial, snapshot_date, n,
            extra={
                "variable": [variable] * n,
                "season": seasons,
                "mean": [mean[s] for s in seasons],
                "std": [std[s] for s in seasons],
            },
        )

    def _row_anomaly_surfaces(
        self,
        hex_id: str,
        spatial: dict[str, object],
        variable: str,
        dates: np.ndarray,
        anomaly: np.ndarray,
        z_anomaly: np.ndarray,
    ) -> pd.DataFrame:
        n = len(dates)
        return self._with_spatial(
            hex_id, spatial, n,
            extra={
                "date": dates,
                "variable": [variable] * n,
                "anomaly": anomaly,
                "z_anomaly": z_anomaly,
            },
        )

    def _row_percentile_surfaces(
        self,
        hex_id: str,
        spatial: dict[str, object],
        variable: str,
        dates: np.ndarray,
        values: np.ndarray,
        percentile: np.ndarray,
    ) -> pd.DataFrame:
        n = len(dates)
        return self._with_spatial(
            hex_id, spatial, n,
            extra={
                "date": dates,
                "variable": [variable] * n,
                "value": values,
                "percentile": percentile,
            },
        )

    def _row_threshold_surfaces(
        self,
        hex_id: str,
        spatial: dict[str, object],
        variable: str,
        dates: np.ndarray,
        threshold: float,
        exceedance: np.ndarray,
    ) -> pd.DataFrame:
        n = len(dates)
        return self._with_spatial(
            hex_id, spatial, n,
            extra={
                "date": dates,
                "variable": [variable] * n,
                "threshold": np.full(n, threshold, dtype=np.float64),
                "exceedance_flag": exceedance.astype(np.int64),
            },
        )

    def _row_event_segments(
        self,
        hex_id: str,
        spatial: dict[str, object],
        variable: str,
        dates: np.ndarray,
        features: list[kernels.EventFeatures],
    ) -> pd.DataFrame:
        n = len(features)
        return self._with_spatial(
            hex_id, spatial, n,
            extra={
                "date": [dates[f.start_idx] for f in features],
                "variable": [variable] * n,
                "event_id": [f"{hex_id}|{variable}|{f.event_id}" for f in features],
                "event_start": [dates[f.start_idx] for f in features],
                "event_end": [dates[f.end_idx] for f in features],
                "duration_days": [f.duration for f in features],
                "max_intensity": [f.max_intensity for f in features],
                "cumulative_intensity": [f.cumulative_intensity for f in features],
                "antecedent_state": [f.antecedent_state for f in features],
                "recovery_period_days": [f.recovery_period for f in features],
            },
        )

    def _row_return_period(
        self,
        hex_id: str,
        spatial: dict[str, object],
        variable: str,
        snapshot_date: pd.Timestamp,
        return_period_years: float,
    ) -> pd.DataFrame:
        return self._with_spatial_and_date(
            hex_id, spatial, snapshot_date, 1,
            extra={
                "variable": [variable],
                "return_period_years": [return_period_years],
            },
        )

    def _row_extreme_event_counts(
        self,
        hex_id: str,
        spatial: dict[str, object],
        variable: str,
        snapshot_date: pd.Timestamp,
        features: list[kernels.EventFeatures],
        record_length: int,
    ) -> pd.DataFrame:
        return self._with_spatial_and_date(
            hex_id, spatial, snapshot_date, 1,
            extra={
                "variable": [variable],
                "window_days": [int(record_length)],
                "count": [len(features)],
            },
        )

    # ----- envelope assembly -------------------------------------------------

    def _with_spatial(
        self,
        hex_id: str,
        spatial: dict[str, object],
        n: int,
        *,
        extra: dict[str, object],
    ) -> pd.DataFrame:
        cols: dict[str, object] = {
            "grid_cell_id": [spatial["grid_cell_id"]] * n,
            "hex_id": [hex_id] * n,
            "geometry": [None] * n,
            "centroid_lat": [spatial["centroid_lat"]] * n,
            "centroid_lon": [spatial["centroid_lon"]] * n,
        }
        cols.update(extra)
        return pd.DataFrame(cols)

    def _with_spatial_and_date(
        self,
        hex_id: str,
        spatial: dict[str, object],
        date: pd.Timestamp,
        n: int,
        *,
        extra: dict[str, object],
    ) -> pd.DataFrame:
        return self._with_spatial(
            hex_id, spatial, n, extra={"date": [date] * n, **extra},
        )

    def _attach_envelope(self, df: pd.DataFrame, source_forcing: str) -> pd.DataFrame:
        if df.empty:
            return df
        n = len(df)
        meta = canonical_metadata_columns(
            n_rows=n,
            run_id=self.run_id,
            model_version=self.model_version,
            config_version=self.config.config_version,
            source_forcing=source_forcing,
        )
        for k, v in meta.items():
            df[k] = v
        return df
