"""Pipeline for the Moisture / Wetness Regime foundation engine.

Consumes a long-format daily ``forcing`` frame keyed by
``(h3_index_res9, date)`` with these columns:

- required: ``rh_pct``, ``precip_mm``
- optional: ``t_air_c``, ``t_dew_c``, ``wind_mps``, ``sw_in_w_m2``,
  ``vpd_kpa``, ``t_surface_c``, ``canopy_fraction``

Produces 7 ``foundation.grid_daily_moisture_*`` tables. Pure
pandas/numpy. Per-cell rolling windows are computed via
:mod:`hazard_platform.foundation.temporal.rolling`.
"""

from __future__ import annotations

import logging
import uuid

import numpy as np
import pandas as pd

from hazard_platform.foundation._base import (
    CANONICAL_MODE_HISTORICAL,
    FoundationEnginePipeline,
    canonical_metadata_columns,
)
from hazard_platform.foundation.moisture import kernels
from hazard_platform.foundation.moisture.config import MoistureFoundationConfig

logger = logging.getLogger(__name__)

_SPATIAL_COLS = (
    "h3_index_res9", "grid_cell_id", "h3_res7", "h3_res8",
    "centroid_lat", "centroid_lon",
)
_REQUIRED = (*_SPATIAL_COLS, "date", "rh_pct", "precip_mm")


class MoistureFoundationPipeline(FoundationEnginePipeline):
    """Produce the 7 ``foundation.grid_daily_moisture_*`` tables."""

    name = "moisture"
    model_version = "0.1.0"

    def __init__(self, config: MoistureFoundationConfig | None = None) -> None:
        self.config = config or MoistureFoundationConfig()
        self.run_id = str(uuid.uuid4())

    def run(
        self,
        forcing: pd.DataFrame,
        *,
        source_forcing: str = "silver",
    ) -> dict[str, pd.DataFrame]:
        logger.info("Moisture pipeline start (run_id=%s)", self.run_id)
        self._validate_inputs(forcing)
        if forcing.empty:
            logger.warning("Moisture pipeline: no forcing rows")
            return {}

        cfg = self.config
        df = forcing.copy()
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values(["h3_index_res9", "date"]).reset_index(drop=True)
        df = self._fill_optional(df)

        df["_w"] = kernels.wetness_indicator(
            df["rh_pct"].to_numpy(dtype=np.float64),
            df["precip_mm"].to_numpy(dtype=np.float64),
            rh_wet_threshold_pct=cfg.rh_wet_threshold_pct,
            precip_wet_threshold_mm=cfg.precip_wet_threshold_mm,
        ).astype(np.int64)

        outputs: dict[str, pd.DataFrame] = {}

        # Wide-format outputs (one row per cell-day).
        outputs["grid_daily_moisture_wetness_indicator"] = self._wide(
            df, source_forcing,
            value_cols={
                "w_flag": df["_w"].astype(np.int64).to_numpy(),
                "rh_pct": df["rh_pct"].to_numpy(dtype=np.float64),
                "precip_mm": df["precip_mm"].to_numpy(dtype=np.float64),
            },
        )

        cond = kernels.condensation_favorability(
            rh_pct=df["rh_pct"].to_numpy(dtype=np.float64),
            t_air_minus_dew_c=(df["t_air_c"] - df["t_dew_c"]).to_numpy(dtype=np.float64),
            wind_mps=df["wind_mps"].to_numpy(dtype=np.float64),
            sw_in_w_m2=df["sw_in_w_m2"].to_numpy(dtype=np.float64),
            rh_coef=cfg.condensation_rh_coef,
            temp_diff_coef=cfg.condensation_temp_diff_coef,
            wind_coef=cfg.condensation_wind_coef,
            radiation_coef=cfg.condensation_radiation_coef,
            intercept=cfg.condensation_intercept,
        )
        outputs["grid_daily_moisture_condensation_favorability"] = self._wide(
            df, source_forcing, value_cols={"condensation_favorability": cond},
        )

        retention = kernels.surface_retention(
            wetness=df["_w"].to_numpy(dtype=np.float64),
            rh_pct=df["rh_pct"].to_numpy(dtype=np.float64),
            wind_mps=df["wind_mps"].to_numpy(dtype=np.float64),
            sw_in_w_m2=df["sw_in_w_m2"].to_numpy(dtype=np.float64),
            canopy_fraction=df["canopy_fraction"].to_numpy(dtype=np.float64),
            canopy_weight=cfg.retention_canopy_weight,
        )
        outputs["grid_daily_moisture_surface_retention"] = self._wide(
            df, source_forcing, value_cols={"surface_retention": retention},
        )

        drying = kernels.drying_rate_proxy(
            vpd_kpa=df["vpd_kpa"].to_numpy(dtype=np.float64),
            wind_mps=df["wind_mps"].to_numpy(dtype=np.float64),
            sw_in_w_m2=df["sw_in_w_m2"].to_numpy(dtype=np.float64),
            t_surface_c=df["t_surface_c"].to_numpy(dtype=np.float64),
            vpd_coef=cfg.drying_vpd_coef,
            wind_coef=cfg.drying_wind_coef,
            radiation_coef=cfg.drying_radiation_coef,
            temp_coef=cfg.drying_temp_coef,
            intercept=cfg.drying_intercept,
        )
        outputs["grid_daily_moisture_drying_rate_proxy"] = self._wide(
            df, source_forcing, value_cols={"drying_rate": drying},
        )

        # Long-format per-window outputs.
        outputs["grid_daily_moisture_time_of_wetness"] = self._long_per_window(
            df, source_forcing,
            kernel=kernels.time_of_wetness,
            value_col="tow_fraction",
            input_col="_w",
            windows=cfg.tow_window_days,
        )
        outputs["grid_daily_moisture_wet_dry_cycles"] = self._long_per_window(
            df, source_forcing,
            kernel=kernels.wet_dry_cycle_count,
            value_col="cycle_count",
            input_col="_w",
            windows=cfg.wd_cycle_window_days,
            cast_int=True,
        )
        outputs["grid_daily_moisture_humidity_persistence"] = self._long_per_window(
            df, source_forcing,
            kernel=kernels.humidity_persistence,
            value_col="rh_persistence_pct",
            input_col="rh_pct",
            windows=cfg.humidity_persistence_window_days,
        )

        logger.info(
            "Moisture done: %s",
            ", ".join(f"{k}={len(v)}" for k, v in outputs.items()),
        )
        return outputs

    # ------------------------------------------------------------------ helpers

    @staticmethod
    def _validate_inputs(df: pd.DataFrame) -> None:
        missing = [c for c in _REQUIRED if c not in df.columns]
        if missing:
            raise KeyError(f"forcing missing required columns: {missing}")

    def _fill_optional(self, df: pd.DataFrame) -> pd.DataFrame:
        defaults = {
            "t_air_c": 15.0,
            "wind_mps": 3.0,
            "sw_in_w_m2": 300.0,
            "vpd_kpa": 0.5,
            "t_surface_c": 15.0,
            "canopy_fraction": 0.0,
        }
        for col, default in defaults.items():
            if col not in df.columns:
                df[col] = default
            else:
                df[col] = df[col].fillna(default)
        if "t_dew_c" not in df.columns or df["t_dew_c"].isna().all():
            df["t_dew_c"] = kernels.dewpoint_proxy(
                df["t_air_c"].to_numpy(dtype=np.float64),
                df["rh_pct"].to_numpy(dtype=np.float64),
            )
        else:
            est = kernels.dewpoint_proxy(
                df["t_air_c"].to_numpy(dtype=np.float64),
                df["rh_pct"].to_numpy(dtype=np.float64),
            )
            df["t_dew_c"] = df["t_dew_c"].fillna(pd.Series(est, index=df.index))
        return df

    def _wide(
        self, df: pd.DataFrame, source_forcing: str, *, value_cols: dict[str, np.ndarray],
    ) -> pd.DataFrame:
        n = len(df)
        meta = canonical_metadata_columns(
            n_rows=n, run_id=self.run_id,
            model_version=self.model_version,
            config_version=self.config.config_version,
            source_forcing=source_forcing, mode=CANONICAL_MODE_HISTORICAL,
        )
        spatial = self._spatial(df)
        return pd.DataFrame(
            {**spatial, "date": df["date"].dt.date.to_numpy(), **value_cols, **meta}
        )

    def _long_per_window(
        self,
        df: pd.DataFrame,
        source_forcing: str,
        *,
        kernel,
        value_col: str,
        input_col: str,
        windows: list[int],
        cast_int: bool = False,
    ) -> pd.DataFrame:
        frames: list[pd.DataFrame] = []
        for hex_id, sub in df.groupby("h3_index_res9", sort=False):
            x = sub[input_col].to_numpy(dtype=np.float64)
            for window in windows:
                vals = kernel(x, window=window)
                values = np.where(np.isnan(vals), 0.0, vals)
                if cast_int:
                    values = values.astype(np.int64)
                frames.append(pd.DataFrame({
                    "h3_index_res9": [hex_id] * len(sub),
                    "grid_cell_id": sub["grid_cell_id"].to_numpy(),
                    "h3_res7": sub["h3_res7"].to_numpy(),
                    "h3_res8": sub["h3_res8"].to_numpy(),
                    "centroid_lat": sub["centroid_lat"].to_numpy(dtype=np.float64),
                    "centroid_lon": sub["centroid_lon"].to_numpy(dtype=np.float64),
                    "date": sub["date"].dt.date.to_numpy(),
                    "window_days": [int(window)] * len(sub),
                    value_col: values,
                }))
        if not frames:
            return pd.DataFrame()
        out = pd.concat(frames, ignore_index=True)
        n = len(out)
        meta = canonical_metadata_columns(
            n_rows=n, run_id=self.run_id,
            model_version=self.model_version,
            config_version=self.config.config_version,
            source_forcing=source_forcing, mode=CANONICAL_MODE_HISTORICAL,
        )
        out = out.assign(
            hex_id=out["h3_index_res9"], geometry=[None] * n,
        )
        canonical = [
            "grid_cell_id", "hex_id", "geometry", "centroid_lat", "centroid_lon",
            "date", "window_days", value_col,
        ]
        out = out[canonical]
        for k, v in meta.items():
            out[k] = v
        return out

    @staticmethod
    def _spatial(df: pd.DataFrame) -> dict[str, np.ndarray]:
        n = len(df)
        return {
            "grid_cell_id": df["grid_cell_id"].to_numpy(),
            "hex_id": df["h3_index_res9"].to_numpy(),
            "geometry": np.array([None] * n, dtype=object),
            "centroid_lat": df["centroid_lat"].to_numpy(dtype=np.float64),
            "centroid_lon": df["centroid_lon"].to_numpy(dtype=np.float64),
        }
