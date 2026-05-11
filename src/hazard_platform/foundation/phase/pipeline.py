"""Pipeline for the Precipitation Phase Partitioning foundation engine.

Consumes a long-format daily ``forcing`` frame keyed by
``(h3_index_res9, date)`` with these columns:

- required: ``t_min_c``, ``t_max_c``, ``rh_pct``, ``precip_mm``
- optional: ``t_mean_c`` (default = avg of min/max),
            ``t_wetbulb_c`` (default = Stull proxy from t_mean + RH),
            ``t_surface_c`` (default = t_mean),
            ``surface_retention`` (default = 0.5),
            ``wetness_support`` (default = 0.5),
            ``antecedent_snow_state`` (default = 0)

Produces 9 ``foundation.grid_daily_phase_*`` tables. Pure pandas/numpy.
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
from hazard_platform.foundation.phase import kernels
from hazard_platform.foundation.phase.config import PhaseFoundationConfig

logger = logging.getLogger(__name__)

_SPATIAL_COLS = (
    "h3_index_res9", "grid_cell_id", "h3_res7", "h3_res8",
    "centroid_lat", "centroid_lon",
)
_REQUIRED = (*_SPATIAL_COLS, "date", "t_min_c", "t_max_c", "rh_pct", "precip_mm")


class PhaseFoundationPipeline(FoundationEnginePipeline):
    """Produce the 9 ``foundation.grid_daily_phase_*`` tables."""

    name = "phase"
    model_version = "0.1.0"

    def __init__(self, config: PhaseFoundationConfig | None = None) -> None:
        self.config = config or PhaseFoundationConfig()
        self.run_id = str(uuid.uuid4())

    def run(
        self, forcing: pd.DataFrame, *, source_forcing: str = "silver",
    ) -> dict[str, pd.DataFrame]:
        logger.info("Phase pipeline start (run_id=%s)", self.run_id)
        self._validate_inputs(forcing)
        if forcing.empty:
            logger.warning("Phase pipeline: no forcing rows")
            return {}

        cfg = self.config
        df = forcing.copy()
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values(["h3_index_res9", "date"]).reset_index(drop=True)
        df = self._fill_optional(df)

        t_min = df["t_min_c"].to_numpy(dtype=np.float64)
        t_max = df["t_max_c"].to_numpy(dtype=np.float64)
        t_mean = df["t_mean_c"].to_numpy(dtype=np.float64)
        p = df["precip_mm"].to_numpy(dtype=np.float64)
        t_wb = df["t_wetbulb_c"].to_numpy(dtype=np.float64)
        t_sfc = df["t_surface_c"].to_numpy(dtype=np.float64)
        retention = df["surface_retention"].to_numpy(dtype=np.float64)
        wetness = df["wetness_support"].to_numpy(dtype=np.float64)
        antecedent = df["antecedent_snow_state"].to_numpy(dtype=np.float64)

        nf = kernels.near_freezing_support(t_mean, sigma_c=cfg.near_freezing_sigma_c)
        f_liq = kernels.liquid_fraction(t_wb, t_phase_c=cfg.t_phase_c, slope=cfg.logistic_slope)
        f_snow = kernels.snow_fraction(f_liq)
        s_freeze = kernels.surface_freezing_support(t_sfc, slope=cfg.surface_freezing_slope)
        fr = kernels.freezing_rain_support(f_liq, s_freeze, wetness)
        ws = kernels.wet_snow_support(f_snow, nf, retention)
        mixed = kernels.mixed_precip_support(
            t_min, t_max, p, precip_threshold_mm=cfg.mixed_precip_threshold_mm,
        )
        ros = kernels.rain_on_snow_support(f_liq, antecedent)
        p_nf = kernels.near_freezing_precipitation(p, nf)
        p_liq = kernels.liquid_equivalent_precipitation(p, f_liq)
        swe = kernels.snow_water_equivalent_proxy(p, f_snow)

        meta = canonical_metadata_columns(
            n_rows=len(df), run_id=self.run_id,
            model_version=self.model_version,
            config_version=cfg.config_version,
            source_forcing=source_forcing, mode=CANONICAL_MODE_HISTORICAL,
        )
        spatial = self._spatial(df)
        dates = df["date"].dt.date.to_numpy()

        def _make(value_cols: dict[str, np.ndarray]) -> pd.DataFrame:
            return pd.DataFrame({**spatial, "date": dates, **value_cols, **meta})

        return {
            "grid_daily_phase_liquid_fraction": _make(
                {"f_liq": f_liq, "t_wetbulb_c": t_wb}
            ),
            "grid_daily_phase_snow_fraction": _make({"f_snow": f_snow}),
            "grid_daily_phase_freezing_rain_support": _make({"fr_support": fr}),
            "grid_daily_phase_wet_snow_support": _make({"ws_support": ws}),
            "grid_daily_phase_mixed_precip_support": _make({"mixed_support": mixed}),
            "grid_daily_phase_rain_on_snow_support": _make({"ros_support": ros}),
            "grid_daily_phase_near_freezing_precipitation": _make({"p_near_freezing_mm": p_nf}),
            "grid_daily_phase_liquid_equivalent_precipitation": _make({"p_liquid_mm": p_liq}),
            "grid_daily_phase_snow_water_equivalent_proxy": _make({"swe_proxy_mm": swe}),
        }

    # ------------------------------------------------------------------ helpers

    @staticmethod
    def _validate_inputs(df: pd.DataFrame) -> None:
        missing = [c for c in _REQUIRED if c not in df.columns]
        if missing:
            raise KeyError(f"forcing missing required columns: {missing}")

    @staticmethod
    def _fill_optional(df: pd.DataFrame) -> pd.DataFrame:
        if "t_mean_c" not in df.columns:
            df["t_mean_c"] = 0.5 * (df["t_min_c"] + df["t_max_c"])
        else:
            df["t_mean_c"] = df["t_mean_c"].fillna(0.5 * (df["t_min_c"] + df["t_max_c"]))
        if "t_wetbulb_c" not in df.columns or df["t_wetbulb_c"].isna().all():
            df["t_wetbulb_c"] = kernels.wet_bulb_proxy_stull(
                df["t_mean_c"].to_numpy(dtype=np.float64),
                df["rh_pct"].to_numpy(dtype=np.float64),
            )
        else:
            est = kernels.wet_bulb_proxy_stull(
                df["t_mean_c"].to_numpy(dtype=np.float64),
                df["rh_pct"].to_numpy(dtype=np.float64),
            )
            df["t_wetbulb_c"] = df["t_wetbulb_c"].fillna(pd.Series(est, index=df.index))
        if "t_surface_c" not in df.columns:
            df["t_surface_c"] = df["t_mean_c"].to_numpy()
        else:
            df["t_surface_c"] = df["t_surface_c"].fillna(df["t_mean_c"])
        scalar_defaults = {
            "surface_retention": 0.5,
            "wetness_support": 0.5,
            "antecedent_snow_state": 0.0,
        }
        for col, default in scalar_defaults.items():
            if col not in df.columns:
                df[col] = default
            else:
                df[col] = df[col].fillna(default)
        return df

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
