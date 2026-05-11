"""Pipeline for the Soil Physical State foundation engine.

Consumes a long-format daily ``forcing`` frame keyed by
``(h3_index_res9, date)`` with these columns:

- required (per-cell static, repeated across days): ``awc_mm``,
  ``drainage_class``, ``permeability_mm_h``, ``restrictive_depth_cm``,
  ``clay_fraction``, ``silt_fraction``
- required (daily): ``saturation``, ``soil_temp_c``, ``gw_proxy``,
  ``ponding_mm``

Produces 9 ``foundation.{grid_static_soil_*, grid_daily_soil_*}`` tables.
The 5 static tables are reduced to one row per cell using the first
observed row.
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
from hazard_platform.foundation.soil_state import kernels
from hazard_platform.foundation.soil_state.config import SoilStateFoundationConfig

logger = logging.getLogger(__name__)

_SPATIAL_COLS = (
    "h3_index_res9", "grid_cell_id", "h3_res7", "h3_res8",
    "centroid_lat", "centroid_lon",
)
_REQUIRED = (
    *_SPATIAL_COLS, "date",
    "awc_mm", "drainage_class", "permeability_mm_h", "restrictive_depth_cm",
    "clay_fraction", "silt_fraction",
    "saturation", "soil_temp_c", "gw_proxy", "ponding_mm",
)


class SoilStateFoundationPipeline(FoundationEnginePipeline):
    """Produce 5 static + 4 daily foundation soil-state tables."""

    name = "soil_state"
    model_version = "0.1.0"

    def __init__(self, config: SoilStateFoundationConfig | None = None) -> None:
        self.config = config or SoilStateFoundationConfig()
        self.run_id = str(uuid.uuid4())

    def run(
        self, forcing: pd.DataFrame, *, source_forcing: str = "silver",
    ) -> dict[str, pd.DataFrame]:
        logger.info("Soil state pipeline start (run_id=%s)", self.run_id)
        self._validate_inputs(forcing)
        if forcing.empty:
            logger.warning("Soil state pipeline: no forcing rows")
            return {}

        cfg = self.config
        df = forcing.copy()
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values(["h3_index_res9", "date"]).reset_index(drop=True)

        # Per-row arrays.
        awc = df["awc_mm"].to_numpy(dtype=np.float64)
        drain_cls = df["drainage_class"].to_numpy()
        perm = df["permeability_mm_h"].to_numpy(dtype=np.float64)
        restr = df["restrictive_depth_cm"].to_numpy(dtype=np.float64)
        clay = df["clay_fraction"].to_numpy(dtype=np.float64)
        silt = df["silt_fraction"].to_numpy(dtype=np.float64)
        sat = df["saturation"].to_numpy(dtype=np.float64)
        soil_t = df["soil_temp_c"].to_numpy(dtype=np.float64)
        gw = df["gw_proxy"].to_numpy(dtype=np.float64)
        pond = df["ponding_mm"].to_numpy(dtype=np.float64)

        # Static kernels (computed per row, then reduced).
        dl = kernels.drainage_limitation(
            drain_cls,
            permeability_mm_h=perm, restrictive_depth_cm=restr,
            drainage_class_to_limitation=cfg.drainage_class_to_limitation,
            drainage_limitation_default=cfg.drainage_limitation_default,
            permeability_scale_mm_h=cfg.drainage_permeability_scale_mm_h,
            restrictive_depth_scale_cm=cfg.drainage_restrictive_depth_scale_cm,
            permeability_weight=cfg.drainage_permeability_weight,
            restrictive_weight=cfg.drainage_restrictive_weight,
        )
        rl = kernels.restrictive_layer_support(
            restr, depth_scale_cm=cfg.restrictive_layer_depth_scale_cm,
        )
        ss = kernels.shrink_swell_susceptibility(
            clay,
            clay_threshold=cfg.shrink_swell_clay_threshold,
            clay_scale=cfg.shrink_swell_clay_scale,
        )
        fs = kernels.frost_susceptibility(
            silt_fraction=silt, clay_fraction=clay,
            silt_weight=cfg.frost_silt_weight, clay_weight=cfg.frost_clay_weight,
        )

        # Daily kernels.
        fz = kernels.frozen_state_support(
            soil_temp_c=soil_t, saturation=sat,
            temp_slope=cfg.frozen_state_temp_slope,
        )
        mca = self._per_cell_mca(df, sat, cfg.moisture_cycle_window_days)
        fi = kernels.foundation_instability_support(
            saturation=sat,
            drainage_limitation_arr=dl,
            shrink_swell_arr=ss,
            frost_susceptibility_arr=fs,
            groundwater_arr=gw,
            weight_saturation=cfg.fi_weight_saturation,
            weight_drainage=cfg.fi_weight_drainage,
            weight_shrink_swell=cfg.fi_weight_shrink_swell,
            weight_frost=cfg.fi_weight_frost,
            weight_groundwater=cfg.fi_weight_groundwater,
            intercept=cfg.fi_intercept,
        )
        ume = kernels.underground_moisture_exposure(
            saturation=sat, gw_proxy=gw, ponding_mm=pond,
            drainage_limitation_arr=dl,
        )

        # Static tables: one row per cell using first observation.
        static_idx = df.groupby("h3_index_res9", sort=False).head(1).index.to_numpy()
        meta_static = self._meta(len(static_idx), source_forcing)
        spatial_static = {k: v[static_idx] for k, v in self._spatial(df).items()}
        dates_static = df["date"].dt.date.to_numpy()[static_idx]

        def _make_static(value_cols: dict[str, np.ndarray]) -> pd.DataFrame:
            return pd.DataFrame(
                {**spatial_static, "date": dates_static, **value_cols, **meta_static}
            )

        # Daily tables: one row per cell-day.
        meta_daily = self._meta(len(df), source_forcing)
        spatial_daily = self._spatial(df)
        dates_daily = df["date"].dt.date.to_numpy()

        def _make_daily(value_cols: dict[str, np.ndarray]) -> pd.DataFrame:
            return pd.DataFrame(
                {**spatial_daily, "date": dates_daily, **value_cols, **meta_daily}
            )

        outputs = {
            "grid_static_soil_storage_capacity": _make_static(
                {"awc_mm": awc[static_idx]}
            ),
            "grid_static_soil_drainage_limitation": _make_static(
                {"dl": dl[static_idx]}
            ),
            "grid_static_soil_restrictive_layer_support": _make_static(
                {
                    "restrictive_depth_cm": restr[static_idx],
                    "rl_support": rl[static_idx],
                }
            ),
            "grid_static_soil_shrink_swell_support": _make_static(
                {"ss_support": ss[static_idx], "clay_fraction": clay[static_idx]}
            ),
            "grid_static_soil_frost_susceptibility": _make_static(
                {"fs_support": fs[static_idx]}
            ),
            "grid_daily_soil_frozen_state_support": _make_daily({"fz_support": fz}),
            "grid_daily_soil_moisture_cycle_amplitude": _make_daily({"mca": mca}),
            "grid_daily_soil_foundation_instability_support": _make_daily(
                {"fi_support": fi}
            ),
            "grid_daily_soil_underground_moisture_exposure": _make_daily({"ume": ume}),
        }
        logger.info(
            "Soil state done: %s",
            ", ".join(f"{k}={len(v)}" for k, v in outputs.items()),
        )
        return outputs

    # ------------------------------------------------------------------ helpers

    @staticmethod
    def _validate_inputs(df: pd.DataFrame) -> None:
        missing = [c for c in _REQUIRED if c not in df.columns]
        if missing:
            raise KeyError(f"forcing missing required columns: {missing}")

    @staticmethod
    def _per_cell_mca(
        df: pd.DataFrame, saturation: np.ndarray, window: int,
    ) -> np.ndarray:
        out = np.zeros(saturation.shape, dtype=np.float64)
        for _hex_id, idx in df.groupby("h3_index_res9", sort=False).groups.items():
            i = np.asarray(idx)
            v = kernels.moisture_cycle_amplitude(saturation[i], window=window)
            out[i] = np.where(np.isnan(v), 0.0, v)
        return out

    def _meta(self, n: int, source_forcing: str) -> dict[str, np.ndarray]:
        return canonical_metadata_columns(
            n_rows=n, run_id=self.run_id,
            model_version=self.model_version,
            config_version=self.config.config_version,
            source_forcing=source_forcing, mode=CANONICAL_MODE_HISTORICAL,
        )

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
