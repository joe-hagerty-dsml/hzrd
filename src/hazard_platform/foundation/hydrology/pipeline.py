"""Pipeline for the Hydrologic State foundation engine.

State-evolving daily soil water balance per cell. Consumes a long-format
``forcing`` frame keyed by ``(h3_index_res9, date)`` with these columns:

- required: ``precip_mm``, ``et0_mm_day``
- required (static, may be constant per cell): ``awc_mm``, ``hsg``,
  ``slope_deg``, ``twi``, ``flow_accumulation``

Produces 13 ``foundation.grid_daily_hydro_*`` tables. Lateral net-flow
is disabled by default until the spatial neighbor framework lands; see
:class:`HydrologyFoundationConfig.enable_lateral_flow`.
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
from hazard_platform.foundation.hydrology import kernels
from hazard_platform.foundation.hydrology.config import HydrologyFoundationConfig

logger = logging.getLogger(__name__)

_SPATIAL_COLS = (
    "h3_index_res9", "grid_cell_id", "h3_res7", "h3_res8",
    "centroid_lat", "centroid_lon",
)
_REQUIRED = (
    *_SPATIAL_COLS, "date", "precip_mm", "et0_mm_day",
    "awc_mm", "hsg", "slope_deg", "twi", "flow_accumulation",
)


class HydrologyFoundationPipeline(FoundationEnginePipeline):
    """Produce the 13 ``foundation.grid_daily_hydro_*`` tables."""

    name = "hydrology"
    model_version = "0.1.0"

    def __init__(self, config: HydrologyFoundationConfig | None = None) -> None:
        self.config = config or HydrologyFoundationConfig()
        self.run_id = str(uuid.uuid4())

    def run(
        self, forcing: pd.DataFrame, *, source_forcing: str = "silver",
    ) -> dict[str, pd.DataFrame]:
        logger.info("Hydrology pipeline start (run_id=%s)", self.run_id)
        self._validate_inputs(forcing)
        if forcing.empty:
            logger.warning("Hydrology pipeline: no forcing rows")
            return {}

        cfg = self.config
        df = forcing.copy()
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values(["h3_index_res9", "date"]).reset_index(drop=True)

        # Static per-row capacity and infiltration capacity.
        capacity = kernels.storage_capacity(df["awc_mm"].to_numpy(dtype=np.float64))
        i_cap = kernels.infiltration_capacity_from_hsg(
            df["hsg"].to_numpy(),
            hsg_to_value=cfg.hsg_to_infiltration_mm_day,
            default=cfg.infiltration_capacity_default_mm_day,
        )
        field_capacity = cfg.field_capacity_fraction * capacity

        # Per-cell time-stepping for state-evolving variables.
        evolve = self._evolve_per_cell(df, capacity, i_cap, field_capacity)

        meta = self._meta(len(df), source_forcing)
        spatial = self._spatial(df)
        dates = df["date"].dt.date.to_numpy()

        def _make(value_cols: dict[str, np.ndarray]) -> pd.DataFrame:
            return pd.DataFrame({**spatial, "date": dates, **value_cols, **meta})

        flow = kernels.flow_concentration(
            evolve["runoff"], df["flow_accumulation"].to_numpy(dtype=np.float64),
        )
        pond = kernels.ponding_proxy(
            flow_concentration_mm=flow,
            slope_deg=df["slope_deg"].to_numpy(dtype=np.float64),
            twi=df["twi"].to_numpy(dtype=np.float64),
        )
        cwd = kernels.climatic_water_deficit(
            df["et0_mm_day"].to_numpy(dtype=np.float64),
            evolve["p_eff"],
        )

        outputs: dict[str, pd.DataFrame] = {}
        outputs["grid_daily_hydro_effective_precipitation"] = _make(
            {"p_eff_mm": evolve["p_eff"]}
        )
        outputs["grid_daily_hydro_infiltration_capacity"] = _make(
            {"i_cap_mm_day": i_cap}
        )
        outputs["grid_daily_hydro_actual_infiltration"] = _make(
            {"i_mm": evolve["infiltration"]}
        )
        outputs["grid_daily_hydro_surface_runoff"] = _make(
            {"r_mm": evolve["runoff"], "runoff_coef": evolve["runoff_coef"]}
        )
        outputs["grid_daily_hydro_drainage"] = _make({"drain_mm": evolve["drainage"]})
        outputs["grid_daily_hydro_soil_storage"] = _make(
            {"storage_mm": evolve["storage"], "capacity_mm": capacity}
        )
        outputs["grid_daily_hydro_soil_saturation"] = _make(
            {"saturation": evolve["saturation"]}
        )
        outputs["grid_daily_hydro_flow_concentration"] = _make(
            {"flow_concentration_mm": flow}
        )
        outputs["grid_daily_hydro_ponding"] = _make({"pond_mm": pond})
        outputs["grid_daily_hydro_shallow_groundwater_proxy"] = _make(
            {"gw_proxy": evolve["gw_proxy"]}
        )
        outputs["grid_daily_hydro_climatic_water_deficit"] = _make({"cwd_mm": cwd})

        # Long-format per-window outputs.
        outputs["grid_daily_hydro_wetness_persistence"] = self._long_per_window(
            df, source_forcing,
            kernel=kernels.wetness_persistence,
            value_col="wetness_persistence",
            input_array=evolve["saturation"],
            windows=cfg.wetness_persistence_window_days,
        )
        outputs["grid_daily_hydro_antecedent_precipitation"] = self._long_per_window(
            df, source_forcing,
            kernel=kernels.antecedent_precipitation,
            value_col="api_mm",
            input_array=df["precip_mm"].to_numpy(dtype=np.float64),
            windows=cfg.antecedent_precipitation_window_days,
        )

        logger.info(
            "Hydrology done: %s",
            ", ".join(f"{k}={len(v)}" for k, v in outputs.items()),
        )
        return outputs

    # ------------------------------------------------------------------ helpers

    @staticmethod
    def _validate_inputs(df: pd.DataFrame) -> None:
        missing = [c for c in _REQUIRED if c not in df.columns]
        if missing:
            raise KeyError(f"forcing missing required columns: {missing}")

    def _evolve_per_cell(
        self,
        df: pd.DataFrame,
        capacity: np.ndarray,
        i_cap: np.ndarray,
        field_capacity: np.ndarray,
    ) -> dict[str, np.ndarray]:
        """Time-step the soil water balance per cell.

        The kernel calls operate on per-row scalars wrapped as 1-element
        arrays — slow for big domains, but trivially correct and easy to
        replace with a vectorized per-cell-time-stepper later.
        """
        cfg = self.config
        n = len(df)
        storage = np.zeros(n, dtype=np.float64)
        infiltration = np.zeros(n, dtype=np.float64)
        runoff = np.zeros(n, dtype=np.float64)
        runoff_coef = np.zeros(n, dtype=np.float64)
        drainage_arr = np.zeros(n, dtype=np.float64)
        p_eff = np.zeros(n, dtype=np.float64)
        eta_arr = np.zeros(n, dtype=np.float64)
        sat = np.zeros(n, dtype=np.float64)
        gw = np.zeros(n, dtype=np.float64)

        precip = df["precip_mm"].to_numpy(dtype=np.float64)
        et0 = df["et0_mm_day"].to_numpy(dtype=np.float64)
        slope = df["slope_deg"].to_numpy(dtype=np.float64)
        hsg = df["hsg"].to_numpy()
        twi = df["twi"].to_numpy(dtype=np.float64)

        for _hex_id, idx in df.groupby("h3_index_res9", sort=False).groups.items():
            i = np.asarray(idx)
            cap = capacity[i]
            ic = i_cap[i]
            fc = field_capacity[i]
            s_prev = float(cfg.initial_storage_fraction * (cap[0] if cap.size else 0.0))
            gw_prev = 0.5
            for k, row_i in enumerate(i):
                cur_sat = (s_prev / cap[k]) if cap[k] > 0 else 0.0
                rc = kernels.runoff_coefficient(
                    hsg=np.array([hsg[row_i]]),
                    slope_deg=np.array([slope[row_i]]),
                    saturation=np.array([cur_sat]),
                    hsg_to_base=cfg.hsg_to_runoff_coef,
                    base_default=cfg.runoff_coef_default,
                    slope_factor=cfg.runoff_slope_factor_per_deg,
                    saturation_factor=cfg.runoff_saturation_factor,
                )[0]
                r = kernels.surface_runoff(np.array([precip[row_i]]), np.array([rc]))[0]
                pe = kernels.effective_precipitation(
                    np.array([precip[row_i]]), np.array([r]),
                )[0]
                inf = kernels.actual_infiltration(
                    p_eff_mm=np.array([pe]), i_cap_mm=np.array([ic[k]]),
                    capacity_remaining_mm=np.array([cap[k] - s_prev]),
                )[0]
                eta = kernels.actual_evapotranspiration(
                    np.array([et0[row_i]]), np.array([cur_sat]),
                )[0]
                drn = kernels.drainage_above_field_capacity(
                    np.array([s_prev]), field_capacity_mm=np.array([fc[k]]),
                    k_drain=cfg.drainage_k_per_day,
                )[0]
                lat = 0.0  # TODO: wire to spatial neighbor framework when available
                s_new = kernels.update_soil_storage(
                    np.array([s_prev]),
                    infiltration_mm=np.array([inf]),
                    eta_mm=np.array([eta]),
                    drain_mm=np.array([drn]),
                    lateral_net_mm=np.array([lat]),
                    capacity_mm=np.array([cap[k]]),
                )[0]
                gw_new = kernels.shallow_groundwater_proxy(
                    np.array([gw_prev]),
                    saturation=np.array([cur_sat]),
                    drainage_mm=np.array([drn]),
                    twi=np.array([twi[row_i]]),
                    alpha=cfg.groundwater_alpha,
                )[0]

                runoff_coef[row_i] = rc
                runoff[row_i] = r
                p_eff[row_i] = pe
                infiltration[row_i] = inf
                eta_arr[row_i] = eta
                drainage_arr[row_i] = drn
                storage[row_i] = s_new
                sat[row_i] = (s_new / cap[k]) if cap[k] > 0 else 0.0
                gw[row_i] = gw_new

                s_prev = float(s_new)
                gw_prev = float(gw_new)

        return {
            "storage": storage,
            "saturation": sat,
            "infiltration": infiltration,
            "runoff": runoff,
            "runoff_coef": runoff_coef,
            "drainage": drainage_arr,
            "p_eff": p_eff,
            "eta": eta_arr,
            "gw_proxy": gw,
        }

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

    def _long_per_window(
        self,
        df: pd.DataFrame,
        source_forcing: str,
        *,
        kernel,
        value_col: str,
        input_array: np.ndarray,
        windows: list[int],
    ) -> pd.DataFrame:
        frames: list[pd.DataFrame] = []
        for hex_id, idx in df.groupby("h3_index_res9", sort=False).groups.items():
            i = np.asarray(idx)
            x = input_array[i]
            sub = df.iloc[i]
            for window in windows:
                vals = kernel(x, window=window)
                values = np.where(np.isnan(vals), 0.0, vals)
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
        meta = self._meta(n, source_forcing)
        out = out.assign(hex_id=out["h3_index_res9"], geometry=[None] * n)
        canonical = [
            "grid_cell_id", "hex_id", "geometry", "centroid_lat", "centroid_lon",
            "date", "window_days", value_col,
        ]
        out = out[canonical]
        for k, v in meta.items():
            out[k] = v
        return out
