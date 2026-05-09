"""Pipeline for the Land-Surface Energy Balance foundation engine.

Consumes a long-format ``forcing`` DataFrame keyed by
``(h3_index_res9, date)`` with one row per cell-day carrying:

- ``t_min_c``, ``t_max_c``  (required)
- ``sw_in_w_m2``, ``vpd_kpa``, ``wind_mps``  (required)
- ``humidity_proxy``        (optional, defaults to 0.5)
- ``albedo``                (optional, defaults to ``cfg.albedo_default``)
- ``saturation``, ``time_of_wetness``  (optional, default 0)
- ``solar_exposure``, ``z0_m``, ``land_cover_modifier``  (optional, default 0)
- ``extraterrestrial_radiation_mj_m2_day``  (optional, used by Hargreaves)

Produces 9 ``foundation.grid_daily_energy_*`` tables. The pipeline is
pure pandas/numpy.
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
from hazard_platform.foundation.energy_balance import kernels
from hazard_platform.foundation.energy_balance.config import EnergyBalanceFoundationConfig

logger = logging.getLogger(__name__)

_SPATIAL_COLS = (
    "h3_index_res9",
    "grid_cell_id",
    "h3_res7",
    "h3_res8",
    "centroid_lat",
    "centroid_lon",
)
_REQUIRED_COLS = (
    *_SPATIAL_COLS,
    "date",
    "t_min_c",
    "t_max_c",
    "sw_in_w_m2",
    "vpd_kpa",
    "wind_mps",
)

_RAD_NORM_SCALE_W = 800.0   # 0.8 kW/m^2 maps to 1.0
_VPD_NORM_SCALE_KPA = 4.0   # 4 kPa maps to 1.0
_WIND_NORM_SCALE_MPS = 15.0  # 15 m/s maps to 1.0


class EnergyBalanceFoundationPipeline(FoundationEnginePipeline):
    """Produce the 9 ``foundation.grid_daily_energy_*`` tables."""

    name = "energy_balance"
    model_version = "0.1.0"

    def __init__(self, config: EnergyBalanceFoundationConfig | None = None) -> None:
        self.config = config or EnergyBalanceFoundationConfig()
        self.run_id = str(uuid.uuid4())

    def run(
        self,
        forcing: pd.DataFrame,
        *,
        source_forcing: str = "silver",
    ) -> dict[str, pd.DataFrame]:
        """Run the energy balance engine.

        Args:
            forcing: Long-format frame as described in the module docstring.
            source_forcing: Provenance label written into the row metadata.
        """
        logger.info("Energy balance pipeline start (run_id=%s)", self.run_id)
        self._validate_inputs(forcing)
        if forcing.empty:
            logger.warning("Energy balance pipeline: no forcing rows")
            return {}

        cfg = self.config
        df = forcing.copy()
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values(["h3_index_res9", "date"]).reset_index(drop=True)
        df = self._fill_optional(df)

        n = len(df)
        t_min = df["t_min_c"].to_numpy(dtype=np.float64)
        t_max = df["t_max_c"].to_numpy(dtype=np.float64)
        sw = df["sw_in_w_m2"].to_numpy(dtype=np.float64)
        vpd = df["vpd_kpa"].to_numpy(dtype=np.float64)
        wind = df["wind_mps"].to_numpy(dtype=np.float64)
        humidity = df["humidity_proxy"].to_numpy(dtype=np.float64)
        albedo = df["albedo"].to_numpy(dtype=np.float64)
        saturation = df["saturation"].to_numpy(dtype=np.float64)
        tow = df["time_of_wetness"].to_numpy(dtype=np.float64)
        solar_exp = df["solar_exposure"].to_numpy(dtype=np.float64)
        z0 = df["z0_m"].to_numpy(dtype=np.float64)
        lc_mod = df["land_cover_modifier"].to_numpy(dtype=np.float64)

        # --- derived fields ------------------------------------------------
        t_mean = kernels.mean_temperature(t_min, t_max)
        rad_norm = np.clip(sw / _RAD_NORM_SCALE_W, 0.0, 1.0)
        vpd_norm = np.clip(vpd / _VPD_NORM_SCALE_KPA, 0.0, 1.0)
        wind_norm = np.clip(wind / _WIND_NORM_SCALE_MPS, 0.0, 1.0)

        r_net = kernels.net_radiation_proxy(
            sw, albedo=albedo, t_mean_c=t_mean,
            humidity_proxy=humidity,
            absorbed_fraction=cfg.rad_absorbed_fraction,
            longwave_temperature_coef=cfg.longwave_temperature_coef,
            longwave_humidity_coef=cfg.longwave_humidity_coef,
        )
        solar_warm = kernels.solar_warming_support(solar_exp, sw)
        wind_cool = kernels.wind_cooling_support(
            wind, z0, scale_mps=cfg.wind_cooling_scale_mps,
        )
        wet_cool = kernels.wetness_cooling_support(saturation, tow)
        t_surface = kernels.surface_temperature_proxy(
            t_mean,
            radiation_norm=rad_norm,
            solar_exposure=solar_exp,
            wind_cooling=wind_cool,
            wetness_cooling=wet_cool,
            land_cover_modifier=lc_mod,
            b1=cfg.surface_temp_rad_coef,
            b2=cfg.surface_temp_solar_coef,
            b3=cfg.surface_temp_wind_cooling_coef,
            b4=cfg.surface_temp_wetness_cooling_coef,
            b5=cfg.surface_temp_land_cover_coef,
        )

        # warming_rate is per-cell forward-difference of t_surface;
        # compute per group so cells don't bleed into each other.
        warming = self._per_cell_warming_rate(df, t_surface)

        melt = kernels.melt_support(
            t_surface,
            radiation_norm=rad_norm,
            temp_scale_c=cfg.melt_temp_scale_c,
            rad_weight=cfg.melt_rad_weight,
        )
        thaw = kernels.thaw_support(
            t_surface,
            radiation_norm=rad_norm,
            warming_rate_c_per_day=warming,
            temp_scale_c=cfg.thaw_temp_scale_c,
            rad_weight=cfg.thaw_rad_weight,
            warming_weight=cfg.thaw_warming_weight,
        )
        drying = kernels.drying_energy_support(
            radiation_norm=rad_norm, vpd_norm=vpd_norm, wind_norm=wind_norm,
            t_surface_c=t_surface, saturation=saturation,
        )
        evap = kernels.evaporative_demand(net_radiation=r_net, vpd_kpa=vpd)
        et0 = self._reference_et(df, t_mean, t_min, t_max, rad_norm, vpd_norm, wind_norm)
        ft = kernels.freeze_thaw_transition_support(
            t_surface, sigma_c=cfg.freeze_thaw_temp_sigma_c,
        )
        et0_method_code = float(0 if cfg.et0_method == "simplified_linear" else 1)

        # --- assemble outputs ---------------------------------------------
        meta = canonical_metadata_columns(
            n_rows=n, run_id=self.run_id,
            model_version=self.model_version,
            config_version=cfg.config_version,
            source_forcing=source_forcing,
            mode=CANONICAL_MODE_HISTORICAL,
        )
        spatial = self._spatial_block(df)
        dates = df["date"].dt.date.to_numpy()

        def _make(value_cols: dict[str, np.ndarray]) -> pd.DataFrame:
            return pd.DataFrame({**spatial, "date": dates, **value_cols, **meta})

        outputs: dict[str, pd.DataFrame] = {
            "grid_daily_energy_surface_temperature_proxy": _make(
                {"t_surface_c": t_surface, "t_mean_c": t_mean}
            ),
            "grid_daily_energy_net_radiation_proxy": _make(
                {"r_net_w_m2": r_net, "albedo": albedo}
            ),
            "grid_daily_energy_solar_warming_support": _make({"solar_warming": solar_warm}),
            "grid_daily_energy_melt_support": _make({"melt_support": melt}),
            "grid_daily_energy_thaw_support": _make(
                {"thaw_support": thaw, "warming_rate_c_per_day": warming}
            ),
            "grid_daily_energy_drying_energy_support": _make({"drying_energy": drying}),
            "grid_daily_energy_evaporative_demand": _make({"evap_demand_mm_day": evap}),
            "grid_daily_energy_reference_et_proxy": _make(
                {"et0_mm_day": et0, "et0_method": np.full(n, et0_method_code)}
            ),
            "grid_daily_energy_freeze_thaw_transition": _make(
                {"ft_transition_support": ft}
            ),
        }
        logger.info(
            "Energy balance done: %s",
            ", ".join(f"{k}={len(v)}" for k, v in outputs.items()),
        )
        return outputs

    # ------------------------------------------------------------------ helpers

    @staticmethod
    def _validate_inputs(df: pd.DataFrame) -> None:
        missing = [c for c in _REQUIRED_COLS if c not in df.columns]
        if missing:
            raise KeyError(f"forcing missing required columns: {missing}")

    def _fill_optional(self, df: pd.DataFrame) -> pd.DataFrame:
        defaults = {
            "humidity_proxy": 0.5,
            "albedo": self.config.albedo_default,
            "saturation": 0.0,
            "time_of_wetness": 0.0,
            "solar_exposure": 0.0,
            "z0_m": 0.05,
            "land_cover_modifier": 0.0,
            "extraterrestrial_radiation_mj_m2_day": 30.0,
        }
        for col, default in defaults.items():
            if col not in df.columns:
                df[col] = default
            else:
                df[col] = df[col].fillna(default)
        return df

    @staticmethod
    def _per_cell_warming_rate(
        df: pd.DataFrame, t_surface: np.ndarray,
    ) -> np.ndarray:
        out = np.zeros(t_surface.shape, dtype=np.float64)
        for _, idx in df.groupby("h3_index_res9", sort=False).groups.items():
            i = np.asarray(idx)
            if i.size > 1:
                out[i[1:]] = t_surface[i[1:]] - t_surface[i[:-1]]
        return out

    def _reference_et(
        self,
        df: pd.DataFrame,
        t_mean: np.ndarray,
        t_min: np.ndarray,
        t_max: np.ndarray,
        rad_norm: np.ndarray,
        vpd_norm: np.ndarray,
        wind_norm: np.ndarray,
    ) -> np.ndarray:
        if self.config.et0_method == "hargreaves":
            ra = df["extraterrestrial_radiation_mj_m2_day"].to_numpy(dtype=np.float64)
            return kernels.reference_et_hargreaves(
                t_mean_c=t_mean, t_min_c=t_min, t_max_c=t_max,
                extraterrestrial_radiation_mj_m2_day=ra,
            )
        return kernels.reference_et_simplified(
            t_mean_c=t_mean,
            radiation_norm=rad_norm,
            vpd_norm=vpd_norm,
            wind_norm=wind_norm,
            temperature_coef=self.config.et0_temperature_coef,
            radiation_coef=self.config.et0_radiation_coef,
            vpd_coef=self.config.et0_vpd_coef,
            wind_coef=self.config.et0_wind_coef,
        )

    @staticmethod
    def _spatial_block(df: pd.DataFrame) -> dict[str, np.ndarray]:
        n = len(df)
        return {
            "grid_cell_id": df["grid_cell_id"].to_numpy(),
            "hex_id": df["h3_index_res9"].to_numpy(),
            "geometry": np.array([None] * n, dtype=object),
            "centroid_lat": df["centroid_lat"].to_numpy(dtype=np.float64),
            "centroid_lon": df["centroid_lon"].to_numpy(dtype=np.float64),
        }
