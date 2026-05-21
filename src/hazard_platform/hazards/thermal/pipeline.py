"""Thermal stress hazard model pipeline.

Orchestrates the full computation from daily temperature/radiation/VPD
observations through all physics to produce the thermal hazard output.
"""

from __future__ import annotations

import logging
import uuid

import numpy as np
import pandas as pd
from hazard_platform.foundation.uncertainty.confidence import default_hazard_confidence

from hazard_platform.hazards.thermal.config import ThermalHazardModelConfig
from hazard_platform.hazards.thermal import kernels

logger = logging.getLogger(__name__)


class ThermalHazardPipeline:
    """Orchestrates the thermal stress hazard model.

    Sections:
    1. Validation (S2)
    2. Core derived (S3)
    3. Degree days (S4)
    4. Hot/cold thresholds (S5)
    5. Solar loading (S6)
    6. Thermal cycles (S7)
    7. Baseline favorability (S8)
    8. Temporal operators (S9)
    9. Climatology & anomaly (S10)
    10. Chronic fatigue (S12)
    11. Hazard index (S13)

    Args:
        config: Thermal hazard model configuration.
    """

    def __init__(self, config: ThermalHazardModelConfig | None = None) -> None:
        self.config = config or ThermalHazardModelConfig()
        self.run_id = str(uuid.uuid4())

    def run(
        self,
        met_df: pd.DataFrame,
        support_df: pd.DataFrame,
        source_forcing: str = "historical",
    ) -> pd.DataFrame:
        """Execute the thermal hazard pipeline.

        Args:
            met_df: Meteorological DataFrame with columns:
                h3_index_res9, date, temperature_min_c, temperature_max_c,
                radiation_wm2, vpd_kpa.
            support_df: Spatial support with h3_index_res9, grid_cell_id,
                h3_res7, h3_res8, centroid_lat, centroid_lon.
            source_forcing: Forcing source label.

        Returns:
            Complete hazard output DataFrame.
        """
        logger.info("Starting thermal hazard pipeline (run_id=%s)", self.run_id)
        cfg = self.config

        support_lookup = self._build_support_lookup(support_df)
        cells = met_df["h3_index_res9"].unique()
        logger.info("Processing %d cells", len(cells))

        all_results = []
        for cell in cells:
            cell_met = met_df[met_df["h3_index_res9"] == cell].copy()
            cell_met = cell_met.sort_values("date").reset_index(drop=True)
            if len(cell_met) == 0:
                continue
            support = support_lookup.get(cell)
            if support is None:
                logger.warning("No support for cell %s, skipping", cell)
                continue
            all_results.append(self._process_cell(cell, cell_met, support))

        if not all_results:
            return pd.DataFrame()

        result = pd.concat(all_results, ignore_index=True)
        result = self._apply_global_normalization(result)
        result = self._compute_hazard_index(result)

        result["source_forcing"] = source_forcing
        result["model_version"] = cfg.model_version
        result["config_version"] = "1.0"
        result["run_id"] = self.run_id
        result["processing_timestamp"] = pd.Timestamp.now()
        # Phase 4e: foundation-wired confidence score.
        coverage = (
            result["coverage_flag"].fillna(False).astype(bool).to_numpy()
            if "coverage_flag" in result.columns
            else __import__("numpy").ones(len(result), dtype=bool)
        )
        result["confidence_score"] = default_hazard_confidence(coverage)

        logger.info("Pipeline complete: %d output rows", len(result))
        return result

    def _build_support_lookup(self, support_df: pd.DataFrame) -> dict[str, dict]:
        lookup: dict[str, dict] = {}
        for _, row in support_df.iterrows():
            cell = row["h3_index_res9"]
            lookup[cell] = {
                "grid_cell_id": row.get("grid_cell_id", ""),
                "h3_res7": row.get("h3_res7", ""),
                "h3_res8": row.get("h3_res8", ""),
                "centroid_lat": float(row.get("centroid_lat", 0.0) or 0.0),
                "centroid_lon": float(row.get("centroid_lon", 0.0) or 0.0),
            }
        return lookup

    def _process_cell(
        self, cell: str, cell_met: pd.DataFrame, support: dict,
    ) -> pd.DataFrame:
        cfg = self.config
        n = len(cell_met)
        dates = pd.to_datetime(cell_met["date"])

        # ── Extract arrays ──────────────────────────────────────────
        t_min = cell_met.get("temperature_min_c", pd.Series(np.full(n, 5.0))).values.astype(np.float64)
        t_max = cell_met.get("temperature_max_c", pd.Series(np.full(n, 15.0))).values.astype(np.float64)
        rad = cell_met.get("radiation_wm2", pd.Series(np.full(n, 150.0))).values.astype(np.float64)
        vpd = cell_met.get("vpd_kpa", pd.Series(np.full(n, 1.0))).values.astype(np.float64)

        # ── S2: Validation ──────────────────────────────────────────
        t_min = kernels.validate_temperature(t_min, cfg.validation.temp_min_c, cfg.validation.temp_max_c)
        t_max = kernels.validate_temperature(t_max, cfg.validation.temp_min_c, cfg.validation.temp_max_c)
        # Enforce Tmin <= Tmax
        swap = t_min > t_max
        if np.any(swap):
            t_min[swap], t_max[swap] = t_max[swap], t_min[swap].copy()
        rad = kernels.validate_radiation(rad, cfg.validation.radiation_max_wm2)
        vpd = np.clip(np.nan_to_num(vpd, nan=0.0), 0.0, 10.0)
        coverage = ~np.isnan(cell_met.get("temperature_min_c", pd.Series(dtype=float)).values)

        # ── S3: Core derived ────────────────────────────────────────
        t_mean = kernels.mean_temperature(t_min, t_max)
        delta_t = kernels.diurnal_range(t_min, t_max)

        # ── S4: Degree days ─────────────────────────────────────────
        hdd = kernels.heating_degree_days(t_mean, cfg.degree_day.base_heat_c)
        cdd = kernels.cooling_degree_days(t_mean, cfg.degree_day.base_cool_c)

        # ── S5: Threshold states ────────────────────────────────────
        i_hot = kernels.hot_day_indicator(t_max, cfg.threshold.hot_day_c)
        i_freeze = kernels.freeze_indicator(t_min, cfg.threshold.freeze_c)

        # ── S6: Solar loading ───────────────────────────────────────
        q_solar = kernels.solar_thermal_loading(
            rad, t_mean, vpd,
            w_rad=cfg.solar.w_rad, w_temp=cfg.solar.w_temp, w_vpd=cfg.solar.w_vpd,
        )

        # ── S7: Thermal cycles ──────────────────────────────────────
        ft_cycle = kernels.freeze_thaw_cycle(t_min, t_max, cfg.thermal_cycle.freeze_thaw_threshold_c)

        # ── S8: Baseline favorability ───────────────────────────────
        bl = cfg.baseline
        t_base = kernels.thermal_baseline_favorability(
            kernels._safe_normalize(t_mean),
            kernels._safe_normalize(delta_t),
            q_solar,
            kernels._safe_normalize(cdd),
            kernels._safe_normalize(hdd),
            b1=bl.b1_tmean, b2=bl.b2_diurnal, b3=bl.b3_solar,
            b4=bl.b4_cdd, b5=bl.b5_hdd,
        )

        # ── S9: Temporal operators ──────────────────────────────────
        tmean_30d = kernels.rolling_mean(t_mean, 30)
        cum_30 = kernels.rolling_sum(t_base, 30)
        cum_90 = kernels.rolling_sum(t_base, 90)
        cum_365 = kernels.rolling_sum(t_base, 365)
        hot_30d = kernels.rolling_count_true(i_hot, 30)
        freeze_30d = kernels.rolling_count_true(i_freeze, 30)

        # ── S10: Climatology ────────────────────────────────────────
        months = dates.dt.month.values.astype(np.int32)
        clim_mean = kernels.monthly_climatology(t_mean, months)
        clim_std = kernels.monthly_climatology_std(t_mean, months)
        clim_mean_ts = np.array([clim_mean.get(m, 0.0) for m in months])
        t_anom = kernels.anomaly(t_mean, months, clim_mean)
        t_anom_norm = kernels.normalized_anomaly(t_anom, months, clim_std)
        pct_rank = kernels.empirical_percentile_rank(t_mean)

        # ── S12: Chronic fatigue ────────────────────────────────────
        d_thermal = kernels.chronic_baseline_functional(t_base, cfg.chronic.kappa_baseline)

        # ── Build output ────────────────────────────────────────────
        date_strs = dates.dt.strftime("%Y-%m-%d")

        return pd.DataFrame({
            "h3_index_res9": cell,
            "grid_cell_id": support.get("grid_cell_id", ""),
            "h3_res7": support.get("h3_res7", ""),
            "h3_res8": support.get("h3_res8", ""),
            "centroid_lat": support.get("centroid_lat", 0.0),
            "centroid_lon": support.get("centroid_lon", 0.0),
            "date": date_strs,
            "timestamp": dates,
            "min_temperature": np.round(t_min, 2),
            "max_temperature": np.round(t_max, 2),
            "mean_temperature": np.round(t_mean, 2),
            "diurnal_temperature_range": np.round(delta_t, 2),
            "heating_degree_support": np.round(hdd, 2),
            "cooling_degree_support": np.round(cdd, 2),
            "hot_day_indicator": i_hot,
            "freeze_indicator": i_freeze,
            "solar_thermal_loading": np.round(q_solar, 4),
            "thermal_baseline": np.round(t_base, 6),
            "rolling_mean_temp_30d": np.round(tmean_30d, 2),
            "cumulative_thermal_exposure_30d": np.round(cum_30, 4),
            "cumulative_thermal_exposure_90d": np.round(cum_90, 4),
            "cumulative_thermal_exposure_365d": np.round(cum_365, 4),
            "chronic_thermal_functional": np.round(d_thermal, 4),
            "hot_day_count_30d": np.round(hot_30d, 0),
            "freeze_day_count_30d": np.round(freeze_30d, 0),
            "temperature_climatology_mean": np.round(clim_mean_ts, 2),
            "temperature_anomaly": np.round(t_anom, 2),
            "temperature_anomaly_normalized": np.round(t_anom_norm, 4),
            "temperature_percentile": np.round(pct_rank, 2),
            "coverage_flag": coverage,
        })

    def _apply_global_normalization(self, result: pd.DataFrame) -> pd.DataFrame:
        for col, alias in [
            ("mean_temperature", "_tmean_n"),
            ("diurnal_temperature_range", "_diurnal_n"),
            ("solar_thermal_loading", "_solar_n"),
            ("hot_day_count_30d", "_hot_n"),
            ("freeze_day_count_30d", "_freeze_n"),
            ("cumulative_thermal_exposure_30d", "_cum_n"),
            ("chronic_thermal_functional", "_chronic_n"),
            ("temperature_anomaly", "_anom_n"),
        ]:
            result[alias] = kernels.min_max_normalize(
                result[col].values.astype(np.float64),
            )
        return result

    def _compute_hazard_index(self, result: pd.DataFrame) -> pd.DataFrame:
        hi = self.config.hazard_index
        result["thermal_hazard_index"] = kernels.thermal_hazard_index(
            result["_tmean_n"].values,
            result["_diurnal_n"].values,
            result["_solar_n"].values,
            result["_hot_n"].values,
            result["_freeze_n"].values,
            result["_cum_n"].values,
            result["_chronic_n"].values,
            result["_anom_n"].values,
            c1=hi.c1_tmean, c2=hi.c2_diurnal, c3=hi.c3_solar,
            c4=hi.c4_hot, c5=hi.c5_freeze, c6=hi.c6_cumulative,
            c7=hi.c7_chronic, c8=hi.c8_anomaly,
            scale=hi.sigmoid_scale, center=hi.sigmoid_center,
        )
        result = result.drop(columns=[
            "_tmean_n", "_diurnal_n", "_solar_n", "_hot_n",
            "_freeze_n", "_cum_n", "_chronic_n", "_anom_n",
        ])
        result["thermal_hazard_index"] = np.round(result["thermal_hazard_index"], 6)
        return result

    def run_forecast(
        self, forecast_met_df: pd.DataFrame, support_df: pd.DataFrame,
    ) -> pd.DataFrame:
        """Run pipeline on forecast data."""
        col_map = {
            "forecast_temperature_min_c": "temperature_min_c",
            "forecast_temperature_max_c": "temperature_max_c",
            "forecast_temperature_mean_c": "temperature_mean_c",
            "forecast_radiation_wm2": "radiation_wm2",
            "forecast_vpd_kpa": "vpd_kpa",
            "forecast_valid_time": "date",
        }
        mapped = forecast_met_df.rename(
            columns={k: v for k, v in col_map.items() if k in forecast_met_df.columns},
        )
        return self.run(mapped, support_df, source_forcing="forecast")
