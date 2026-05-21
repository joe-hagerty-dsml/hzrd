"""Snow accretion hazard model pipeline."""

from __future__ import annotations

import logging
import uuid

import numpy as np
import pandas as pd
from hazard_platform.foundation.uncertainty.confidence import default_hazard_confidence

from hazard_platform.hazards.snow.config import SnowHazardModelConfig
from hazard_platform.hazards.snow import kernels

logger = logging.getLogger(__name__)


class SnowHazardPipeline:
    """Orchestrates the snow accretion hazard model.

    Sections: validation -> wet snow band -> phase partition ->
    wet snow precipitation -> sticking efficiency -> wetness retention ->
    snow density -> baseline -> temporal ops -> climatology ->
    chronic functional -> hazard index.

    Args:
        config: Snow hazard model configuration.
    """

    def __init__(self, config: SnowHazardModelConfig | None = None) -> None:
        self.config = config or SnowHazardModelConfig()
        self.run_id = str(uuid.uuid4())

    def run(
        self,
        met_df: pd.DataFrame,
        support_df: pd.DataFrame,
        source_forcing: str = "historical",
    ) -> pd.DataFrame:
        """Execute the snow accretion hazard pipeline.

        Args:
            met_df: Meteorological DataFrame with columns:
                h3_index_res9, date, temperature_min_c, temperature_max_c,
                precipitation_mm, relative_humidity_mean_pct, wind_speed_mps.
            support_df: Spatial support with h3_index_res9, grid_cell_id,
                h3_res7, h3_res8, centroid_lat, centroid_lon.
            source_forcing: Forcing source label.

        Returns:
            Complete hazard output DataFrame.
        """
        logger.info("Starting snow hazard pipeline (run_id=%s)", self.run_id)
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

        logger.info("Pipeline complete: %d rows", len(result))
        return result

    def _build_support_lookup(self, support_df: pd.DataFrame) -> dict[str, dict]:
        lookup: dict[str, dict] = {}
        for _, row in support_df.iterrows():
            lookup[row["h3_index_res9"]] = {
                "grid_cell_id": row.get("grid_cell_id", ""),
                "h3_res7": row.get("h3_res7", ""),
                "h3_res8": row.get("h3_res8", ""),
                "centroid_lat": float(row.get("centroid_lat", 0.0) or 0.0),
                "centroid_lon": float(row.get("centroid_lon", 0.0) or 0.0),
            }
        return lookup

    def _process_cell(self, cell: str, cell_met: pd.DataFrame, support: dict) -> pd.DataFrame:
        cfg = self.config
        n = len(cell_met)
        dates = pd.to_datetime(cell_met["date"])

        # Extract arrays
        t_min = cell_met.get("temperature_min_c", pd.Series(np.full(n, -2.0))).values.astype(np.float64)
        t_max = cell_met.get("temperature_max_c", pd.Series(np.full(n, 5.0))).values.astype(np.float64)
        precip = cell_met.get("precipitation_mm", pd.Series(np.zeros(n))).values.astype(np.float64)
        rh = cell_met.get("relative_humidity_mean_pct", pd.Series(np.full(n, 75.0))).values.astype(np.float64)
        wind = cell_met.get("wind_speed_mps", pd.Series(np.full(n, 5.0))).values.astype(np.float64)

        # Validation
        t_min = kernels.validate_temperature(t_min, cfg.validation.temp_min_c, cfg.validation.temp_max_c)
        t_max = kernels.validate_temperature(t_max, cfg.validation.temp_min_c, cfg.validation.temp_max_c)
        swap = t_min > t_max
        if np.any(swap):
            t_min[swap], t_max[swap] = t_max[swap], t_min[swap].copy()
        precip = kernels.validate_precipitation(precip, cfg.validation.precip_max_mm)
        wind = kernels.validate_wind(wind, cfg.validation.wind_max_mps)
        rh = np.clip(np.nan_to_num(rh, nan=50.0), 0.0, 100.0)

        coverage = ~np.isnan(cell_met.get("temperature_min_c", pd.Series(dtype=float)).values)
        t_mean = 0.5 * (t_min + t_max)

        # S3: Wet snow temperature band
        wbc = cfg.wet_snow_band
        wb = kernels.wet_snow_temp_band(t_mean, t_wet=wbc.t_wet_c, sigma=wbc.sigma_c)

        # S4: Phase partition + liquid equivalent
        pc = cfg.phase
        snow_frac = kernels.snow_phase_fraction(t_mean, pc.rain_threshold_c, pc.snow_threshold_c)
        p_liq = kernels.liquid_equivalent(precip, snow_frac, pc.snow_water_ratio)

        # S5: Wet snow precipitation
        p_ws = kernels.wet_snow_precipitation(precip, snow_frac, wb)

        # S6: Sticking efficiency
        sc = cfg.sticking
        eta_stick = kernels.sticking_efficiency(
            wb, rh, wind,
            rh_threshold=sc.rh_threshold_pct,
            wind_optimal=sc.wind_optimal_mps,
            wind_max=sc.wind_max_mps,
        )

        # S7: Wetness retention
        w_ret = kernels.wetness_retention(rh, wb, sc.rh_threshold_pct)

        # S8: Snow density factor
        rho_f = kernels.snow_density_factor(t_mean, rh)

        # S9: Snow accretion baseline
        bc = cfg.baseline
        p_ws_norm = kernels.min_max_normalize(p_ws)
        s_base = kernels.snow_baseline(
            p_ws_norm, eta_stick, w_ret, rho_f,
            bc.w_precip, bc.w_sticking, bc.w_retention, bc.w_density,
        )

        # S10: Temporal operators
        cum_3 = kernels.rolling_sum(s_base, 3)
        cum_7 = kernels.rolling_sum(s_base, 7)
        cum_30 = kernels.rolling_sum(s_base, 30)
        exc_7 = kernels.rolling_exceedance_count(s_base, 7, cfg.temporal.exceedance_threshold)

        # S11: Climatology
        months = dates.dt.month.values.astype(np.int32)
        clim_mean = kernels.monthly_climatology(s_base, months)
        clim_std = kernels.monthly_climatology_std(s_base, months)
        clim_mean_ts = np.array([clim_mean.get(m, 0.0) for m in months])
        s_anom = kernels.anomaly(s_base, months, clim_mean)
        s_anom_norm = kernels.normalized_anomaly(s_anom, months, clim_std)
        pct = kernels.empirical_percentile_rank(s_base)

        # S12: Chronic functional
        d_snow = kernels.chronic_snow_functional(s_base, cfg.chronic.kappa)

        return pd.DataFrame({
            "h3_index_res9": cell,
            "grid_cell_id": support.get("grid_cell_id", ""),
            "h3_res7": support.get("h3_res7", ""),
            "h3_res8": support.get("h3_res8", ""),
            "centroid_lat": support.get("centroid_lat", 0.0),
            "centroid_lon": support.get("centroid_lon", 0.0),
            "date": dates.dt.strftime("%Y-%m-%d"),
            "timestamp": dates,
            "min_temperature": np.round(t_min, 2),
            "max_temperature": np.round(t_max, 2),
            "mean_temperature": np.round(t_mean, 2),
            "precipitation": np.round(precip, 2),
            "humidity": np.round(rh, 1),
            "wind_speed": np.round(wind, 2),
            "wet_snow_temp_band": np.round(wb, 4),
            "snow_fraction": np.round(snow_frac, 4),
            "liquid_equivalent_precipitation": np.round(p_liq, 3),
            "wet_snow_precipitation": np.round(p_ws, 3),
            "sticking_efficiency": np.round(eta_stick, 4),
            "wetness_retention": np.round(w_ret, 4),
            "snow_density_factor": np.round(rho_f, 4),
            "snow_baseline": np.round(s_base, 6),
            "cumulative_snow_exposure_3d": np.round(cum_3, 4),
            "cumulative_snow_exposure_7d": np.round(cum_7, 4),
            "cumulative_snow_exposure_30d": np.round(cum_30, 4),
            "chronic_snow_functional": np.round(d_snow, 4),
            "snow_exceedance_count_7d": np.round(exc_7, 0),
            "snow_climatology_mean": np.round(clim_mean_ts, 6),
            "snow_anomaly": np.round(s_anom, 6),
            "snow_anomaly_normalized": np.round(s_anom_norm, 4),
            "snow_percentile": np.round(pct, 2),
            "coverage_flag": coverage,
        })

    def _apply_global_normalization(self, result: pd.DataFrame) -> pd.DataFrame:
        for col, alias in [
            ("wet_snow_precipitation", "_pws_n"),
            ("sticking_efficiency", "_stick_n"),
            ("wetness_retention", "_ret_n"),
            ("cumulative_snow_exposure_7d", "_cum_n"),
            ("chronic_snow_functional", "_chronic_n"),
            ("snow_anomaly", "_anom_n"),
        ]:
            result[alias] = kernels.min_max_normalize(result[col].values.astype(np.float64))
        return result

    def _compute_hazard_index(self, result: pd.DataFrame) -> pd.DataFrame:
        hi = self.config.hazard_index
        result["snow_hazard_index"] = kernels.snow_hazard_index(
            result["_pws_n"].values, result["_stick_n"].values,
            result["_ret_n"].values, result["_cum_n"].values,
            result["_chronic_n"].values, result["_anom_n"].values,
            d1=hi.d1_precip, d2=hi.d2_sticking, d3=hi.d3_retention,
            d4=hi.d4_cumulative, d5=hi.d5_chronic, d6=hi.d6_anomaly,
            scale=hi.sigmoid_scale, center=hi.sigmoid_center,
        )
        result = result.drop(columns=[
            "_pws_n", "_stick_n", "_ret_n", "_cum_n", "_chronic_n", "_anom_n",
        ])
        result["snow_hazard_index"] = np.round(result["snow_hazard_index"], 6)
        return result

    def run_forecast(
        self, forecast_met_df: pd.DataFrame, support_df: pd.DataFrame,
    ) -> pd.DataFrame:
        """Run pipeline on forecast data."""
        col_map = {
            "forecast_temperature_mean_c": "temperature_mean_c",
            "forecast_precipitation_mm": "precipitation_mm",
            "forecast_humidity_pct": "relative_humidity_mean_pct",
            "forecast_wind_speed_mps": "wind_speed_mps",
            "forecast_valid_time": "date",
        }
        mapped = forecast_met_df.rename(
            columns={k: v for k, v in col_map.items() if k in forecast_met_df.columns},
        )
        # Derive Tmin/Tmax from Tmean if not present
        if "temperature_min_c" not in mapped.columns and "temperature_mean_c" in mapped.columns:
            mapped["temperature_min_c"] = mapped["temperature_mean_c"] - 4.0
            mapped["temperature_max_c"] = mapped["temperature_mean_c"] + 4.0
        return self.run(mapped, support_df, source_forcing="forecast")
