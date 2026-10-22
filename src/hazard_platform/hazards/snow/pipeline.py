"""Snow accretion hazard model pipeline."""

from __future__ import annotations

import logging
import uuid

import numpy as np
from hazard_platform.foundation.numerics import (
    kernels as _numerics,
)
import pandas as pd

from hazard_platform.foundation.temporal import panels as _panels
from hazard_platform.foundation.uncertainty.confidence import default_hazard_confidence
from hazard_platform.hazards.snow import kernels
from hazard_platform.hazards.snow.config import SnowHazardModelConfig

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
        if len(met_df) == 0:
            return pd.DataFrame()
        support_lookup = self._build_support_lookup(support_df)
        met = _panels.sort_for_panels(met_df)
        blocks = _panels.build_cell_panels(
            met,
            max_cells_per_panel=cfg.execution.max_cells_per_panel,
            keep_cells=support_lookup,
        )
        if not blocks:
            return pd.DataFrame()
        logger.info(
            "Processing %d cells in %d panel(s)",
            sum(b.n_cells for b in blocks), len(blocks),
        )

        all_results = [
            self._process_panel(block, met, support_lookup) for block in blocks
        ]
        if not all_results:
            return pd.DataFrame()

        result = (
            all_results[0]
            if len(all_results) == 1
            else _panels.restore_panel_order(
                pd.concat(all_results, ignore_index=True),
            )
        )
        if len(all_results) == 1:
            result = result.drop(columns=["_panel_cell_rank"])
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

    def _process_panel(
        self,
        panel: _panels.CellPanel,
        met: pd.DataFrame,
        support_lookup: dict[str, dict],
    ) -> pd.DataFrame:
        """Run every section for a whole ``(n_cells, n_days)`` panel.

        Each kernel below is the call the per-cell version made, handed a
        2-D panel instead of a 1-D series: elementwise kernels broadcast,
        rolling kernels reduce along the time (last) axis, and the
        climatology kernels have explicit ``*_panel`` counterparts.
        ``min_max_normalize`` is given ``axis=-1`` so each cell is still
        normalized against its own range rather than the panel's.
        """
        cfg = self.config
        n_cells, n_days = panel.n_cells, panel.n_days
        shape = (n_cells, n_days)

        def _met(name: str, default: float) -> np.ndarray:
            if name in met.columns:
                return panel.gather(met[name].to_numpy(dtype=np.float64))
            return np.full(shape, default, dtype=np.float64)

        # Extract arrays
        t_min = _met("temperature_min_c", -2.0)
        t_max = _met("temperature_max_c", 5.0)
        precip = _met("precipitation_mm", 0.0)
        rh = _met("relative_humidity_mean_pct", 75.0)
        wind = _met("wind_speed_mps", 5.0)

        # Validation
        t_min = kernels.validate_temperature(
            t_min, cfg.validation.temp_min_c, cfg.validation.temp_max_c,
        )
        t_max = kernels.validate_temperature(
            t_max, cfg.validation.temp_min_c, cfg.validation.temp_max_c,
        )
        # NaN comparisons are False, so NaN pairs are left alone exactly
        # as the per-cell version left them.
        swap = t_min > t_max
        if np.any(swap):
            t_min, t_max = np.where(swap, t_max, t_min), np.where(swap, t_min, t_max)
        precip = kernels.validate_precipitation(precip, cfg.validation.precip_max_mm)
        wind = kernels.validate_wind(wind, cfg.validation.wind_max_mps)
        rh = np.clip(np.nan_to_num(rh, nan=50.0), 0.0, 100.0)

        # Coverage reflects the raw observation, before validation
        # substitutes anything, so it is read straight off the frame.
        if "temperature_min_c" not in met.columns:
            raise ValueError(
                "met_df must provide 'temperature_min_c' to derive coverage_flag",
            )
        coverage = ~np.isnan(
            panel.gather(met["temperature_min_c"].to_numpy(dtype=np.float64)),
        )
        t_mean = 0.5 * (t_min + t_max)

        # S3: Wet snow temperature band
        wbc = cfg.wet_snow_band
        wb = kernels.wet_snow_temp_band(t_mean, t_wet=wbc.t_wet_c, sigma=wbc.sigma_c)

        # S4: Phase partition + liquid equivalent
        #
        # TWO PARTITIONS, DELIBERATELY. They answer different questions and
        # the right temperature differs.
        #
        # ``snow_frac`` on the daily MEAN is the bulk partition: how much of
        # the day's precipitation fell as liquid. That is what the runoff
        # quantity below needs, and the mean is the better bulk estimator -
        # a day averaging +5 C with a -1 C minimum is mostly rain.
        #
        # ``snow_frac_occurrence`` on the daily MINIMUM answers whether snow
        # was possible AT ALL, which is what a load term needs. The minimum
        # is the bound: a day averaging +4 C with a -1 C minimum can snow
        # heavily, and the mean-based partition calls that zero snow.
        #
        # Measured, the distinction is worth +0.0387 AUC - the mean-based
        # SWE term scores 0.9076 against the minimum-based 0.9463, because
        # the mean version is identically zero above +2 C and so blind to
        # the 9 % of reported events that occur warmer. The runoff
        # partition is left on the mean because nothing measured here
        # speaks to it.
        pc = cfg.phase
        snow_frac = kernels.snow_phase_fraction(
            t_mean, pc.rain_threshold_c, pc.snow_threshold_c,
        )
        snow_frac_occurrence = kernels.snow_phase_fraction(
            t_min, pc.rain_threshold_c, pc.snow_threshold_c,
        )
        p_liq = kernels.liquid_equivalent(precip, snow_frac, pc.snow_water_ratio)

        # S4b: Snow water equivalent - the LOAD that fell, ungated by the
        # wet-snow band. See kernels.snow_water_equivalent for why the band
        # must not appear here.
        swe = kernels.snow_water_equivalent(precip, snow_frac_occurrence)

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
        p_ws_norm = kernels.min_max_normalize(p_ws, axis=-1)
        s_base = kernels.snow_baseline(
            p_ws_norm, eta_stick, w_ret, rho_f,
            bc.w_precip, bc.w_sticking, bc.w_retention, bc.w_density,
        )

        # S10: Temporal operators
        # Partial windows during spin-up: a plain trailing window is NaN
        # for its first k-1 days, the composite index reads that as zero,
        # and the index then STEPS on the day the window fills.
        cum_3 = kernels.rolling_sum_partial(s_base, 3)
        cum_7 = kernels.rolling_sum_partial(s_base, 7)
        cum_30 = kernels.rolling_sum_partial(s_base, 30)
        exc_7 = kernels.rolling_exceedance_count_partial(
            s_base, 7, cfg.temporal.exceedance_threshold,
        )

        # S11: Climatology. Every cell in a panel shares one date axis,
        # so the month vector is shared too.
        months = panel.dates.month.to_numpy().astype(np.int32)
        clim_mean = kernels.monthly_climatology_panel(s_base, months)
        clim_std = kernels.monthly_climatology_std_panel(s_base, months)
        clim_mean_ts = kernels.monthly_climatology_series_panel(clim_mean, months)
        s_anom = kernels.anomaly_panel(s_base, months, clim_mean)
        s_anom_norm = kernels.normalized_anomaly_panel(s_anom, months, clim_std)
        pct = kernels.empirical_percentile_rank_panel(s_base)

        # S12: Chronic functional
        d_snow = kernels.chronic_snow_functional(s_base, cfg.chronic.kappa)

        flat = panel.flatten
        support = [support_lookup[c] for c in panel.cells]

        def cell_col(key: str, default: object) -> np.ndarray:
            return np.repeat(
                np.array([s.get(key, default) for s in support]), n_days,
            )

        return pd.DataFrame({
            "h3_index_res9": np.repeat(panel.cells, n_days),
            "grid_cell_id": cell_col("grid_cell_id", ""),
            "h3_res7": cell_col("h3_res7", ""),
            "h3_res8": cell_col("h3_res8", ""),
            "centroid_lat": cell_col("centroid_lat", 0.0),
            "centroid_lon": cell_col("centroid_lon", 0.0),
            "date": np.tile(panel.dates.strftime("%Y-%m-%d").to_numpy(), n_cells),
            "timestamp": np.tile(panel.dates.to_numpy(), n_cells),
            "min_temperature": np.round(flat(t_min), 2),
            "max_temperature": np.round(flat(t_max), 2),
            "mean_temperature": np.round(flat(t_mean), 2),
            "precipitation": np.round(flat(precip), 2),
            "humidity": np.round(flat(rh), 1),
            "wind_speed": np.round(flat(wind), 2),
            "wet_snow_temp_band": np.round(flat(wb), 4),
            "snow_fraction": np.round(flat(snow_frac), 4),
            "liquid_equivalent_precipitation": np.round(flat(p_liq), 3),
            "wet_snow_precipitation": np.round(flat(p_ws), 3),
            "sticking_efficiency": np.round(flat(eta_stick), 4),
            "wetness_retention": np.round(flat(w_ret), 4),
            "snow_density_factor": np.round(flat(rho_f), 4),
            "snow_baseline": np.round(flat(s_base), 6),
            "cumulative_snow_exposure_3d": np.round(flat(cum_3), 4),
            "cumulative_snow_exposure_7d": np.round(flat(cum_7), 4),
            "cumulative_snow_exposure_30d": np.round(flat(cum_30), 4),
            "chronic_snow_functional": np.round(flat(d_snow), 4),
            "snow_exceedance_count_7d": np.round(flat(exc_7), 0),
            "snow_climatology_mean": np.round(flat(clim_mean_ts), 6),
            "snow_anomaly": np.round(flat(s_anom), 6),
            "snow_anomaly_normalized": np.round(flat(s_anom_norm), 4),
            "snow_percentile": np.round(flat(pct), 2),
            "snow_fraction_occurrence": np.round(flat(snow_frac_occurrence), 4),
            "snow_water_equivalent_mm": np.round(flat(swe), 3),
            "coverage_flag": flat(coverage).astype(bool),
            "_panel_cell_rank": np.repeat(panel.cell_rank, n_days),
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


        # FIXED REFERENCE for the index term, not this run's
        # extremes. min-max made the index a statement about the
        # call rather than the world: not comparable between places
        # or runs, and depressing every pooled validation number.
        # See foundation.numerics.kernels.normalize_to_reference.
        result["_swe_n"] = _numerics.normalize_to_reference(
            result["snow_water_equivalent_mm"].values.astype(np.float64),
            self.config.normalisation.swe_reference_mm,
            label="snow SWE",
        )
        return result

    def _compute_hazard_index(self, result: pd.DataFrame) -> pd.DataFrame:
        hi = self.config.hazard_index
        result["snow_hazard_index"] = kernels.snow_hazard_index(
            result["_pws_n"].values, result["_stick_n"].values,
            result["_ret_n"].values, result["_cum_n"].values,
            result["_chronic_n"].values, result["_anom_n"].values,
            swe_n=result["_swe_n"].values,
            d1=hi.d1_precip, d2=hi.d2_sticking, d3=hi.d3_retention,
            d4=hi.d4_cumulative, d5=hi.d5_chronic, d6=hi.d6_anomaly,
            d0=hi.d0_swe,
            scale=hi.sigmoid_scale, center=hi.sigmoid_center,
        )
        result = result.drop(columns=[
            "_pws_n", "_stick_n", "_ret_n", "_cum_n", "_chronic_n",
            "_anom_n", "_swe_n",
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
