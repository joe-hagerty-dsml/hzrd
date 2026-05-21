"""Atmospheric corrosion hazard model pipeline.

Orchestrates the full computation from daily chemistry/meteorological
observations + coastal support data through all physics transformations
to produce the final corrosion hazard output table.
"""

from __future__ import annotations

import logging
import uuid

import numpy as np
import pandas as pd
from hazard_platform.foundation.uncertainty.confidence import default_hazard_confidence

from hazard_platform.hazards.corrosion.config import CorrosionHazardModelConfig
from hazard_platform.hazards.corrosion import kernels

logger = logging.getLogger(__name__)


class CorrosionHazardPipeline:
    """Orchestrates the atmospheric corrosion hazard model computation.

    Executes the complete physics pipeline on per-cell daily time series:
    1. Data quality validation (Section 2)
    2. Time-of-wetness (Section 3)
    3. Chloride loading (Section 4)
    4. Sulfur loading (Section 5)
    5. Marine enhancement (Section 6)
    6. Wet-dry cycling (Section 7)
    7. Temperature modulation (Section 8)
    8. Corrosion baseline (Section 9)
    9. Cumulative exposure (Section 10)
    10. Climatology and anomaly (Section 11)
    11. Chronic corrosion functional (Section 13)
    12. Hazard index (Section 14)

    Args:
        config: Corrosion hazard model configuration.
    """

    def __init__(self, config: CorrosionHazardModelConfig | None = None) -> None:
        self.config = config or CorrosionHazardModelConfig()
        self.run_id = str(uuid.uuid4())

    def run(
        self,
        met_df: pd.DataFrame,
        chem_df: pd.DataFrame,
        support_df: pd.DataFrame,
        source_forcing: str = "historical",
    ) -> pd.DataFrame:
        """Execute the full atmospheric corrosion hazard pipeline.

        Args:
            met_df: Meteorological DataFrame with columns:
                h3_index_res9, date, relative_humidity_mean_pct,
                relative_humidity_max_pct, precipitation_mm,
                temperature_mean_c, radiation_wm2.
            chem_df: Chemistry DataFrame with columns:
                h3_index_res9, date, chloride_dry_mg_m2_day,
                chloride_wet_mg_m2_day, chloride_total_mg_m2_day,
                chloride_concentration_mg_l, sulfur_dry_mg_m2_day,
                sulfur_nitrogen_wet_mg_m2_day.
            support_df: Coastal/marine support DataFrame with columns:
                h3_index_res9, marine_exposure_index,
                h3_res7, h3_res8, centroid_lat, centroid_lon.
            source_forcing: Forcing source label for metadata.

        Returns:
            Complete hazard output DataFrame matching grid_daily_corrosion.
        """
        logger.info("Starting corrosion hazard pipeline (run_id=%s)", self.run_id)
        cfg = self.config

        support_lookup = self._build_support_lookup(support_df)
        cells = met_df["h3_index_res9"].unique()
        logger.info("Processing %d cells", len(cells))

        all_results = []

        for cell in cells:
            cell_met = met_df[met_df["h3_index_res9"] == cell].copy()
            cell_met = cell_met.sort_values("date").reset_index(drop=True)

            cell_chem = chem_df[chem_df["h3_index_res9"] == cell].copy()
            cell_chem = cell_chem.sort_values("date").reset_index(drop=True)

            if len(cell_met) == 0:
                continue

            support = support_lookup.get(cell)
            if support is None:
                logger.warning("No support data for cell %s, skipping", cell)
                continue

            cell_result = self._process_cell(cell, cell_met, cell_chem, support)
            all_results.append(cell_result)

        if not all_results:
            logger.warning("No results produced")
            return pd.DataFrame()

        result = pd.concat(all_results, ignore_index=True)

        # Global normalization + hazard index
        result = self._apply_global_normalization(result)
        result = self._compute_hazard_index(result)

        # Metadata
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

    def _build_support_lookup(
        self, support_df: pd.DataFrame,
    ) -> dict[str, dict]:
        """Build a cell-keyed lookup from the support DataFrame."""
        lookup: dict[str, dict] = {}
        for _, row in support_df.iterrows():
            cell = row["h3_index_res9"]
            lookup[cell] = {
                "marine_exposure_index": float(row.get("marine_exposure_index", 0.0) or 0.0),
                "grid_cell_id": row.get("grid_cell_id", ""),
                "h3_res7": row.get("h3_res7", ""),
                "h3_res8": row.get("h3_res8", ""),
                "centroid_lat": float(row.get("centroid_lat", 0.0) or 0.0),
                "centroid_lon": float(row.get("centroid_lon", 0.0) or 0.0),
            }
        return lookup

    def _process_cell(
        self,
        cell: str,
        cell_met: pd.DataFrame,
        cell_chem: pd.DataFrame,
        support: dict,
    ) -> pd.DataFrame:
        """Process a single cell through all physics steps."""
        cfg = self.config
        n = len(cell_met)

        # ── Extract met arrays ──────────────────────────────────────
        rh_mean = cell_met.get(
            "relative_humidity_mean_pct",
            pd.Series(np.full(n, 70.0)),
        ).values.astype(np.float64)
        rh_max = cell_met.get(
            "relative_humidity_max_pct",
            pd.Series(rh_mean + 10.0),
        ).values.astype(np.float64)
        precip = cell_met.get(
            "precipitation_mm",
            pd.Series(np.zeros(n)),
        ).values.astype(np.float64)
        temp_mean = cell_met.get(
            "temperature_mean_c",
            pd.Series(np.full(n, 15.0)),
        ).values.astype(np.float64)
        dates = pd.to_datetime(cell_met["date"])

        # ── Extract chemistry arrays (join on date if needed) ───────
        if len(cell_chem) > 0 and "date" in cell_chem.columns:
            merged = cell_met[["date"]].merge(cell_chem, on="date", how="left")
        else:
            merged = pd.DataFrame(index=cell_met.index)

        cl_dry = merged.get(
            "chloride_dry_mg_m2_day",
            pd.Series(np.zeros(n)),
        ).fillna(0.0).values.astype(np.float64)
        cl_wet = merged.get(
            "chloride_wet_mg_m2_day",
            pd.Series(np.zeros(n)),
        ).fillna(0.0).values.astype(np.float64)
        cl_total = merged.get(
            "chloride_total_mg_m2_day",
            pd.Series(cl_dry + cl_wet),
        ).fillna(0.0).values.astype(np.float64)
        cl_conc = merged.get(
            "chloride_concentration_mg_l",
            pd.Series(np.zeros(n)),
        ).fillna(0.0).values.astype(np.float64)
        s_dry = merged.get(
            "sulfur_dry_mg_m2_day",
            pd.Series(np.zeros(n)),
        ).fillna(0.0).values.astype(np.float64)
        sn_wet = merged.get(
            "sulfur_nitrogen_wet_mg_m2_day",
            pd.Series(np.zeros(n)),
        ).fillna(0.0).values.astype(np.float64)

        # ── Section 2: Validation ───────────────────────────────────
        cl_dry, cov_cl = kernels.validate_deposition(
            cl_dry, cfg.validation.deposition_max_mg_m2_day,
        )
        cl_wet, _ = kernels.validate_deposition(
            cl_wet, cfg.validation.deposition_max_mg_m2_day,
        )
        cl_total, _ = kernels.validate_deposition(
            cl_total, cfg.validation.deposition_max_mg_m2_day,
        )
        s_dry, _ = kernels.validate_deposition(
            s_dry, cfg.validation.deposition_max_mg_m2_day,
        )
        sn_wet, _ = kernels.validate_deposition(
            sn_wet, cfg.validation.deposition_max_mg_m2_day,
        )
        rh_clean = kernels.validate_humidity(rh_mean)
        rh_max_clean = kernels.validate_humidity(rh_max)
        temp_clean = kernels.validate_temperature(
            temp_mean, cfg.validation.temp_min_c, cfg.validation.temp_max_c,
        )
        precip_clean = kernels.validate_precipitation(
            precip, cfg.validation.precip_max_mm,
        )

        # ── Section 3: Time-of-wetness ──────────────────────────────
        tow_cfg = cfg.tow
        tow = kernels.time_of_wetness_daily(
            rh_clean, rh_max_clean, precip_clean, temp_clean,
            rh_wet=tow_cfg.rh_wet_threshold_pct,
            rh_dry=tow_cfg.rh_dry_threshold_pct,
            precip_wet=tow_cfg.precip_wet_threshold_mm,
            frozen_penalty=tow_cfg.frozen_penalty,
            hum_weight=tow_cfg.humidity_weight,
            dew_boost=tow_cfg.dew_boost,
            max_precip_contrib=tow_cfg.max_precip_contribution,
        )
        tow_mean_30d = kernels.tow_rolling_norm(tow, 30)

        # ── Section 4: Chloride loading ─────────────────────────────
        cl_cfg = cfg.chloride
        cl_load = kernels.chloride_loading(
            cl_dry, cl_wet, cl_total, cl_conc,
            w_dry=cl_cfg.w_dry, w_wet=cl_cfg.w_wet,
            w_total=cl_cfg.w_total, w_conc=cl_cfg.w_conc,
        )

        # ── Section 5: Sulfur loading ───────────────────────────────
        s_cfg = cfg.sulfur
        s_load = kernels.sulfur_loading(
            s_dry, sn_wet, w_dry=s_cfg.w_dry, w_wet=s_cfg.w_wet,
        )

        # ── Section 6: Marine enhancement ───────────────────────────
        marine_exp = support["marine_exposure_index"]
        cl_marine = kernels.marine_enhanced_chloride(
            cl_load, marine_exp, alpha=cfg.marine.alpha,
        )

        # ── Section 7: Wet-dry cycling ──────────────────────────────
        wetness_ind = kernels.wetness_indicator(
            rh_clean, precip_clean, temp_clean,
            rh_wet=tow_cfg.rh_wet_threshold_pct,
            precip_wet=tow_cfg.precip_wet_threshold_mm,
        )
        wd_cycles = kernels.wet_dry_cycle_count(
            wetness_ind, window=cfg.wet_dry.cycle_window_days,
        )

        # ── Section 8: Temperature modulation ───────────────────────
        t_cfg = cfg.temperature
        f_temp = kernels.temperature_factor(
            temp_clean,
            gamma=t_cfg.gamma, t_ref=t_cfg.t_ref_c,
            t_floor=t_cfg.t_floor_c, t_ceiling=t_cfg.t_ceiling_c,
        )

        # ── Section 9: Corrosion baseline ───────────────────────────
        c_base = kernels.corrosion_baseline(tow, cl_marine, s_load, f_temp)

        # ── Section 10: Cumulative exposure ─────────────────────────
        cum_30 = kernels.rolling_cumulative_exposure(c_base, 30)
        cum_90 = kernels.rolling_cumulative_exposure(c_base, 90)
        cum_365 = kernels.rolling_cumulative_exposure(c_base, 365)

        # ── Section 11: Climatology + anomaly ───────────────────────
        months = dates.dt.month.values.astype(np.int32)
        clim_mean = kernels.monthly_climatology(c_base, months)
        clim_std = kernels.monthly_climatology_std(c_base, months)
        clim_mean_ts = np.array([clim_mean.get(m, 0.0) for m in months])
        corr_anom = kernels.anomaly(c_base, months, clim_mean)
        corr_anom_norm = kernels.normalized_anomaly(corr_anom, months, clim_std)
        pct_rank = kernels.empirical_percentile_rank(c_base)

        # ── Section 13: Chronic functional ──────────────────────────
        d_corr = kernels.chronic_corrosion_functional(
            c_base, kappa=cfg.chronic.kappa,
        )

        # ── Build output ────────────────────────────────────────────
        date_strs = dates.dt.strftime("%Y-%m-%d")

        out = pd.DataFrame({
            "h3_index_res9": cell,
            "grid_cell_id": support.get("grid_cell_id", ""),
            "h3_res7": support.get("h3_res7", ""),
            "h3_res8": support.get("h3_res8", ""),
            "centroid_lat": support.get("centroid_lat", 0.0),
            "centroid_lon": support.get("centroid_lon", 0.0),
            "date": date_strs,
            "timestamp": dates,
            # Core chemistry / wetness
            "chloride_loading": np.round(cl_load, 4),
            "sulfur_loading": np.round(s_load, 4),
            "marine_chloride_loading": np.round(cl_marine, 4),
            "time_of_wetness": np.round(tow, 4),
            "wet_dry_cycles": np.round(wd_cycles, 1),
            "temperature_factor": np.round(f_temp, 4),
            "corrosion_baseline": np.round(c_base, 6),
            # Temporal
            "tow_rolling_mean_30d": np.round(tow_mean_30d, 4),
            "cumulative_corrosion_exposure_30d": np.round(cum_30, 4),
            "cumulative_corrosion_exposure_90d": np.round(cum_90, 4),
            "cumulative_corrosion_exposure_365d": np.round(cum_365, 4),
            "chronic_corrosion_functional": np.round(d_corr, 4),
            # Climatology
            "corrosion_climatology_mean": np.round(clim_mean_ts, 6),
            "corrosion_anomaly": np.round(corr_anom, 6),
            "corrosion_anomaly_normalized": np.round(corr_anom_norm, 4),
            "corrosion_percentile": np.round(pct_rank, 2),
            # Support
            "marine_exposure_index": float(marine_exp),
            # Coverage
            "coverage_flag": cov_cl,
        })

        return out

    def _apply_global_normalization(self, result: pd.DataFrame) -> pd.DataFrame:
        """Apply min-max normalization across all cells/times."""
        for col, alias in [
            ("time_of_wetness", "_tow_norm"),
            ("marine_chloride_loading", "_cl_norm"),
            ("sulfur_loading", "_s_norm"),
            ("wet_dry_cycles", "_wd_norm"),
            ("cumulative_corrosion_exposure_30d", "_cum_norm"),
            ("chronic_corrosion_functional", "_chronic_norm"),
            ("corrosion_anomaly", "_anom_norm"),
        ]:
            result[alias] = kernels.min_max_normalize(
                result[col].values.astype(np.float64),
            )
        return result

    def _compute_hazard_index(self, result: pd.DataFrame) -> pd.DataFrame:
        """Compute composite corrosion hazard index (Section 14)."""
        hi = self.config.hazard_index
        result["corrosion_hazard_index"] = kernels.corrosion_hazard_index(
            result["_tow_norm"].values,
            result["_cl_norm"].values,
            result["_s_norm"].values,
            result["_wd_norm"].values,
            result["_cum_norm"].values,
            result["_chronic_norm"].values,
            result["_anom_norm"].values,
            c1=hi.c1_tow, c2=hi.c2_chloride, c3=hi.c3_sulfur,
            c4=hi.c4_wet_dry, c5=hi.c5_cumulative, c6=hi.c6_chronic,
            c7=hi.c7_anomaly,
            scale=hi.sigmoid_scale, center=hi.sigmoid_center,
        )

        result = result.drop(columns=[
            "_tow_norm", "_cl_norm", "_s_norm", "_wd_norm",
            "_cum_norm", "_chronic_norm", "_anom_norm",
        ])

        result["corrosion_hazard_index"] = np.round(
            result["corrosion_hazard_index"], 6,
        )
        return result

    def run_forecast(
        self,
        forecast_met_df: pd.DataFrame,
        forecast_chem_df: pd.DataFrame | None,
        support_df: pd.DataFrame,
    ) -> pd.DataFrame:
        """Apply the pipeline to forecast data.

        Chemistry terms persist from latest analyzed state if no
        forecast chemistry is available.

        Args:
            forecast_met_df: Forecast met DataFrame with forecast_valid_time,
                forecast columns renamed or mapped.
            forecast_chem_df: Optional forecast chemistry DataFrame.
                If None, chemistry persists as zeros.
            support_df: Support DataFrame.

        Returns:
            Hazard output for forecast period.
        """
        # Map forecast columns to standard names
        col_map = {
            "forecast_precipitation_mm": "precipitation_mm",
            "forecast_humidity_pct": "relative_humidity_mean_pct",
            "forecast_temperature_mean_c": "temperature_mean_c",
            "forecast_valid_time": "date",
        }
        mapped_met = forecast_met_df.rename(
            columns={k: v for k, v in col_map.items() if k in forecast_met_df.columns},
        )

        if forecast_chem_df is None:
            # Create empty chemistry DataFrame matching met dates/cells
            forecast_chem_df = pd.DataFrame({
                "h3_index_res9": mapped_met["h3_index_res9"],
                "date": mapped_met["date"],
            })

        return self.run(mapped_met, forecast_chem_df, support_df, source_forcing="forecast")
