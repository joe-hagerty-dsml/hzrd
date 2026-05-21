"""Soil saturation hazard model pipeline.

Orchestrates the full computation from daily meteorological observations +
soil/terrain support data through all physics transformations to produce
the final saturation hazard output table.
"""

from __future__ import annotations

import datetime
import logging
import uuid

import numpy as np
import pandas as pd

from hazard_platform.foundation.hydrology import kernels as _hydro_kernels
from hazard_platform.foundation.uncertainty.confidence import default_hazard_confidence
from hazard_platform.hazards.soil.config import SoilHazardModelConfig
from hazard_platform.hazards.soil import kernels

logger = logging.getLogger(__name__)


class SoilHazardPipeline:
    """Orchestrates the soil saturation hazard model computation.

    Executes the complete physics pipeline on per-cell daily time series:
    1. Data quality validation (Section 2)
    2. Effective precipitation (Section 3)
    3. Evapotranspiration estimation (Section 4)
    4. Soil water balance (Section 5)
    5. Lateral redistribution adjustment (Section 6)
    6. Temporal operators (Section 7)
    7. Threshold exceedance (Section 8)
    8. Climatology (Section 9)
    9. Anomaly (Section 10)
    10. Normalization (Section 11)
    11. Hazard index (Section 12)

    Args:
        config: Soil hazard model configuration.
    """

    def __init__(self, config: SoilHazardModelConfig | None = None) -> None:
        self.config = config or SoilHazardModelConfig()
        self.run_id = str(uuid.uuid4())

    def run(
        self,
        met_df: pd.DataFrame,
        support_df: pd.DataFrame,
    ) -> pd.DataFrame:
        """Execute the full soil saturation hazard pipeline.

        Args:
            met_df: Meteorological DataFrame with columns:
                h3_index_res9, date, precipitation_mm,
                temperature_min_c, temperature_max_c, temperature_mean_c,
                radiation_wm2 (optional).
            support_df: Soil/terrain support DataFrame with columns:
                h3_index_res9, runoff_coefficient, infiltration_capacity_mm_hr,
                drainage_factor, storage_capacity_mm, surface_wetness_index,
                lateral_redistribution_factor, h3_res7, h3_res8,
                centroid_lat, centroid_lon.

        Returns:
            Complete hazard output DataFrame matching grid_daily_soil_saturation.
        """
        logger.info("Starting soil hazard pipeline (run_id=%s)", self.run_id)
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
                logger.warning("No support data for cell %s, skipping", cell)
                continue

            cell_result = self._process_cell(cell, cell_met, support)
            all_results.append(cell_result)

        if not all_results:
            logger.warning("No results produced")
            return pd.DataFrame()

        result = pd.concat(all_results, ignore_index=True)

        # Section 11 — Global normalization (across all cells/times)
        result = self._apply_global_normalization(result)

        # Section 12 — Hazard index
        result = self._compute_hazard_index(result)

        # Add metadata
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
    ) -> dict[str, dict[str, float]]:
        """Build a cell-keyed lookup from the support DataFrame."""
        lookup: dict[str, dict[str, float]] = {}
        for _, row in support_df.iterrows():
            cell = row["h3_index_res9"]
            lookup[cell] = {
                "runoff_coefficient": float(row.get("runoff_coefficient", 0.3) or 0.3),
                "infiltration_capacity_mm_hr": float(row.get("infiltration_capacity_mm_hr", 10.0) or 10.0),
                "drainage_factor": float(row.get("drainage_factor", 0.5) or 0.5),
                "storage_capacity_mm": float(row.get("storage_capacity_mm", 100.0) or 100.0),
                "surface_wetness_index": float(row.get("surface_wetness_index", 0.3) or 0.3),
                "lateral_redistribution_factor": float(row.get("lateral_redistribution_factor", 0.2) or 0.2),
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
        support: dict[str, float],
    ) -> pd.DataFrame:
        """Process a single cell's time series through all physics steps.

        Args:
            cell: H3 cell index.
            cell_met: Meteorological data for this cell, sorted by date.
            support: Support data dict for this cell.

        Returns:
            DataFrame with all computed columns for this cell.
        """
        cfg = self.config

        # Extract arrays
        precip_raw = cell_met["precipitation_mm"].values.astype(np.float64)
        t_min = cell_met.get("temperature_min_c", cell_met.get("temperature_mean_c", pd.Series(dtype=float)))
        t_max = cell_met.get("temperature_max_c", cell_met.get("temperature_mean_c", pd.Series(dtype=float)))
        t_mean = cell_met["temperature_mean_c"].values.astype(np.float64)
        t_min_arr = t_min.values.astype(np.float64) if hasattr(t_min, 'values') else np.full_like(t_mean, t_mean)
        t_max_arr = t_max.values.astype(np.float64) if hasattr(t_max, 'values') else np.full_like(t_mean, t_mean)

        ra = cell_met["radiation_wm2"].values.astype(np.float64) if "radiation_wm2" in cell_met.columns else np.full(len(cell_met), cfg.et.ra_default_wm2)
        dates = pd.to_datetime(cell_met["date"])

        # --- Section 2: Validation ---
        precip, coverage = kernels.validate_precipitation(
            precip_raw, cfg.validation.precip_max_mm,
        )
        t_mean_clean = kernels.validate_temperature(
            t_mean, cfg.validation.temp_min_c, cfg.validation.temp_max_c,
        )
        t_min_clean = kernels.validate_temperature(
            t_min_arr, cfg.validation.temp_min_c, cfg.validation.temp_max_c,
        )
        t_max_clean = kernels.validate_temperature(
            t_max_arr, cfg.validation.temp_min_c, cfg.validation.temp_max_c,
        )

        # --- Section 3: Effective precipitation ---
        runoff_c = support["runoff_coefficient"]
        infil_cap = support["infiltration_capacity_mm_hr"]
        p_eff = kernels.effective_precipitation(
            precip,
            np.full_like(precip, runoff_c),
            np.full_like(precip, infil_cap),
        )

        # --- Section 4: ET estimation ---
        et = kernels.hargreaves_et(
            t_min_clean, t_max_clean, t_mean_clean, ra,
            coeff=cfg.et.hargreaves_coeff,
            exponent=cfg.et.hargreaves_exponent,
            offset=cfg.et.temp_offset_c,
            et_min=cfg.et.et_min_mm,
            et_max=cfg.et.et_max_mm,
        )

        # --- Section 5: Water balance (foundation.hydrology) ---
        # Daily storage evolution driven by the foundation hydrology
        # kernels. Replaces the deprecated Brooks-Corey
        # ``kernels.run_water_balance``: drainage is now field-capacity-
        # based (``D = k_drain * max(0, S - FC)``) rather than ``θ^β``,
        # and infiltration is explicitly capped by remaining storage
        # via :func:`foundation.hydrology.kernels.actual_infiltration`.
        storage_cap = support["storage_capacity_mm"]
        wb_cfg = cfg.water_balance
        infil_cap_daily = support["infiltration_capacity_mm_hr"] * 24.0
        field_capacity_mm = storage_cap * cfg.threshold.field_capacity_fraction

        n = len(precip)
        soil_moisture = np.zeros(n, dtype=np.float64)
        theta = np.zeros(n, dtype=np.float64)
        drainage = np.zeros(n, dtype=np.float64)
        actual_et = np.zeros(n, dtype=np.float64)
        s_prev = storage_cap * wb_cfg.initial_saturation_fraction
        cap_arr = np.array([storage_cap], dtype=np.float64)
        fc_arr = np.array([field_capacity_mm], dtype=np.float64)
        for t in range(n):
            s_prev_arr = np.array([s_prev], dtype=np.float64)
            sat_prev = _hydro_kernels.soil_saturation(s_prev_arr, cap_arr)[0]
            # ET reduced by current saturation (water-stress).
            et_a = _hydro_kernels.actual_evapotranspiration(
                np.array([et[t]]), np.array([sat_prev]),
            )[0]
            # P_eff has already accounted for the runoff coefficient.
            infil = _hydro_kernels.actual_infiltration(
                p_eff_mm=np.array([p_eff[t]]),
                i_cap_mm=np.array([infil_cap_daily]),
                capacity_remaining_mm=np.array([storage_cap - s_prev]),
            )[0]
            d_t = _hydro_kernels.drainage_above_field_capacity(
                s_prev_arr,
                field_capacity_mm=fc_arr,
                k_drain=wb_cfg.k_drain,
            )[0]
            # Single-cell mode: no neighbors, so lateral_net_flow = 0.
            s_new = _hydro_kernels.update_soil_storage(
                s_prev_arr,
                infiltration_mm=np.array([infil]),
                eta_mm=np.array([et_a]),
                drain_mm=np.array([d_t]),
                lateral_net_mm=np.array([0.0]),
                capacity_mm=cap_arr,
            )[0]
            soil_moisture[t] = s_new
            theta[t] = _hydro_kernels.soil_saturation(
                np.array([s_new]), cap_arr,
            )[0]
            drainage[t] = d_t
            actual_et[t] = et_a
            s_prev = s_new

        # --- Section 6: Lateral redistribution ---
        # The cell-by-cell pipeline has no neighbor topology, so the
        # foundation ``lateral_net_flow`` would be 0 (see the
        # update_soil_storage call above). The legacy capacity-aware
        # adjustment is kept as a thin post-balance modifier that the
        # asset-support layer can interpret.
        lat_factor = support["lateral_redistribution_factor"]
        theta_adj = kernels.lateral_moisture_adjustment(
            theta, lat_factor, weight=cfg.lateral.weight,
        )

        # --- Section 7: Temporal operators (7-day window) ---
        w7 = 7
        sat_mean_7 = kernels.rolling_mean(theta_adj, w7)
        sat_max_7 = kernels.rolling_max(theta_adj, w7)
        sat_std_7 = kernels.rolling_std(theta_adj, w7)

        cum_surplus_fc = kernels.cumulative_surplus(
            theta_adj, cfg.threshold.field_capacity_fraction,
        )
        wet_days_7 = kernels.precipitation_persistence(precip, threshold_mm=1.0, window=w7)

        # --- Section 8: Threshold exceedance ---
        exceeds_fc = kernels.threshold_exceedance(
            theta_adj, cfg.threshold.field_capacity_fraction,
        )
        exceeds_sat = kernels.threshold_exceedance(
            theta_adj, cfg.threshold.saturation_fraction,
        )
        exc_count_7 = kernels.rolling_exceedance_count(exceeds_fc, w7)

        # --- Section 9: Climatology ---
        months = dates.dt.month.values.astype(np.int32)
        clim_mean = kernels.monthly_climatology(theta_adj, months)
        clim_std = kernels.monthly_climatology_std(theta_adj, months)
        pct_rank = kernels.empirical_percentile_rank(theta_adj)

        # --- Section 10: Anomaly ---
        anom = kernels.anomaly(theta_adj, months, clim_mean)
        anom_norm = kernels.normalized_anomaly(anom, months, clim_std)

        # Climatology mean per timestep (for output)
        clim_mean_ts = np.array([clim_mean.get(m, 0.0) for m in months])

        # --- Build output DataFrame ---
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
            # Meteorological inputs
            "precipitation_mm": np.round(precip, 2),
            "temperature_mean_c": np.round(t_mean_clean, 2),
            "et_mm": np.round(et, 3),
            # Effective precip
            "effective_precipitation_mm": np.round(p_eff, 3),
            # Water balance
            "soil_moisture_mm": np.round(soil_moisture, 2),
            "saturation_ratio": np.round(theta, 4),
            "drainage_mm": np.round(drainage, 3),
            # Lateral
            "saturation_ratio_adjusted": np.round(theta_adj, 4),
            "lateral_redistribution_factor": float(lat_factor),
            # Support factors
            "runoff_coefficient": float(runoff_c),
            "infiltration_capacity_mm_hr": float(infil_cap),
            "drainage_factor": float(support["drainage_factor"]),
            "storage_capacity_mm": float(storage_cap),
            "surface_wetness_index": float(support["surface_wetness_index"]),
            # Temporal
            "saturation_rolling_mean_7d": np.round(sat_mean_7, 4),
            "saturation_rolling_max_7d": np.round(sat_max_7, 4),
            "saturation_rolling_std_7d": np.round(sat_std_7, 4),
            # Cumulative surplus
            "cumulative_surplus_fc": np.round(cum_surplus_fc, 4),
            # Persistence
            "wet_day_count_7d": np.round(wet_days_7, 1),
            # Threshold exceedance
            "exceeds_field_capacity": exceeds_fc,
            "exceeds_saturation": exceeds_sat,
            "exceedance_count_7d": np.round(exc_count_7, 1),
            # Climatology + anomaly
            "climatology_mean_theta": np.round(clim_mean_ts, 4),
            "anomaly_theta": np.round(anom, 4),
            "anomaly_normalized": np.round(anom_norm, 4),
            "percentile_rank": np.round(pct_rank, 2),
            # Coverage
            "coverage_flag": coverage,
        })

        return out

    def _apply_global_normalization(self, result: pd.DataFrame) -> pd.DataFrame:
        """Apply min-max normalization across all cells/times (Section 11).

        Adds _norm columns used by the hazard index.
        """
        result["_theta_norm"] = kernels.min_max_normalize(
            result["saturation_ratio_adjusted"].values.astype(np.float64),
        )
        result["_e_norm"] = kernels.min_max_normalize(
            result["exceedance_count_7d"].values.astype(np.float64),
        )
        result["_delta_norm"] = kernels.min_max_normalize(
            result["anomaly_theta"].values.astype(np.float64),
        )
        result["_l_norm"] = kernels.min_max_normalize(
            result["cumulative_surplus_fc"].values.astype(np.float64),
        )
        result["_p_norm"] = kernels.min_max_normalize(
            result["wet_day_count_7d"].values.astype(np.float64),
        )
        return result

    def _compute_hazard_index(self, result: pd.DataFrame) -> pd.DataFrame:
        """Compute composite saturation hazard index (Section 12)."""
        hi_cfg = self.config.hazard_index
        result["hazard_index"] = kernels.hazard_index(
            result["_theta_norm"].values,
            result["_e_norm"].values,
            result["_delta_norm"].values,
            result["_l_norm"].values,
            result["_p_norm"].values,
            a=hi_cfg.a_saturation,
            b=hi_cfg.b_exceedance,
            c=hi_cfg.c_anomaly,
            d=hi_cfg.d_lateral,
            e=hi_cfg.e_persistence,
        )

        result = result.drop(
            columns=["_theta_norm", "_e_norm", "_delta_norm", "_l_norm", "_p_norm"],
        )

        result["hazard_index"] = np.round(result["hazard_index"], 6)
        return result

    def run_forecast(
        self,
        forecast_df: pd.DataFrame,
        support_df: pd.DataFrame,
    ) -> pd.DataFrame:
        """Apply the same pipeline to forecast meteorological data.

        Args:
            forecast_df: Forecast DataFrame with forecast_valid_time,
                forecast_precipitation_mm, forecast_temperature_mean_c, etc.
            support_df: Support DataFrame.

        Returns:
            Hazard output DataFrame for forecast period.
        """
        col_map = {}
        if "forecast_precipitation_mm" in forecast_df.columns:
            col_map["forecast_precipitation_mm"] = "precipitation_mm"
        if "forecast_temperature_mean_c" in forecast_df.columns:
            col_map["forecast_temperature_mean_c"] = "temperature_mean_c"
        if "forecast_temperature_min_c" in forecast_df.columns:
            col_map["forecast_temperature_min_c"] = "temperature_min_c"
        if "forecast_temperature_max_c" in forecast_df.columns:
            col_map["forecast_temperature_max_c"] = "temperature_max_c"
        if "forecast_valid_time" in forecast_df.columns:
            col_map["forecast_valid_time"] = "date"

        mapped = forecast_df.rename(columns=col_map)
        return self.run(mapped, support_df)
