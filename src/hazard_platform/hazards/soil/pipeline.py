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
from hazard_platform.foundation.numerics import (
    kernels as _numerics,
)
import pandas as pd

from hazard_platform.foundation.hydrology import kernels as _hydro_kernels
from hazard_platform.foundation.temporal import panels as _panels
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

        if len(met_df) == 0:
            logger.warning("No results produced")
            return pd.DataFrame()
        support_lookup = self._build_support_lookup(support_df)
        met = _panels.sort_for_panels(met_df)
        blocks = _panels.build_cell_panels(
            met,
            max_cells_per_panel=cfg.execution.max_cells_per_panel,
            keep_cells=support_lookup,
        )
        if not blocks:
            logger.warning("No results produced")
            return pd.DataFrame()
        logger.info(
            "Processing %d cells in %d panel(s)",
            sum(b.n_cells for b in blocks), len(blocks),
        )

        all_results = [
            self._process_panel(block, met, support_lookup) for block in blocks
        ]
        result = (
            all_results[0]
            if len(all_results) == 1
            else _panels.restore_panel_order(
                pd.concat(all_results, ignore_index=True),
            )
        )
        if len(all_results) == 1:
            result = result.drop(columns=["_panel_cell_rank"])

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

    def _process_panel(
        self,
        panel: _panels.CellPanel,
        met: pd.DataFrame,
        support_lookup: dict[str, dict],
    ) -> pd.DataFrame:
        """Run every section for a whole ``(n_cells, n_days)`` panel.

        The water balance in Section 5 is genuinely sequential in time,
        but cells do not interact, so the day loop is kept and each step
        advances every cell in the panel at once - one vectorized call
        per day instead of a scalar call per cell per day. Every step
        inside the loop is elementwise, so the result is bit-identical.
        Everything outside it is either elementwise, a rolling reduction
        along the last axis, or a ``*_panel`` climatology kernel.
        """
        cfg = self.config
        n_cells, n_days = panel.n_cells, panel.n_days
        shape = (n_cells, n_days)
        support = [support_lookup[c] for c in panel.cells]

        def per_cell(key: str, default: float = 0.0) -> np.ndarray:
            return np.array(
                [float(s.get(key, default)) for s in support], dtype=np.float64,
            )

        # Extract arrays
        precip_raw = panel.gather(
            met["precipitation_mm"].to_numpy(dtype=np.float64),
        )
        t_mean = panel.gather(met["temperature_mean_c"].to_numpy(dtype=np.float64))
        # The per-cell version fell back to Tmean when Tmin/Tmax were absent.
        t_min_arr = (
            panel.gather(met["temperature_min_c"].to_numpy(dtype=np.float64))
            if "temperature_min_c" in met.columns
            else t_mean
        )
        t_max_arr = (
            panel.gather(met["temperature_max_c"].to_numpy(dtype=np.float64))
            if "temperature_max_c" in met.columns
            else t_mean
        )
        ra = (
            panel.gather(met["radiation_wm2"].to_numpy(dtype=np.float64))
            if "radiation_wm2" in met.columns
            else np.full(shape, cfg.et.ra_default_wm2, dtype=np.float64)
        )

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
        runoff_c = per_cell("runoff_coefficient")
        infil_cap = per_cell("infiltration_capacity_mm_hr")
        p_eff = kernels.effective_precipitation(
            precip,
            np.broadcast_to(runoff_c[:, None], shape),
            np.broadcast_to(infil_cap[:, None], shape),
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
        storage_cap = per_cell("storage_capacity_mm")
        wb_cfg = cfg.water_balance
        infil_cap_daily = infil_cap * 24.0
        field_capacity_mm = storage_cap * cfg.threshold.field_capacity_fraction

        soil_moisture = np.zeros(shape, dtype=np.float64)
        theta = np.zeros(shape, dtype=np.float64)
        drainage = np.zeros(shape, dtype=np.float64)
        actual_et = np.zeros(shape, dtype=np.float64)
        s_prev = storage_cap * wb_cfg.initial_saturation_fraction

        for t in range(n_days):
            sat_prev = _hydro_kernels.soil_saturation(s_prev, storage_cap)
            # ET reduced by current saturation (water-stress).
            et_a = _hydro_kernels.actual_evapotranspiration(et[:, t], sat_prev)
            # P_eff has already accounted for the runoff coefficient.
            infil = _hydro_kernels.actual_infiltration(
                p_eff_mm=p_eff[:, t],
                i_cap_mm=infil_cap_daily,
                capacity_remaining_mm=storage_cap - s_prev,
            )
            d_t = _hydro_kernels.drainage_above_field_capacity(
                s_prev,
                field_capacity_mm=field_capacity_mm,
                k_drain=wb_cfg.k_drain,
            )
            # Single-cell mode: no neighbors, so lateral_net_flow = 0.
            s_new = _hydro_kernels.update_soil_storage(
                s_prev,
                infiltration_mm=infil,
                eta_mm=et_a,
                drain_mm=d_t,
                lateral_net_mm=np.zeros(n_cells, dtype=np.float64),
                capacity_mm=storage_cap,
            )
            soil_moisture[:, t] = s_new
            theta[:, t] = _hydro_kernels.soil_saturation(s_new, storage_cap)
            drainage[:, t] = d_t
            actual_et[:, t] = et_a
            s_prev = s_new

        # --- Section 6: Lateral redistribution ---
        lat_factor = per_cell("lateral_redistribution_factor")
        theta_adj = kernels.lateral_moisture_adjustment(
            theta, lat_factor[:, None], weight=cfg.lateral.weight,
        )

        # --- Section 7: Temporal operators (7-day window) ---
        w7 = 7
        # Partial windows during spin-up: a plain trailing window is NaN
        # for its first k-1 days, the composite index reads that as zero,
        # and the index then STEPS on the day the window fills.
        sat_mean_7 = kernels.rolling_mean_partial(theta_adj, w7)
        sat_max_7 = kernels.rolling_max_partial(theta_adj, w7)
        sat_std_7 = kernels.rolling_std_partial(theta_adj, w7)

        cum_surplus_fc = kernels.cumulative_surplus(
            theta_adj, cfg.threshold.field_capacity_fraction,
        )
        wet_days_7 = kernels.precipitation_persistence(
            precip, threshold_mm=1.0, window=w7,
        )

        # --- Section 8: Threshold exceedance ---
        exceeds_fc = kernels.threshold_exceedance(
            theta_adj, cfg.threshold.field_capacity_fraction,
        )
        exceeds_sat = kernels.threshold_exceedance(
            theta_adj, cfg.threshold.saturation_fraction,
        )
        exc_count_7 = kernels.rolling_exceedance_count_partial(exceeds_fc, w7)

        # --- Section 9/10: Climatology + anomaly ---
        # Every cell in a panel shares one date axis, so the month vector
        # is shared too.
        months = panel.dates.month.to_numpy().astype(np.int32)
        clim_mean = kernels.monthly_climatology_panel(theta_adj, months)
        clim_std = kernels.monthly_climatology_std_panel(theta_adj, months)
        pct_rank = kernels.empirical_percentile_rank_panel(theta_adj)
        anom = kernels.anomaly_panel(theta_adj, months, clim_mean)
        anom_norm = kernels.normalized_anomaly_panel(anom, months, clim_std)
        clim_mean_ts = kernels.monthly_climatology_series_panel(clim_mean, months)

        flat = panel.flatten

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
            # Meteorological inputs
            "precipitation_mm": np.round(flat(precip), 2),
            "temperature_mean_c": np.round(flat(t_mean_clean), 2),
            "et_mm": np.round(flat(et), 3),
            # Effective precip
            "effective_precipitation_mm": np.round(flat(p_eff), 3),
            # Water balance
            "soil_moisture_mm": np.round(flat(soil_moisture), 2),
            "saturation_ratio": np.round(flat(theta), 4),
            "drainage_mm": np.round(flat(drainage), 3),
            # Lateral
            "saturation_ratio_adjusted": np.round(flat(theta_adj), 4),
            "lateral_redistribution_factor": flat(lat_factor),
            # Support factors
            "runoff_coefficient": flat(runoff_c),
            "infiltration_capacity_mm_hr": flat(infil_cap),
            "drainage_factor": flat(per_cell("drainage_factor")),
            "storage_capacity_mm": flat(storage_cap),
            "surface_wetness_index": flat(per_cell("surface_wetness_index")),
            # Temporal
            "saturation_rolling_mean_7d": np.round(flat(sat_mean_7), 4),
            "saturation_rolling_max_7d": np.round(flat(sat_max_7), 4),
            "saturation_rolling_std_7d": np.round(flat(sat_std_7), 4),
            # Cumulative surplus
            "cumulative_surplus_fc": np.round(flat(cum_surplus_fc), 4),
            # Persistence
            "wet_day_count_7d": np.round(flat(wet_days_7), 1),
            # Threshold exceedance
            "exceeds_field_capacity": flat(exceeds_fc),
            "exceeds_saturation": flat(exceeds_sat),
            "exceedance_count_7d": np.round(flat(exc_count_7), 1),
            # Climatology + anomaly
            "climatology_mean_theta": np.round(flat(clim_mean_ts), 4),
            "anomaly_theta": np.round(flat(anom), 4),
            "anomaly_normalized": np.round(flat(anom_norm), 4),
            "percentile_rank": np.round(flat(pct_rank), 2),
            # Coverage
            "coverage_flag": flat(coverage).astype(bool),
            "_panel_cell_rank": np.repeat(panel.cell_rank, n_days),
        })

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
        # FIXED REFERENCE, not this run's extremes. min-max made the index
        # a statement about the call rather than the world: not comparable
        # between places or runs, and depressing every pooled validation
        # number. See foundation.numerics.kernels.normalize_to_reference.
        #
        # The anomaly is SIGNED and a negative one is a dry soil, which is
        # not a saturation hazard, so the low end stays at zero and dry
        # anomalies normalise to 0.0.
        result["_delta_norm"] = _numerics.normalize_to_reference(
            result["anomaly_theta"].values.astype(np.float64),
            self.config.normalisation.anomaly_reference,
            label="soil anomaly_theta",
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
