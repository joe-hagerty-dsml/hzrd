"""Wind loading hazard model pipeline.

Orchestrates the full computation from raw wind observations + support data
through all physics transformations to produce the final hazard output table.

After the foundation-first refactor (Phase 3a), the pipeline expects its
``support_df`` to be sourced from the joined Level 2 foundation tables
(documented per column in :meth:`WindHazardPipeline._build_support_lookup`).
The wind hazard no longer recomputes any env-physics primitives that
have a canonical implementation in the foundation layer; see
``hazards/wind/kernels.py`` for the delegate map.
"""

from __future__ import annotations

import datetime
import logging
import uuid

import numpy as np
import pandas as pd
from hazard_platform.foundation.temporal import panels as _panels
from hazard_platform.foundation.uncertainty.confidence import default_hazard_confidence

from hazard_platform.hazards.wind.config import WindHazardModelConfig
from hazard_platform.hazards.wind import kernels

logger = logging.getLogger(__name__)


class WindHazardPipeline:
    """Orchestrates the wind loading hazard model computation.

    Executes the complete physics pipeline on per-cell time series:
    1. Data quality validation (Section 2)
    2. Terrain + roughness adjustment (Section 3)
    3. Coastal amplification (Section 4)
    4. Gust modeling (Section 5)
    5. Dynamic pressure (Section 6)
    6. Vector decomposition (Section 7)
    7. Temporal operators (Section 8)
    8. Extreme event detection (Section 9)
    9. Variability + persistence (Section 10)
    10. Spatial smoothing (Section 11)
    11. Climatology (Section 12)
    12. Anomaly (Section 13)
    13. Normalization (Section 14)
    14. Fatigue functional (Section 15)
    15. Hazard index (Section 16)

    Args:
        config: Wind hazard model configuration.
    """

    def __init__(self, config: WindHazardModelConfig | None = None) -> None:
        self.config = config or WindHazardModelConfig()
        self.run_id = str(uuid.uuid4())

    def run(
        self,
        wind_df: pd.DataFrame,
        support_df: pd.DataFrame,
        neighbor_weights: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """Execute the full wind hazard pipeline.

        Args:
            wind_df: Wind observation DataFrame with columns:
                h3_index_res9, timestamp, wind_speed_mps, wind_direction_deg.
            support_df: Wind source-support DataFrame with columns:
                h3_index_res9, z0_m, slope_deg, distance_to_coast_km,
                marine_exposure, gust_factor.
            neighbor_weights: Optional neighbor weight table for spatial
                smoothing (h3_index, neighbor_index, weight).

        Returns:
            Complete hazard output DataFrame matching the grid_daily_wind schema.
        """
        logger.info("Starting wind hazard pipeline (run_id=%s)", self.run_id)
        cfg = self.config

        # Build cell-level support lookup
        if len(wind_df) == 0:
            logger.warning("No results produced")
            return pd.DataFrame()
        support_lookup = self._build_support_lookup(support_df)
        # Wind is keyed on timestamp rather than date.
        wind = _panels.sort_for_panels(wind_df, date_col="timestamp")
        blocks = _panels.build_cell_panels(
            wind,
            date_col="timestamp",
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
            self._process_panel(block, wind, support_lookup) for block in blocks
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

        # Section 11 — Spatial smoothing
        if neighbor_weights is not None and len(neighbor_weights) > 0:
            result = self._apply_smoothing(result, neighbor_weights)

        # Section 14 — Global normalization (across all cells/times)
        result = self._apply_global_normalization(result)

        # Section 16 — Hazard index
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
        """Build a cell-keyed lookup from the support DataFrame.

        ``support_df`` should be the result of joining the Level 2
        foundation static tables for each cell, with these columns:

        =============================== ================================================
        Column                          Foundation source
        =============================== ================================================
        ``z0_m``                        ``foundation.grid_static_roughness_length.z0_m``
        ``slope_deg``                   ``foundation.grid_static_terrain_slope.slope_deg``
        ``distance_to_coast_km``        ``foundation.grid_static_coastal_exposure.distance_to_coast_km``
        ``coastal_exposure``            ``foundation.grid_static_coastal_exposure.coastal_exposure``  (preferred)
        ``marine_exposure`` *(legacy)*  Deprecated alias for ``coastal_exposure``; kept for backward compat.
        ``gust_factor``                 Wind feature support (asset-specific, not env physics).
        =============================== ================================================

        When ``coastal_exposure`` is provided, it is used directly and the
        wind kernel's ``marine_exposure`` is NOT invoked — preventing
        duplicate physics. When only ``distance_to_coast_km`` is provided,
        the wind kernel falls back to the foundation-delegated computation.
        """
        lookup: dict[str, dict[str, float]] = {}
        for _, row in support_df.iterrows():
            cell = row["h3_index_res9"]
            # Prefer foundation coastal_exposure; fall back to legacy marine_exposure
            # column; finally derive from distance_to_coast_km via the wind kernel
            # (which delegates to terrain.coastal_exposure).
            if "coastal_exposure" in row.index and pd.notna(row.get("coastal_exposure")):
                m_exposure = float(row["coastal_exposure"])
            elif "marine_exposure" in row.index and pd.notna(row.get("marine_exposure")):
                m_exposure = float(row["marine_exposure"])
            else:
                m_exposure = float(
                    kernels.marine_exposure(
                        np.array([float(row.get("distance_to_coast_km", 50.0) or 50.0)]),
                        lambda_decay=self.config.coastal.lambda_decay,
                    )[0]
                )
            lookup[cell] = {
                "z0_m": float(row.get("z0_m", 0.1) or 0.1),
                "slope_deg": float(row.get("slope_deg", 0.0) or 0.0),
                "distance_to_coast_km": float(row.get("distance_to_coast_km", 50.0) or 50.0),
                "marine_exposure": m_exposure,
                "gust_factor": float(row.get("gust_factor", 1.5) or 1.5),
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
        wind: pd.DataFrame,
        support_lookup: dict[str, dict[str, float]],
    ) -> pd.DataFrame:
        """Run every section for a whole ``(n_cells, n_days)`` panel.

        Each kernel below is the call the per-cell version made, handed a
        2-D panel instead of a 1-D series. Two need care:
        ``clip_outliers`` takes ``axis=-1`` so each cell clips against
        its own percentiles rather than the panel's, and
        ``directional_persistence`` stays a per-row loop because
        vectorizing its windowed mean over the time axis would perturb
        the result by ~1 ULP - see the kernel's docstring.
        """
        cfg = self.config
        n_cells, n_days = panel.n_cells, panel.n_days
        support = [support_lookup[c] for c in panel.cells]

        def per_cell(key: str, default: float = 0.0) -> np.ndarray:
            return np.array(
                [float(s.get(key, default)) for s in support], dtype=np.float64,
            )

        # Extract arrays
        v_raw = panel.gather(wind["wind_speed_mps"].to_numpy(dtype=np.float64))
        theta_deg = panel.gather(
            wind["wind_direction_deg"].to_numpy(dtype=np.float64),
        )

        # --- Section 2: Validation ---
        v_clean, coverage = kernels.validate_wind_speed(v_raw, v_max=100.0)
        theta_clean = kernels.validate_wind_direction(theta_deg)
        v_clipped = kernels.clip_outliers(
            v_clean, cfg.outlier_percentile_low, cfg.outlier_percentile_high,
            axis=-1,
        )
        theta_rad = kernels.direction_to_radians(theta_clean)

        # --- Section 3: Terrain adjustment ---
        z0 = per_cell("z0_m")
        slope_rad = np.radians(per_cell("slope_deg"))

        f_r = kernels.roughness_factor(
            z0, cfg.terrain.z_ref_m, cfg.terrain.beta,
            cfg.terrain.z0_min, cfg.terrain.z0_max,
        )
        f_s = kernels.slope_factor(
            slope_rad, cfg.terrain.gamma, cfg.terrain.f_s_max,
        )
        f_e = kernels.exposure_factor(
            f_r, f_s, cfg.terrain.f_e_min, cfg.terrain.f_e_max,
        )
        v1 = kernels.terrain_adjusted_speed(v_clipped, f_e[:, None])

        # --- Section 4: Coastal amplification ---
        f_c = kernels.coastal_amplification(
            per_cell("marine_exposure"), cfg.coastal.alpha,
            cfg.coastal.f_c_min, cfg.coastal.f_c_max,
        )
        v2 = kernels.coastal_adjusted_speed(v1, f_c[:, None])

        # --- Section 5: Gust ---
        g = per_cell("gust_factor")
        v_g = kernels.gust_speed(v2, g[:, None], cfg.gust.g_min, cfg.gust.g_max)

        # --- Section 6: Dynamic pressure ---
        q = kernels.dynamic_pressure(v_g, cfg.pressure.rho_kg_m3)

        # --- Section 7: Vector decomposition ---
        u, v = kernels.vector_components(v_g, theta_rad)

        # --- Section 8: Temporal operators (use 7-day window) ---
        w7 = 7
        # Partial windows during spin-up: a plain trailing window is NaN
        # for its first k-1 days, the composite index reads that as zero,
        # and the index then STEPS on the day the window fills.
        q_mean_7 = kernels.rolling_mean_partial(q, w7)
        q_max_7 = kernels.rolling_max_partial(q, w7)
        q_std_7 = kernels.rolling_std_partial(q, w7)
        w_cum = kernels.cumulative_exposure(q)
        w_k7 = kernels.windowed_cumulative(q, w7)

        # --- Section 9: Extreme events ---
        i1 = kernels.extreme_indicator(v_g, cfg.extreme.t1_mps)
        i2 = kernels.extreme_indicator(v_g, cfg.extreme.t2_mps)
        e_k7 = kernels.rolling_exceedance_count_partial(i1, w7)

        # --- Section 10: Variability + persistence ---
        var_7 = q_std_7  # variability = rolling std
        persist_7 = kernels.directional_persistence_panel(theta_rad, w7)

        # --- Section 12/13: Climatology + anomaly ---
        # Every cell in a panel shares one time axis, so the month vector
        # is shared too.
        months = panel.dates.month.to_numpy().astype(np.int32)
        clim_mean = kernels.monthly_climatology_panel(q, months)
        clim_std = kernels.monthly_climatology_std_panel(q, months)
        pct_rank = kernels.empirical_percentile_rank_panel(q)
        anom = kernels.anomaly_panel(q, months, clim_mean)
        anom_norm = kernels.normalized_anomaly_panel(anom, months, clim_std)
        clim_mean_ts = kernels.monthly_climatology_series_panel(clim_mean, months)

        # --- Section 15: Fatigue ---
        fatigue = kernels.fatigue_damage(q, cfg.fatigue.kappa)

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
            # Raw + adjusted + gust
            "wind_speed_raw_mps": np.round(flat(v_clipped), 4),
            "wind_direction_deg": np.round(flat(theta_clean), 2),
            "wind_speed_terrain_adj_mps": np.round(flat(v1), 4),
            "wind_speed_coastal_adj_mps": np.round(flat(v2), 4),
            "wind_speed_gust_mps": np.round(flat(v_g), 4),
            # Vector
            "wind_u_mps": np.round(flat(u), 4),
            "wind_v_mps": np.round(flat(v), 4),
            # Dynamic pressure
            "dynamic_pressure_pa": np.round(flat(q), 4),
            "dynamic_pressure_smoothed_pa": np.round(flat(q), 4),
            # Factors
            "exposure_factor": flat(f_e),
            "coastal_factor": flat(f_c),
            "gust_factor": flat(np.clip(g, cfg.gust.g_min, cfg.gust.g_max)),
            # Temporal
            "pressure_rolling_mean_7d": np.round(flat(q_mean_7), 4),
            "pressure_rolling_max_7d": np.round(flat(q_max_7), 4),
            "pressure_rolling_std_7d": np.round(flat(q_std_7), 4),
            # Cumulative
            "cumulative_exposure": np.round(flat(w_cum), 4),
            "windowed_cumulative_7d": np.round(flat(w_k7), 4),
            # Variability + persistence
            "variability_7d": np.round(flat(var_7), 4),
            "directional_persistence_7d": np.round(flat(persist_7), 4),
            # Extreme
            "extreme_t1_indicator": flat(i1),
            "extreme_t2_indicator": flat(i2),
            "exceedance_count_7d": np.round(flat(e_k7), 1),
            # Climatology + anomaly
            "climatology_mean_pa": np.round(flat(clim_mean_ts), 4),
            "anomaly_pa": np.round(flat(anom), 4),
            "anomaly_normalized": np.round(flat(anom_norm), 4),
            "percentile_rank": np.round(flat(pct_rank), 2),
            # Fatigue
            "fatigue_damage": np.round(flat(fatigue), 4),
            # Coverage
            "coverage_flag": flat(coverage).astype(bool),
            "_panel_cell_rank": np.repeat(panel.cell_rank, n_days),
        })

    def _apply_smoothing(
        self,
        result: pd.DataFrame,
        neighbor_weights: pd.DataFrame,
    ) -> pd.DataFrame:
        """Apply spatial smoothing to dynamic pressure (Section 11).

        Args:
            result: Full result DataFrame.
            neighbor_weights: Neighbor weight table.

        Returns:
            DataFrame with smoothed pressure column updated.
        """
        logger.info("Applying spatial smoothing")
        from hazard_platform.spatial.smoothing import apply_spatial_smoothing

        # Group by date, smooth dynamic_pressure within each timestep
        dates = result["date"].unique()
        smoothed_frames = []

        for date in dates:
            day_df = result[result["date"] == date].copy()
            if len(day_df) < 2:
                smoothed_frames.append(day_df)
                continue

            smoothed = apply_spatial_smoothing(
                day_df,
                value_cols=["dynamic_pressure_pa"],
                kernel_weights=neighbor_weights,
                h3_col="h3_index_res9",
                self_weight=self.config.smoothing.self_weight,
            )
            day_df["dynamic_pressure_smoothed_pa"] = smoothed["dynamic_pressure_pa"].values
            smoothed_frames.append(day_df)

        return pd.concat(smoothed_frames, ignore_index=True)

    def _apply_global_normalization(self, result: pd.DataFrame) -> pd.DataFrame:
        """Apply min-max normalization across all cells/times (Section 14).

        Adds _norm columns used by the hazard index.

        Args:
            result: Full result DataFrame.

        Returns:
            DataFrame with normalization columns added internally.
        """
        # These columns will be used for hazard index calculation
        result["_q_norm"] = kernels.min_max_normalize(
            result["dynamic_pressure_pa"].values.astype(np.float64)
        )
        result["_e_norm"] = kernels.min_max_normalize(
            result["exceedance_count_7d"].values.astype(np.float64)
        )
        result["_var_norm"] = kernels.min_max_normalize(
            result["variability_7d"].values.astype(np.float64)
        )
        result["_w_norm"] = kernels.min_max_normalize(
            result["windowed_cumulative_7d"].values.astype(np.float64)
        )
        result["_d_norm"] = kernels.min_max_normalize(
            result["fatigue_damage"].values.astype(np.float64)
        )
        return result

    def _compute_hazard_index(self, result: pd.DataFrame) -> pd.DataFrame:
        """Compute composite hazard index (Section 16).

        Args:
            result: DataFrame with _norm columns.

        Returns:
            DataFrame with hazard_index column.
        """
        hi_cfg = self.config.hazard_index
        result["hazard_index"] = kernels.hazard_index(
            result["_q_norm"].values,
            result["_e_norm"].values,
            result["_var_norm"].values,
            result["_w_norm"].values,
            result["_d_norm"].values,
            a=hi_cfg.a_pressure,
            b=hi_cfg.b_exceedance,
            c=hi_cfg.c_variability,
            d=hi_cfg.d_cumulative,
            e=hi_cfg.e_fatigue,
        )

        # Drop internal normalization columns
        result = result.drop(
            columns=["_q_norm", "_e_norm", "_var_norm", "_w_norm", "_d_norm"],
        )

        result["hazard_index"] = np.round(result["hazard_index"], 6)
        return result

    def run_forecast(
        self,
        forecast_df: pd.DataFrame,
        support_df: pd.DataFrame,
        neighbor_weights: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """Apply the same pipeline to forecast wind data (Section 17).

        Short-term: q_f(x,t+h) = same pipeline applied to forecast wind.

        Args:
            forecast_df: Forecast DataFrame with h3_index_res9, timestamp,
                forecast_speed_mps (mapped to wind_speed_mps),
                forecast_direction_deg (mapped to wind_direction_deg).
            support_df: Support DataFrame.
            neighbor_weights: Optional neighbor weights.

        Returns:
            Hazard output DataFrame for forecast period.
        """
        # Map forecast columns to observation columns
        col_map = {}
        if "forecast_speed_mps" in forecast_df.columns:
            col_map["forecast_speed_mps"] = "wind_speed_mps"
        if "forecast_direction_deg" in forecast_df.columns:
            col_map["forecast_direction_deg"] = "wind_direction_deg"
        if "forecast_valid_time" in forecast_df.columns:
            col_map["forecast_valid_time"] = "timestamp"

        mapped = forecast_df.rename(columns=col_map)
        return self.run(mapped, support_df, neighbor_weights)
