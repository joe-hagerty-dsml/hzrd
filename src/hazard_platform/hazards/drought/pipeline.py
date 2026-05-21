"""Drought hazard model pipeline.

Foundation-consuming greenfield pipeline. Per-cell daily processing:

1. Validation
2. Reference ET0 (foundation.energy_balance.reference_et_hargreaves)
3. Climatic Water Deficit (foundation.hydrology.climatic_water_deficit)
4. Cumulative CWD over short / medium / long / annual windows
5. Antecedent precipitation (foundation.hydrology.antecedent_precipitation)
6. Soil-dryness persistence (1 - foundation.hydrology.wetness_persistence)
7. SPEI-style z-score on the windowed P-PET deficit (local; foundation
   Climatology is silver-only)
8. Shrink-swell static susceptibility (foundation.soil_state) modulated
   by dryness
9. Desiccation favorability composite (local)
10. Chronic drought functional (foundation.temporal.rolling.rolling_cumulative_exposure)
11. Monthly climatology + anomaly + percentile rank (local)
12. Composite drought hazard index (local sigmoid)
"""

from __future__ import annotations

import logging
import uuid

import numpy as np
import pandas as pd
from hazard_platform.foundation.uncertainty.confidence import default_hazard_confidence

from hazard_platform.hazards.drought import kernels
from hazard_platform.hazards.drought.config import DroughtHazardModelConfig

logger = logging.getLogger(__name__)


class DroughtHazardPipeline:
    """Orchestrates the Drought hazard model on per-cell daily data."""

    def __init__(self, config: DroughtHazardModelConfig | None = None) -> None:
        self.config = config or DroughtHazardModelConfig()
        self.run_id = str(uuid.uuid4())

    def run(
        self,
        met_df: pd.DataFrame,
        support_df: pd.DataFrame,
        hydrology_df: pd.DataFrame | None = None,
        source_forcing: str = "historical",
    ) -> pd.DataFrame:
        """Execute the drought pipeline.

        Args:
            met_df: Daily meteorology with columns ``h3_index_res9, date,
                temperature_min_c, temperature_max_c, precipitation_mm``
                (``temperature_mean_c`` is derived if absent).
            support_df: Cell-static support with ``h3_index_res9,
                grid_cell_id, h3_res7, h3_res8, centroid_lat,
                centroid_lon`` and optionally ``clay_fraction,
                ra_mj_m2_day``.
            hydrology_df: Optional upstream foundation hydrology output
                with ``h3_index_res9, date, saturation_ratio`` and
                optionally ``effective_precipitation_mm``. When absent,
                soil-dryness persistence is computed from precipitation
                alone (no foundation saturation), and effective precip
                falls back to raw precipitation.
            source_forcing: Provenance label.

        Returns:
            DataFrame matching ``gold.grid_daily_drought``.
        """
        logger.info("Starting drought hazard pipeline (run_id=%s)", self.run_id)
        cfg = self.config
        support_lookup = self._build_support_lookup(support_df)
        hydrology_lookup = self._build_hydrology_lookup(hydrology_df)
        cells = met_df["h3_index_res9"].unique()
        logger.info("Processing %d cells", len(cells))

        results: list[pd.DataFrame] = []
        for cell in cells:
            cell_met = met_df[met_df["h3_index_res9"] == cell].copy()
            cell_met = cell_met.sort_values("date").reset_index(drop=True)
            if len(cell_met) == 0:
                continue
            support = support_lookup.get(cell)
            if support is None:
                logger.warning("No support for cell %s; skipping", cell)
                continue
            hydrology = hydrology_lookup.get(cell)
            results.append(self._process_cell(cell, cell_met, support, hydrology))

        if not results:
            return pd.DataFrame()

        result = pd.concat(results, ignore_index=True)
        result = self._apply_global_normalization(result)
        result = self._compute_hazard_index(result)

        ts = pd.Timestamp.now()
        result["source_forcing"] = source_forcing
        result["forecast_issue_time"] = pd.NaT
        result["forecast_valid_time"] = pd.NaT
        result["forecast_horizon_hours"] = pd.NA
        result["model_version"] = cfg.model_version
        result["config_version"] = cfg.config_version
        result["run_id"] = self.run_id
        result["processing_timestamp"] = ts
        # Phase 4e: foundation-wired confidence score.
        coverage = (
            result["coverage_flag"].fillna(False).astype(bool).to_numpy()
            if "coverage_flag" in result.columns
            else __import__("numpy").ones(len(result), dtype=bool)
        )
        result["confidence_score"] = default_hazard_confidence(coverage)

        logger.info("Drought pipeline complete: %d rows", len(result))
        return result

    # ---------------------------------------------------------------- helpers

    def _build_support_lookup(self, support_df: pd.DataFrame) -> dict[str, dict]:
        cfg = self.config
        out: dict[str, dict] = {}
        for _, row in support_df.iterrows():
            out[row["h3_index_res9"]] = {
                "grid_cell_id": row.get("grid_cell_id", ""),
                "h3_res7": row.get("h3_res7", ""),
                "h3_res8": row.get("h3_res8", ""),
                "centroid_lat": float(row.get("centroid_lat", 0.0) or 0.0),
                "centroid_lon": float(row.get("centroid_lon", 0.0) or 0.0),
                "clay_fraction": float(row.get("clay_fraction", 0.20) or 0.20),
                "ra_mj_m2_day": float(
                    row.get("ra_mj_m2_day", cfg.et.default_ra_mj_m2_day)
                    or cfg.et.default_ra_mj_m2_day,
                ),
            }
        return out

    def _build_hydrology_lookup(
        self, hydrology_df: pd.DataFrame | None,
    ) -> dict[str, pd.DataFrame]:
        if hydrology_df is None or len(hydrology_df) == 0:
            return {}
        return {
            cell: g.sort_values("date").reset_index(drop=True)
            for cell, g in hydrology_df.groupby("h3_index_res9", sort=False)
        }

    def _extract_arrays(self, cell_met: pd.DataFrame) -> dict[str, np.ndarray]:
        cfg = self.config
        n = len(cell_met)

        def _col(name: str, default: float) -> np.ndarray:
            if name in cell_met.columns:
                return cell_met[name].values.astype(np.float64)
            return np.full(n, default, dtype=np.float64)

        t_min = kernels.validate_range(
            _col("temperature_min_c", np.nan),
            cfg.validation.temp_min_c, cfg.validation.temp_max_c,
        )
        t_max = kernels.validate_range(
            _col("temperature_max_c", np.nan),
            cfg.validation.temp_min_c, cfg.validation.temp_max_c,
        )
        if "temperature_mean_c" in cell_met.columns:
            t_mean = kernels.validate_range(
                _col("temperature_mean_c", np.nan),
                cfg.validation.temp_min_c, cfg.validation.temp_max_c,
            )
        else:
            t_mean = 0.5 * (t_min + t_max)

        precip = np.maximum(
            kernels.validate_range(
                _col("precipitation_mm", 0.0), 0.0, cfg.validation.precip_max_mm,
            ),
            0.0,
        )
        return {"t_min": t_min, "t_max": t_max, "t_mean": t_mean, "precip": precip}

    def _resolve_hydrology(
        self,
        n: int, dates: pd.Series, precip: np.ndarray,
        hydrology: pd.DataFrame | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Align upstream saturation + P_eff if present; else fall back.

        Returns ``(saturation_ratio, p_eff_mm)``. Without hydrology output,
        saturation is proxied as ``min(rolling_mean(precip / 5mm), 1)``
        — a coarse stand-in just so dryness-persistence has signal; the
        SPEI / CWD core does NOT depend on it.
        """
        cfg = self.config
        if hydrology is not None and len(hydrology) > 0:
            aligned = pd.DataFrame({"date": dates.values}).merge(
                hydrology, on="date", how="left",
            )
            sat = np.clip(
                np.nan_to_num(
                    aligned.get(
                        "saturation_ratio", pd.Series(np.zeros(n)),
                    ).values.astype(np.float64),
                    nan=0.0,
                ),
                0.0, 1.0,
            )
            p_eff = np.nan_to_num(
                aligned.get(
                    "effective_precipitation_mm", pd.Series(precip),
                ).values.astype(np.float64),
                nan=0.0,
            )
            return sat, p_eff

        # Fallback: proxy saturation as a coarse rolling-mean fraction of
        # precip relative to a 5mm/day reference, capped at 1.
        proxy = np.minimum(precip / 5.0, 1.0)
        sat = kernels.wetness_persistence(
            proxy, window=max(cfg.persistence.window_days, 2),
        )
        sat = np.where(np.isnan(sat), 0.0, sat)
        return sat, precip

    def _process_cell(
        self,
        cell: str,
        cell_met: pd.DataFrame,
        support: dict,
        hydrology: pd.DataFrame | None,
    ) -> pd.DataFrame:
        cfg = self.config
        n = len(cell_met)
        dates = pd.to_datetime(cell_met["date"])
        arr = self._extract_arrays(cell_met)
        coverage = ~np.isnan(arr["t_mean"])

        # Section 2: ET0 + CWD
        ra = np.full(n, support["ra_mj_m2_day"], dtype=np.float64)
        et0 = kernels.reference_et_hargreaves(
            arr["t_mean"], arr["t_min"], arr["t_max"], ra,
        )
        et0 = np.nan_to_num(et0, nan=0.0)
        saturation, p_eff = self._resolve_hydrology(
            n, dates, arr["precip"], hydrology,
        )
        cwd = kernels.climatic_water_deficit(et0, p_eff)

        # Section 4: Cumulative CWD windows
        cwd_30 = kernels.cumulative_cwd(cwd, cfg.cwd.short_window_days)
        cwd_90 = kernels.cumulative_cwd(cwd, cfg.cwd.medium_window_days)
        cwd_180 = kernels.cumulative_cwd(cwd, cfg.cwd.long_window_days)
        cwd_365 = kernels.cumulative_cwd(cwd, cfg.cwd.annual_window_days)

        # Section 3: Antecedent precipitation + soil dryness persistence
        ap_30 = kernels.antecedent_precipitation(
            arr["precip"], cfg.cwd.short_window_days,
        )
        ap_90 = kernels.antecedent_precipitation(
            arr["precip"], cfg.cwd.medium_window_days,
        )
        dryness = kernels.soil_dryness_persistence(
            saturation, window=cfg.persistence.window_days,
        )

        # Section 5: SPEI-style z-score on windowed P-PET
        months = dates.dt.month.values.astype(np.int32)
        d_short = kernels.windowed_deficit(
            arr["precip"], et0, cfg.spei.short_window_days,
        )
        d_long = kernels.windowed_deficit(
            arr["precip"], et0, cfg.spei.long_window_days,
        )
        spei_90 = kernels.spei(
            d_short, months,
            min_obs_for_std=cfg.spei.min_obs_for_std,
            clip_min=cfg.clipping.spei_min,
            clip_max=cfg.clipping.spei_max,
        )
        spei_365 = kernels.spei(
            d_long, months,
            min_obs_for_std=cfg.spei.min_obs_for_std,
            clip_min=cfg.clipping.spei_min,
            clip_max=cfg.clipping.spei_max,
        )

        # Section 6: Shrink-swell exposure
        clay = np.full(n, support["clay_fraction"], dtype=np.float64)
        sus = kernels.shrink_swell_susceptibility(
            clay,
            clay_threshold=cfg.shrink_swell.clay_threshold,
            clay_scale=cfg.shrink_swell.clay_scale,
        )
        ss_exposure = kernels.shrink_swell_exposure(sus, dryness)

        # Section 7: Desiccation favorability
        cwd_short_unit = np.clip(
            cwd_30 / max(cfg.cwd.short_window_days * 5.0, 1.0), 0.0, 1.0,
        )
        precip_deficit = kernels.precipitation_deficit_indicator(
            ap_30, deficit_threshold_mm=20.0,
        )
        desiccation = kernels.desiccation_favorability(
            cwd_short_unit, dryness, precip_deficit,
            w_cwd=cfg.desiccation.w_cwd,
            w_dryness=cfg.desiccation.w_dryness,
            w_precip_deficit=cfg.desiccation.w_precip_deficit,
        )

        # Section 8: Chronic drought functional
        chronic = kernels.chronic_drought_functional(
            desiccation, kappa=cfg.chronic.kappa,
        )

        # Section 9: Climatology + anomaly + percentile on the desiccation series
        clim_mean = kernels.monthly_climatology(desiccation, months)
        clim_mean_ts = np.array([clim_mean.get(int(m), 0.0) for m in months])
        anom = kernels.anomaly(desiccation, months, clim_mean)
        pct = kernels.empirical_percentile_rank(desiccation)

        return pd.DataFrame({
            "h3_index_res9": cell,
            "grid_cell_id": support.get("grid_cell_id", ""),
            "h3_res7": support.get("h3_res7", ""),
            "h3_res8": support.get("h3_res8", ""),
            "centroid_lat": support.get("centroid_lat", 0.0),
            "centroid_lon": support.get("centroid_lon", 0.0),
            "date": dates.dt.strftime("%Y-%m-%d"),
            "timestamp": dates,
            "min_temperature": np.round(arr["t_min"], 2),
            "max_temperature": np.round(arr["t_max"], 2),
            "mean_temperature": np.round(arr["t_mean"], 2),
            "precipitation": np.round(arr["precip"], 2),
            "et0_mm": np.round(et0, 3),
            "cwd_mm": np.round(cwd, 3),
            "cwd_30d": np.round(cwd_30, 3),
            "cwd_90d": np.round(cwd_90, 3),
            "cwd_180d": np.round(cwd_180, 3),
            "cwd_365d": np.round(cwd_365, 3),
            "antecedent_precipitation_30d": np.round(ap_30, 3),
            "antecedent_precipitation_90d": np.round(ap_90, 3),
            "spei_90d": np.round(spei_90, 4),
            "spei_365d": np.round(spei_365, 4),
            "soil_dryness_persistence_30d": np.round(dryness, 4),
            "desiccation_favorability": np.round(desiccation, 4),
            "shrink_swell_susceptibility": np.round(sus, 4),
            "shrink_swell_exposure": np.round(ss_exposure, 4),
            "chronic_drought_functional": np.round(chronic, 4),
            "drought_climatology_mean": np.round(clim_mean_ts, 6),
            "drought_anomaly": np.round(anom, 6),
            "drought_percentile": np.round(pct, 2),
            "coverage_flag": coverage,
        })

    def _apply_global_normalization(self, result: pd.DataFrame) -> pd.DataFrame:
        result["_cwd_med_n"] = kernels.min_max_normalize(
            result["cwd_90d"].values.astype(np.float64),
        )
        result["_spei_long_n"] = kernels.spei_to_unit_interval(
            result["spei_365d"].values.astype(np.float64), scale=1.0,
        )
        result["_dry_n"] = kernels.min_max_normalize(
            result["soil_dryness_persistence_30d"].values.astype(np.float64),
        )
        result["_chronic_n"] = kernels.min_max_normalize(
            result["chronic_drought_functional"].values.astype(np.float64),
        )
        result["_ss_n"] = kernels.min_max_normalize(
            result["shrink_swell_exposure"].values.astype(np.float64),
        )
        return result

    def _compute_hazard_index(self, result: pd.DataFrame) -> pd.DataFrame:
        hi = self.config.hazard_index
        clip = self.config.clipping
        idx = kernels.drought_hazard_index(
            result["_cwd_med_n"].values, result["_spei_long_n"].values,
            result["_dry_n"].values, result["_chronic_n"].values,
            result["_ss_n"].values,
            w_cwd_medium=hi.w_cwd_medium,
            w_spei_long=hi.w_spei_long,
            w_dryness_persistence=hi.w_dryness_persistence,
            w_chronic=hi.w_chronic,
            w_shrink_swell=hi.w_shrink_swell,
            scale=hi.sigmoid_scale, center=hi.sigmoid_center,
        )
        result["drought_hazard_index"] = np.round(
            np.clip(idx, clip.index_min, clip.index_max), 6,
        )
        result = result.drop(
            columns=["_cwd_med_n", "_spei_long_n", "_dry_n", "_chronic_n", "_ss_n"],
        )
        return result
