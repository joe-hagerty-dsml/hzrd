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

from hazard_platform.foundation.temporal import panels as _panels
from hazard_platform.foundation.uncertainty.confidence import default_hazard_confidence
from hazard_platform.hazards.drought import kernels
from hazard_platform.hazards.drought.config import DroughtHazardModelConfig

logger = logging.getLogger(__name__)


#: Internal name -> persisted name for the five normalized terms the composite
#: index is a weighted sum of. Kept in one place so the pipeline, the schema and
#: the weight-fitting script cannot disagree about what the components are.
_COMPONENT_COLUMNS: dict[str, str] = {
    "_cwd_med_n": "component_cwd_medium_n",
    "_spei_long_n": "component_spei_long_n",
    "_dry_n": "component_dryness_persistence_n",
    "_chronic_n": "component_chronic_n",
    "_ss_n": "component_shrink_swell_n",
}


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
        hydrology = self._align_hydrology(met, hydrology_df)

        results = [
            self._process_panel(block, met, support_lookup, hydrology)
            for block in blocks
        ]
        result = (
            results[0]
            if len(results) == 1
            else _panels.restore_panel_order(
                pd.concat(results, ignore_index=True),
            )
        )
        if len(results) == 1:
            result = result.drop(columns=["_panel_cell_rank"])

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

    def _align_hydrology(
        self, met: pd.DataFrame, hydrology_df: pd.DataFrame | None,
    ) -> dict | None:
        """Join upstream hydrology onto the panel-sorted met frame in one pass.

        Returns ``None`` when nothing usable was supplied. Otherwise the
        dict carries flat ``saturation`` / ``p_eff`` arrays aligned to
        ``met``, plus the set of cells that actually have upstream rows.
        Cells outside that set fall back to the precipitation proxy,
        exactly as when no frame is supplied at all - the per-cell
        version made the same distinction with a per-cell dict lookup.
        """
        if hydrology_df is None or len(hydrology_df) == 0:
            return None

        hydro = hydrology_df.copy()
        hydro["date"] = pd.to_datetime(hydro["date"])
        keys = ["h3_index_res9", "date"]
        # Left-join keeps met's row order, so the result indexes 1:1 with
        # the panels built from it.
        joined = met[keys].merge(
            hydro.drop_duplicates(subset=keys), on=keys, how="left",
        )
        precip = (
            met["precipitation_mm"].to_numpy(dtype=np.float64)
            if "precipitation_mm" in met.columns
            else np.zeros(len(met), dtype=np.float64)
        )
        saturation = np.clip(
            np.nan_to_num(
                joined["saturation_ratio"].to_numpy(dtype=np.float64)
                if "saturation_ratio" in joined.columns
                else np.zeros(len(met)),
                nan=0.0,
            ),
            0.0, 1.0,
        )
        if "effective_precipitation_mm" in joined.columns:
            p_eff = np.nan_to_num(
                joined["effective_precipitation_mm"].to_numpy(dtype=np.float64),
                nan=0.0,
            )
        else:
            # The per-cell merge defaulted the column to raw precip.
            p_eff = np.nan_to_num(precip, nan=0.0)
        return {
            "saturation": saturation,
            "p_eff": p_eff,
            "cells": set(hydro["h3_index_res9"].unique()),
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

    def _resolve_hydrology_panel(
        self,
        panel: _panels.CellPanel,
        precip: np.ndarray,
        hydrology: dict | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Panel form of the saturation / effective-precip resolution.

        Returns ``(saturation_ratio, p_eff_mm)`` panels. Cells with
        upstream rows take the joined values; the rest fall back to the
        coarse ``min(rolling_mean(precip / 5mm), 1)`` proxy, which only
        feeds dryness-persistence - the SPEI / CWD core does not depend
        on it.
        """
        cfg = self.config
        proxy = np.minimum(precip / 5.0, 1.0)
        fallback_sat = kernels.wetness_persistence(
            proxy, window=max(cfg.persistence.window_days, 2),
        )
        fallback_sat = np.where(np.isnan(fallback_sat), 0.0, fallback_sat)
        if hydrology is None:
            return fallback_sat, precip

        has_upstream = np.array(
            [c in hydrology["cells"] for c in panel.cells], dtype=bool,
        )[:, None]
        sat = np.where(
            has_upstream, panel.gather(hydrology["saturation"]), fallback_sat,
        )
        p_eff = np.where(
            has_upstream, panel.gather(hydrology["p_eff"]), precip,
        )
        return sat, p_eff

    def _process_panel(
        self,
        panel: _panels.CellPanel,
        met: pd.DataFrame,
        support_lookup: dict[str, dict],
        hydrology: dict | None,
    ) -> pd.DataFrame:
        """Run every section for a whole ``(n_cells, n_days)`` panel.

        Each kernel below is the call the per-cell version made, handed a
        2-D panel instead of a 1-D series: elementwise kernels broadcast,
        the window kernels reduce along the time (last) axis, and SPEI
        and the climatology have explicit ``*_panel`` counterparts.
        """
        cfg = self.config
        n_cells, n_days = panel.n_cells, panel.n_days
        shape = (n_cells, n_days)
        support = [support_lookup[c] for c in panel.cells]

        def _met(name: str, default: float) -> np.ndarray:
            if name in met.columns:
                return panel.gather(met[name].to_numpy(dtype=np.float64))
            return np.full(shape, default, dtype=np.float64)

        def per_cell(key: str, default: float) -> np.ndarray:
            return np.array(
                [float(s.get(key, default)) for s in support], dtype=np.float64,
            )[:, None]

        # Validation (was _extract_arrays)
        t_min = kernels.validate_range(
            _met("temperature_min_c", np.nan),
            cfg.validation.temp_min_c, cfg.validation.temp_max_c,
        )
        t_max = kernels.validate_range(
            _met("temperature_max_c", np.nan),
            cfg.validation.temp_min_c, cfg.validation.temp_max_c,
        )
        if "temperature_mean_c" in met.columns:
            t_mean = kernels.validate_range(
                _met("temperature_mean_c", np.nan),
                cfg.validation.temp_min_c, cfg.validation.temp_max_c,
            )
        else:
            t_mean = 0.5 * (t_min + t_max)
        precip = np.maximum(
            kernels.validate_range(
                _met("precipitation_mm", 0.0), 0.0, cfg.validation.precip_max_mm,
            ),
            0.0,
        )
        coverage = ~np.isnan(t_mean)

        # Section 2: ET0 + CWD
        ra = np.broadcast_to(
            per_cell("ra_mj_m2_day", cfg.et.default_ra_mj_m2_day), shape,
        )
        et0 = kernels.reference_et_hargreaves(t_mean, t_min, t_max, ra)
        et0 = np.nan_to_num(et0, nan=0.0)
        saturation, p_eff = self._resolve_hydrology_panel(panel, precip, hydrology)
        cwd = kernels.climatic_water_deficit(et0, p_eff)

        # Section 4: Cumulative CWD windows
        cwd_30 = kernels.cumulative_cwd(cwd, cfg.cwd.short_window_days)
        cwd_90 = kernels.cumulative_cwd(cwd, cfg.cwd.medium_window_days)
        cwd_180 = kernels.cumulative_cwd(cwd, cfg.cwd.long_window_days)
        cwd_365 = kernels.cumulative_cwd(cwd, cfg.cwd.annual_window_days)

        # Section 3: Antecedent precipitation + soil dryness persistence
        ap_30 = kernels.antecedent_precipitation(precip, cfg.cwd.short_window_days)
        ap_90 = kernels.antecedent_precipitation(precip, cfg.cwd.medium_window_days)
        dryness = kernels.soil_dryness_persistence(
            saturation, window=cfg.persistence.window_days,
        )

        # Section 5: SPEI-style z-score on windowed P-PET. Every cell in
        # a panel shares one date axis, so the month vector is shared.
        months = panel.dates.month.to_numpy().astype(np.int32)
        d_short = kernels.windowed_deficit(precip, et0, cfg.spei.short_window_days)
        d_long = kernels.windowed_deficit(precip, et0, cfg.spei.long_window_days)
        spei_90 = kernels.spei_panel(
            d_short, months,
            min_obs_for_std=cfg.spei.min_obs_for_std,
            clip_min=cfg.clipping.spei_min,
            clip_max=cfg.clipping.spei_max,
        )
        spei_365 = kernels.spei_panel(
            d_long, months,
            min_obs_for_std=cfg.spei.min_obs_for_std,
            clip_min=cfg.clipping.spei_min,
            clip_max=cfg.clipping.spei_max,
        )

        # Section 6: Shrink-swell exposure
        clay = np.broadcast_to(per_cell("clay_fraction", 0.20), shape)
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

        # Section 9: Climatology + anomaly + percentile on desiccation
        clim_mean = kernels.monthly_climatology_panel(desiccation, months)
        clim_mean_ts = kernels.monthly_climatology_series_panel(clim_mean, months)
        anom = kernels.anomaly_panel(desiccation, months, clim_mean)
        pct = kernels.empirical_percentile_rank_panel(desiccation)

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
            "min_temperature": np.round(flat(t_min), 2),
            "max_temperature": np.round(flat(t_max), 2),
            "mean_temperature": np.round(flat(t_mean), 2),
            "precipitation": np.round(flat(precip), 2),
            "et0_mm": np.round(flat(et0), 3),
            "cwd_mm": np.round(flat(cwd), 3),
            "cwd_30d": np.round(flat(cwd_30), 3),
            "cwd_90d": np.round(flat(cwd_90), 3),
            "cwd_180d": np.round(flat(cwd_180), 3),
            "cwd_365d": np.round(flat(cwd_365), 3),
            "antecedent_precipitation_30d": np.round(flat(ap_30), 3),
            "antecedent_precipitation_90d": np.round(flat(ap_90), 3),
            "spei_90d": np.round(flat(spei_90), 4),
            "spei_365d": np.round(flat(spei_365), 4),
            "soil_dryness_persistence_30d": np.round(flat(dryness), 4),
            "desiccation_favorability": np.round(flat(desiccation), 4),
            "shrink_swell_susceptibility": np.round(flat(sus), 4),
            "shrink_swell_exposure": np.round(flat(ss_exposure), 4),
            "chronic_drought_functional": np.round(flat(chronic), 4),
            "drought_climatology_mean": np.round(flat(clim_mean_ts), 6),
            "drought_anomaly": np.round(flat(anom), 6),
            "drought_percentile": np.round(flat(pct), 2),
            "coverage_flag": flat(coverage).astype(bool),
            "_panel_cell_rank": np.repeat(panel.cell_rank, n_days),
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
        # Persist the five normalized components the composite is built from.
        # They were dropped as internals, which made the shipped weights
        # impossible to check against outcomes: without the inputs there is
        # nothing to re-fit, and validation could only score the finished index.
        # Exposing them is what let the weights be optimised - see
        # examples/fit_drought_weights.py.
        for internal, public in _COMPONENT_COLUMNS.items():
            result[public] = np.round(result[internal], 6)
        result = result.drop(columns=list(_COMPONENT_COLUMNS))
        return result
