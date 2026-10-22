"""Ice accretion hazard model pipeline."""

from __future__ import annotations

import logging
import uuid

import numpy as np
from hazard_platform.foundation.numerics import (
    kernels as _numerics,
)
import pandas as pd

from hazard_platform.foundation.accretion import kernels as _accretion_kernels
from hazard_platform.foundation.temporal import panels as _panels
from hazard_platform.foundation.uncertainty.confidence import default_hazard_confidence
from hazard_platform.hazards.ice import kernels
from hazard_platform.hazards.ice.config import IceHazardModelConfig

logger = logging.getLogger(__name__)


class IceHazardPipeline:
    """Orchestrates the ice accretion hazard model.

    Sections: validation -> freezing opportunity -> phase partition ->
    liquid equivalent -> near-freezing precip -> wetness retention ->
    icing efficiency -> baseline -> temporal ops -> climatology ->
    chronic functional -> hazard index.

    Args:
        config: Ice hazard model configuration.
    """

    def __init__(self, config: IceHazardModelConfig | None = None) -> None:
        self.config = config or IceHazardModelConfig()
        self.run_id = str(uuid.uuid4())

    def run(
        self,
        met_df: pd.DataFrame,
        support_df: pd.DataFrame,
        source_forcing: str = "historical",
    ) -> pd.DataFrame:
        """Execute the ice accretion hazard pipeline.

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
        logger.info("Starting ice hazard pipeline (run_id=%s)", self.run_id)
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

        # S3: Freezing opportunity
        fc = cfg.freezing
        f_opp = kernels.freezing_opportunity(
            t_mean, t_min, t_max,
            t0=fc.t0_c, sigma=fc.sigma_c,
            cross_boost=fc.cross_boost, straddle_boost=fc.straddle_boost,
        )

        # S5: Phase partition + liquid equivalent
        pc = cfg.phase
        rain_frac = kernels.phase_fraction(t_mean, pc.rain_threshold_c, pc.snow_threshold_c)
        p_liq = kernels.liquid_equivalent_precipitation(precip, rain_frac, pc.snow_water_ratio)

        # S4: Near-freezing precipitation
        p_nf = kernels.near_freezing_precipitation(p_liq, f_opp)

        # S4b: ABSOLUTE ice accretion - the physical quantity the index lacks.
        # p_nf is the liquid-equivalent depth that fell as near-freezing
        # precipitation, which is exactly the Jones model's input. The index
        # below is a ranking; these three columns are in millimetres and kg/m
        # and can be checked against a design value or a measured accretion.
        ac = cfg.accretion
        req_daily = _accretion_kernels.equivalent_radial_ice_mm(
            p_nf, wind, hours=ac.accretion_hours,
        )
        req_standing = _accretion_kernels.accumulate_radial_ice_mm(
            req_daily, t_mean,
            melt_mm_per_degree_day=ac.melt_mm_per_degree_day,
            melt_threshold_c=ac.melt_threshold_c,
        )
        load = _accretion_kernels.ice_load_kg_m(
            req_standing, ac.conductor_diameter_mm,
        )

        # S6: Wetness retention
        w_ret = kernels.wetness_retention(rh, f_opp, cfg.wetness.rh_threshold_pct)

        # S7: Icing efficiency
        ec = cfg.efficiency
        eta = kernels.icing_efficiency(
            f_opp, rh, wind,
            rh_threshold=ec.rh_threshold_pct,
            wind_optimal=ec.wind_optimal_mps,
            wind_max=ec.wind_max_mps,
        )

        # S8: Icing baseline
        bc = cfg.baseline
        p_nf_norm = kernels.min_max_normalize(p_nf, axis=-1)
        i_base = kernels.icing_baseline(
            p_nf_norm, w_ret, eta, bc.w_precip, bc.w_retention, bc.w_efficiency,
        )

        # S9: Temporal operators
        # Partial windows during spin-up: a plain trailing window is NaN
        # for its first k-1 days, the composite index reads that as zero,
        # and the index then STEPS on the day the window fills.
        cum_3 = kernels.rolling_sum_partial(i_base, 3)
        cum_7 = kernels.rolling_sum_partial(i_base, 7)
        cum_30 = kernels.rolling_sum_partial(i_base, 30)
        exc_7 = kernels.rolling_exceedance_count_partial(
            i_base, 7, cfg.temporal.exceedance_threshold,
        )

        # S10: Climatology. Every cell in a panel shares one date axis,
        # so the month vector is shared too.
        months = panel.dates.month.to_numpy().astype(np.int32)
        clim_mean = kernels.monthly_climatology_panel(i_base, months)
        clim_std = kernels.monthly_climatology_std_panel(i_base, months)
        clim_mean_ts = kernels.monthly_climatology_series_panel(clim_mean, months)
        i_anom = kernels.anomaly_panel(i_base, months, clim_mean)
        i_anom_norm = kernels.normalized_anomaly_panel(i_anom, months, clim_std)
        pct = kernels.empirical_percentile_rank_panel(i_base)

        # S12: Chronic functional
        d_ice = kernels.chronic_icing_functional(i_base, cfg.chronic.kappa)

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
            "freezing_opportunity": np.round(flat(f_opp), 4),
            "liquid_equivalent_precipitation": np.round(flat(p_liq), 3),
            "near_freezing_precipitation": np.round(flat(p_nf), 3),
            "wetness_retention": np.round(flat(w_ret), 4),
            "icing_efficiency": np.round(flat(eta), 4),
            "icing_baseline": np.round(flat(i_base), 6),
            "radial_ice_mm": np.round(flat(req_daily), 4),
            "standing_radial_ice_mm": np.round(flat(req_standing), 4),
            "ice_load_kg_m": np.round(flat(load), 5),
            "cumulative_icing_exposure_3d": np.round(flat(cum_3), 4),
            "cumulative_icing_exposure_7d": np.round(flat(cum_7), 4),
            "cumulative_icing_exposure_30d": np.round(flat(cum_30), 4),
            "chronic_icing_functional": np.round(flat(d_ice), 4),
            "icing_exceedance_count_7d": np.round(flat(exc_7), 0),
            "icing_climatology_mean": np.round(flat(clim_mean_ts), 6),
            "icing_anomaly": np.round(flat(i_anom), 6),
            "icing_anomaly_normalized": np.round(flat(i_anom_norm), 4),
            "icing_percentile": np.round(flat(pct), 2),
            "coverage_flag": flat(coverage).astype(bool),
            "_panel_cell_rank": np.repeat(panel.cell_rank, n_days),
        })

    def _apply_global_normalization(self, result: pd.DataFrame) -> pd.DataFrame:
        for col, alias in [
            ("near_freezing_precipitation", "_pnf_n"),
            ("wetness_retention", "_wret_n"),
            ("icing_efficiency", "_eta_n"),
            ("cumulative_icing_exposure_7d", "_cum_n"),
            ("chronic_icing_functional", "_chronic_n"),
            ("icing_anomaly", "_anom_n"),
        ]:
            result[alias] = kernels.min_max_normalize(result[col].values.astype(np.float64))


        # FIXED REFERENCE for the index term, not this run's
        # extremes. min-max made the index a statement about the
        # call rather than the world: not comparable between places
        # or runs, and depressing every pooled validation number.
        # See foundation.numerics.kernels.normalize_to_reference.
        result["_radial_n"] = _numerics.normalize_to_reference(
            result["radial_ice_mm"].values.astype(np.float64),
            self.config.normalisation.radial_ice_reference_mm,
            label="ice radial_ice_mm",
        )
        return result

    def _compute_hazard_index(self, result: pd.DataFrame) -> pd.DataFrame:
        hi = self.config.hazard_index
        result["ice_hazard_index"] = kernels.ice_hazard_index(
            result["_pnf_n"].values, result["_wret_n"].values,
            result["_eta_n"].values, result["_cum_n"].values,
            result["_chronic_n"].values, result["_anom_n"].values,
            radial_n=result["_radial_n"].values,
            d1=hi.d1_precip, d2=hi.d2_retention, d3=hi.d3_efficiency,
            d4=hi.d4_cumulative, d5=hi.d5_chronic, d6=hi.d6_anomaly,
            d0=hi.d0_radial,
            scale=hi.sigmoid_scale, center=hi.sigmoid_center,
        )
        result = result.drop(columns=[
            "_pnf_n", "_wret_n", "_eta_n", "_cum_n", "_chronic_n", "_anom_n",
            "_radial_n",
        ])
        result["ice_hazard_index"] = np.round(result["ice_hazard_index"], 6)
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
