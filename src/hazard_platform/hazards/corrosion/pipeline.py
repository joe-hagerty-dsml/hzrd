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

from hazard_platform.foundation.corrosivity import kernels as _corrosivity_kernels
from hazard_platform.foundation.temporal import panels as _panels
from hazard_platform.foundation.temporal import rolling as _temporal_rolling
from hazard_platform.foundation.uncertainty.confidence import default_hazard_confidence
from hazard_platform.foundation.numerics import kernels as _numerics
from hazard_platform.hazards.corrosion import kernels
from hazard_platform.hazards.corrosion.config import CorrosionHazardModelConfig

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
        chem = self._align_chemistry(met, chem_df)

        all_results = [
            self._process_panel(block, met, chem, support_lookup)
            for block in blocks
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

    def _align_chemistry(
        self, met: pd.DataFrame, chem_df: pd.DataFrame | None,
    ) -> dict[str, np.ndarray]:
        """Join the chemistry frame onto the panel-sorted met frame once.

        The per-cell version merged each cell's chemistry on ``date``
        alone, inside that cell. Joining on ``(cell, date)`` across the
        whole frame is the same thing done in one pass, and keeps met's
        row order so the result indexes 1:1 with the panels built from
        it. Unmatched rows become 0.0, as the per-cell ``fillna(0.0)``
        did.
        """
        n = len(met)
        zeros = np.zeros(n, dtype=np.float64)
        columns = (
            "chloride_dry_mg_m2_day",
            "chloride_wet_mg_m2_day",
            "chloride_total_mg_m2_day",
            "chloride_concentration_mg_l",
            "sulfur_dry_mg_m2_day",
            "sulfur_nitrogen_wet_mg_m2_day",
        )
        # Measured deposition for ISO 9223, carried separately because these
        # must keep their NaNs: the loading columns are zero-filled, and a
        # zero-filled "measurement" is indistinguishable from a real reading of
        # zero deposition, which would silently feed the dose-response a
        # fabricated clean-air site wherever the grid has no coverage.
        optional = (
            "iso_chloride_deposition_mg_m2_day",
            "iso_sulfur_dioxide_deposition_mg_m2_day",
        )
        if chem_df is None or len(chem_df) == 0 or "date" not in chem_df.columns:
            return {c: zeros.copy() for c in columns} | {"has_total": False}

        chem = chem_df.copy()
        chem["date"] = pd.to_datetime(chem["date"])
        keys = ["h3_index_res9", "date"]
        joined = met[keys].merge(
            chem.drop_duplicates(subset=keys), on=keys, how="left",
        )
        out = {
            c: (
                np.nan_to_num(joined[c].to_numpy(dtype=np.float64), nan=0.0)
                if c in joined.columns
                else zeros.copy()
            )
            for c in columns
        }
        # The per-cell version only substituted dry+wet for total when
        # the column was absent entirely; a present-but-NaN total became
        # 0.0 via fillna.
        out["has_total"] = "chloride_total_mg_m2_day" in joined.columns
        for name in optional:
            if name in joined.columns:
                out[name] = joined[name].to_numpy(dtype=np.float64)
        return out

    def _process_panel(
        self,
        panel: _panels.CellPanel,
        met: pd.DataFrame,
        chem: dict,
        support_lookup: dict[str, dict],
    ) -> pd.DataFrame:
        """Run every section for a whole ``(n_cells, n_days)`` panel.

        Each kernel below is the call the per-cell version made, handed a
        2-D panel instead of a 1-D series: elementwise kernels broadcast,
        the rolling and wet-dry-cycle kernels reduce along the time (last)
        axis, and the climatology kernels have ``*_panel`` counterparts.
        """
        cfg = self.config
        n_cells, n_days = panel.n_cells, panel.n_days
        shape = (n_cells, n_days)
        support = [support_lookup[c] for c in panel.cells]

        def _met(name: str, default: float | np.ndarray) -> np.ndarray:
            if name in met.columns:
                return panel.gather(met[name].to_numpy(dtype=np.float64))
            if isinstance(default, np.ndarray):
                return default
            return np.full(shape, default, dtype=np.float64)

        # Extract met arrays
        rh_mean = _met("relative_humidity_mean_pct", 70.0)
        rh_max = _met("relative_humidity_max_pct", rh_mean + 10.0)
        precip = _met("precipitation_mm", 0.0)
        temp_mean = _met("temperature_mean_c", 15.0)

        def _chem_optional(name: str) -> np.ndarray | None:
            """A chemistry column if it is present and usable, else None.

            Used for the measured-deposition fields that ISO 9223 wants
            directly. Returning None rather than a default keeps "no
            measurement" distinguishable from "a measurement of zero", which
            matters because zero deposition is a valid reading.
            """
            if name not in chem:
                return None
            values = panel.gather(chem[name])
            return None if not np.isfinite(values).any() else values

        # Extract chemistry arrays
        cl_dry = panel.gather(chem["chloride_dry_mg_m2_day"])
        cl_wet = panel.gather(chem["chloride_wet_mg_m2_day"])
        cl_total = (
            panel.gather(chem["chloride_total_mg_m2_day"])
            if chem["has_total"]
            else cl_dry + cl_wet
        )
        cl_conc = panel.gather(chem["chloride_concentration_mg_l"])
        s_dry = panel.gather(chem["sulfur_dry_mg_m2_day"])
        sn_wet = panel.gather(chem["sulfur_nitrogen_wet_mg_m2_day"])

        # Section 2: Validation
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

        # Section 3: Time-of-wetness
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

        # Section 4: Chloride loading
        cl_cfg = cfg.chloride
        cl_load = kernels.chloride_loading(
            cl_dry, cl_wet, cl_total, cl_conc,
            w_dry=cl_cfg.w_dry, w_wet=cl_cfg.w_wet,
            w_total=cl_cfg.w_total, w_conc=cl_cfg.w_conc,
        )

        # Section 5: Sulfur loading
        s_cfg = cfg.sulfur
        s_load = kernels.sulfur_loading(
            s_dry, sn_wet, w_dry=s_cfg.w_dry, w_wet=s_cfg.w_wet,
        )

        # Section 6: Marine enhancement
        marine_exp = np.array(
            [float(s.get("marine_exposure_index", 0.0)) for s in support],
            dtype=np.float64,
        )
        cl_marine = kernels.marine_enhanced_chloride(
            cl_load, marine_exp[:, None], alpha=cfg.marine.alpha,
        )

        # Section 6b: ABSOLUTE corrosion rate - ISO 9223:2012 dose-response.
        # Placed AFTER the marine enhancement deliberately: marine aerosol is
        # the chloride source, so feeding the un-enhanced loading would
        # understate a coastal site badly. The index below is a domain-relative
        # ranking; this is micrometres per year, comparable against a measured
        # mass loss or an asset-life calculation.
        #
        # The standard takes ANNUAL AVERAGES and returns a FIRST-YEAR rate, so
        # every input is a rolling-annual mean: evaluating it on a single day's
        # humidity would return "the annual rate implied if today lasted a
        # year", which is not a daily increment and matches nothing measured.
        iso_cfg = cfg.iso9223
        rate_um_yr = np.full(s_load.shape, np.nan, dtype=np.float64)
        if iso_cfg.enabled:
            window = iso_cfg.annual_window_days
            # ISO 9223 specifies TOTAL deposition rates as its inputs. Where a
            # measured deposition field is supplied it is used directly, rather
            # than through the loading blend above: that blend exists to feed
            # the composite index and mixes deposition with a concentration and
            # a set of weights chosen for ranking, which is not what the
            # dose-response was fitted on. Falling back to the blended
            # loadings keeps the column populated when no measurement is
            # available, and `iso9223_input` records which happened.
            measured_cl = _chem_optional("iso_chloride_deposition_mg_m2_day")
            measured_s = _chem_optional("iso_sulfur_dioxide_deposition_mg_m2_day")
            use_measured = measured_cl is not None and measured_s is not None
            cl_for_iso = measured_cl if use_measured else cl_marine
            s_for_iso = measured_s if use_measured else s_load
            iso_input = "measured" if use_measured else "blended-loading"
            annual = {
                name: _temporal_rolling.rolling_mean_partial(series, window)
                for name, series in (
                    ("s", s_for_iso), ("cl", cl_for_iso),
                    ("rh", rh_clean), ("t", temp_clean),
                )
            }
            rate_um_yr = _corrosivity_kernels.first_year_rate_um_yr(
                annual["s"], annual["cl"], annual["rh"], annual["t"],
            )
        else:
            iso_input = "disabled"

        # Section 7: Wet-dry cycling
        wetness_ind = kernels.wetness_indicator(
            rh_clean, precip_clean, temp_clean,
            rh_wet=tow_cfg.rh_wet_threshold_pct,
            precip_wet=tow_cfg.precip_wet_threshold_mm,
        )
        wd_cycles = kernels.wet_dry_cycle_count(
            wetness_ind, window=cfg.wet_dry.cycle_window_days,
        )

        # Section 8: Temperature modulation
        t_cfg = cfg.temperature
        f_temp = kernels.temperature_factor(
            temp_clean,
            gamma=t_cfg.gamma, t_ref=t_cfg.t_ref_c,
            t_floor=t_cfg.t_floor_c, t_ceiling=t_cfg.t_ceiling_c,
        )

        # Section 9: Corrosion baseline
        c_base = kernels.corrosion_baseline(tow, cl_marine, s_load, f_temp)

        # Section 10: Cumulative exposure
        cum_30 = kernels.rolling_cumulative_exposure(c_base, 30)
        cum_90 = kernels.rolling_cumulative_exposure(c_base, 90)
        cum_365 = kernels.rolling_cumulative_exposure(c_base, 365)

        # Section 11: Climatology + anomaly. Every cell in a panel shares
        # one date axis, so the month vector is shared too.
        months = panel.dates.month.to_numpy().astype(np.int32)
        clim_mean = kernels.monthly_climatology_panel(c_base, months)
        clim_std = kernels.monthly_climatology_std_panel(c_base, months)
        clim_mean_ts = kernels.monthly_climatology_series_panel(clim_mean, months)
        corr_anom = kernels.anomaly_panel(c_base, months, clim_mean)
        corr_anom_norm = kernels.normalized_anomaly_panel(
            corr_anom, months, clim_std,
        )
        pct_rank = kernels.empirical_percentile_rank_panel(c_base)

        # Section 13: Chronic functional
        d_corr = kernels.chronic_corrosion_functional(
            c_base, kappa=cfg.chronic.kappa,
        )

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
            # Core chemistry / wetness
            "chloride_loading": np.round(flat(cl_load), 4),
            "sulfur_loading": np.round(flat(s_load), 4),
            "corrosion_rate_um_yr": np.round(flat(rate_um_yr), 4),
            "iso9223_category": _corrosivity_kernels.corrosivity_category(
                flat(rate_um_yr),
            ),
            "iso9223_input": iso_input,
            "marine_chloride_loading": np.round(flat(cl_marine), 4),
            "time_of_wetness": np.round(flat(tow), 4),
            "wet_dry_cycles": np.round(flat(wd_cycles), 1),
            "temperature_factor": np.round(flat(f_temp), 4),
            "corrosion_baseline": np.round(flat(c_base), 6),
            # Temporal
            "tow_rolling_mean_30d": np.round(flat(tow_mean_30d), 4),
            "cumulative_corrosion_exposure_30d": np.round(flat(cum_30), 4),
            "cumulative_corrosion_exposure_90d": np.round(flat(cum_90), 4),
            "cumulative_corrosion_exposure_365d": np.round(flat(cum_365), 4),
            "chronic_corrosion_functional": np.round(flat(d_corr), 4),
            # Climatology
            "corrosion_climatology_mean": np.round(flat(clim_mean_ts), 6),
            "corrosion_anomaly": np.round(flat(corr_anom), 6),
            "corrosion_anomaly_normalized": np.round(flat(corr_anom_norm), 4),
            "corrosion_percentile": np.round(flat(pct_rank), 2),
            # Support
            "marine_exposure_index": flat(marine_exp),
            # Coverage
            "coverage_flag": flat(cov_cl).astype(bool),
            "_panel_cell_rank": np.repeat(panel.cell_rank, n_days),
        })

    def _apply_global_normalization(self, result: pd.DataFrame) -> pd.DataFrame:
        """Fixed references, each anchored on a quantity this model declares."""
        cfg = self.config
        v = cfg.validation
        # FIXED REFERENCES, each anchored on a quantity this model already
        # declares, replacing min-max against the run's own extremes. That
        # made the index a statement about whichever cells and days were in
        # the call - the comparability defect corrected for seven other
        # hazards and not for this one.
        for col, alias, reference in [
            # Time of wetness is a FRACTION of the window already.
            ("time_of_wetness", "_tow_norm", 1.0),
            # A deposition flux cannot exceed the ceiling the validation
            # block declares for its own input, times the marine
            # amplification the model declares it may apply.
            ("marine_chloride_loading", "_cl_norm",
             v.deposition_max_mg_m2_day * (1.0 + cfg.marine.alpha)),
            # A weighted mean of two fluxes, weights summing to one.
            ("sulfur_loading", "_s_norm", v.deposition_max_mg_m2_day),
            # A count of cycles in a k-day window cannot exceed the window.
            ("wet_dry_cycles", "_wd_norm", float(cfg.wet_dry.cycle_window_days)),
            # A k-day sum of a [0, 1] quantity cannot exceed k.
            ("cumulative_corrosion_exposure_30d", "_cum_norm",
             float(cfg.wet_dry.cycle_window_days)),
        ]:
            result[alias] = _numerics.normalize_to_reference(
                result[col].values.astype(np.float64), reference,
                label=f"corrosion {col}",
            )
        # chronic and anomaly carry weight 0.0 and are left unnormalised:
        # the chronic functional is an unbounded running cumsum with no
        # fixed reference to divide by, and an anomaly is a value minus its
        # own climatology, which works against an absolute-severity index.
        result["_chronic_norm"] = result[
            "chronic_corrosion_functional"
        ].values.astype(np.float64)
        result["_anom_norm"] = result["corrosion_anomaly"].values.astype(
            np.float64,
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
