"""Flood Support hazard model pipeline.

Foundation-consuming greenfield pipeline (Phase E). Per-cell daily
processing:

1.  Validation
2.  Precipitation phase partition (foundation.phase) -> liquid / snow split
3.  Snowpack bucket + melt (foundation.energy_balance.melt_support)
4.  Total water input W = P_liq + melt
5.  Runoff generation (foundation.hydrology) -> Hortonian + saturation excess
6.  Antecedent wetness (foundation.hydrology antecedent / persistence)
7.  Terrain routing: TWI + relief (foundation.terrain), flow concentration,
    ponding, shallow groundwater (foundation.hydrology)
8.  Multi-duration storm-burst intensity (local)
9.  Static inundation susceptibility (local)
10. Flood favorability composite (local)
11. Chronic flood functional (foundation.temporal.rolling)
12. Monthly climatology + anomaly + percentile rank (local)
13. Composite flood hazard index (local sigmoid)
"""

from __future__ import annotations

import logging
import uuid

import numpy as np
import pandas as pd

from hazard_platform.foundation.uncertainty.confidence import default_hazard_confidence
from hazard_platform.hazards.flood import kernels
from hazard_platform.hazards.flood.config import FloodHazardModelConfig
from hazard_platform.hazards.flood.schemas import HAZARD_DAILY_FLOOD

logger = logging.getLogger(__name__)


class FloodHazardPipeline:
    """Orchestrates the Flood Support hazard model on per-cell daily data."""

    def __init__(self, config: FloodHazardModelConfig | None = None) -> None:
        self.config = config or FloodHazardModelConfig()
        self.run_id = str(uuid.uuid4())

    def run(
        self,
        met_df: pd.DataFrame,
        support_df: pd.DataFrame,
        hydrology_df: pd.DataFrame | None = None,
        source_forcing: str = "historical",
    ) -> pd.DataFrame:
        """Execute the flood pipeline.

        Args:
            met_df: Daily meteorology with columns ``h3_index_res9, date,
                temperature_min_c, temperature_max_c, precipitation_mm``
                and optionally ``temperature_mean_c, relative_humidity_pct,
                solar_radiation_wm2``.
            support_df: Cell-static support with ``h3_index_res9,
                grid_cell_id, h3_res7, h3_res8, centroid_lat,
                centroid_lon`` and optionally ``slope_deg, elevation_m,
                reference_elevation_m, flow_accumulation, hsg, awc_mm``.
            hydrology_df: Optional upstream foundation hydrology output
                with ``h3_index_res9, date, saturation_ratio`` and
                optionally ``drainage_mm``. When absent, saturation is
                evolved locally from the infiltration balance so the
                runoff coefficient still responds to wetting.
            source_forcing: Provenance label.

        Returns:
            DataFrame matching ``gold.grid_daily_flood``.
        """
        logger.info("Starting flood hazard pipeline (run_id=%s)", self.run_id)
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
        coverage = (
            result["coverage_flag"].fillna(False).astype(bool).to_numpy()
            if "coverage_flag" in result.columns
            else np.ones(len(result), dtype=bool)
        )
        result["confidence_score"] = default_hazard_confidence(coverage)

        # Emit columns in registered-schema order so the frame can be
        # handed to Spark against gold.grid_daily_flood without a reorder.
        result = result[[f.name for f in HAZARD_DAILY_FLOOD.fields]]

        logger.info("Flood pipeline complete: %d rows", len(result))
        return result

    # ---------------------------------------------------------------- helpers

    def _build_support_lookup(self, support_df: pd.DataFrame) -> dict[str, dict]:
        cfg = self.config

        def _num(row: pd.Series, name: str, default: float) -> float:
            value = row.get(name, default)
            if value is None or (isinstance(value, float) and np.isnan(value)):
                return default
            return float(value)

        out: dict[str, dict] = {}
        for _, row in support_df.iterrows():
            hsg = row.get("hsg", "B")
            out[row["h3_index_res9"]] = {
                "grid_cell_id": row.get("grid_cell_id", ""),
                "h3_res7": row.get("h3_res7", ""),
                "h3_res8": row.get("h3_res8", ""),
                "centroid_lat": _num(row, "centroid_lat", 0.0),
                "centroid_lon": _num(row, "centroid_lon", 0.0),
                "slope_deg": _num(row, "slope_deg", cfg.terrain.default_slope_deg),
                "elevation_m": _num(
                    row, "elevation_m", cfg.terrain.default_elevation_m,
                ),
                "reference_elevation_m": _num(
                    row, "reference_elevation_m",
                    _num(row, "elevation_m", cfg.terrain.default_elevation_m),
                ),
                "flow_accumulation": _num(
                    row, "flow_accumulation",
                    cfg.terrain.default_flow_accumulation,
                ),
                "hsg": str(hsg) if hsg is not None else "B",
                "awc_mm": _num(row, "awc_mm", cfg.runoff.default_awc_mm),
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
        rh = np.clip(
            np.nan_to_num(
                kernels.validate_range(
                    _col("relative_humidity_pct", cfg.phase.default_rh_pct),
                    cfg.validation.rh_min_pct, cfg.validation.rh_max_pct,
                ),
                nan=cfg.phase.default_rh_pct,
            ),
            1.0, 100.0,
        )
        radiation = np.clip(
            np.nan_to_num(
                _col("solar_radiation_wm2", cfg.snowpack.default_radiation_wm2),
                nan=cfg.snowpack.default_radiation_wm2,
            ),
            0.0, cfg.validation.radiation_max_wm2,
        )
        return {
            "t_min": t_min, "t_max": t_max, "t_mean": t_mean,
            "precip": precip, "rh": rh, "radiation": radiation,
        }

    def _resolve_saturation(
        self,
        n: int,
        dates: pd.Series,
        hydrology: pd.DataFrame | None,
    ) -> tuple[np.ndarray | None, np.ndarray]:
        """Align upstream saturation + drainage when hydrology is supplied.

        Returns ``(saturation_or_None, drainage_mm)``. A ``None``
        saturation tells the caller to evolve the local water balance
        instead; drainage falls back to zeros, which makes the
        groundwater recursion depend on saturation and TWI only.
        """
        if hydrology is None or len(hydrology) == 0:
            return None, np.zeros(n, dtype=np.float64)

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
        drain = np.nan_to_num(
            aligned.get(
                "drainage_mm", pd.Series(np.zeros(n)),
            ).values.astype(np.float64),
            nan=0.0,
        )
        return sat, drain

    def _runoff_balance(
        self,
        water_input: np.ndarray,
        support: dict,
        saturation_upstream: np.ndarray | None,
        et0: np.ndarray,
    ) -> dict[str, np.ndarray]:
        """Sequential runoff / infiltration balance.

        Runs day by day because the runoff coefficient depends on the
        current saturation, which in turn depends on the previous day's
        infiltration. Every physics step inside the loop is a foundation
        delegate; only the sequencing is local.

        When no upstream foundation hydrology is supplied the local store
        also drains above field capacity and loses water to ET, both via
        foundation kernels. Without that recovery the store would fill
        monotonically and pin the runoff coefficient at its wet maximum
        for the remainder of the series.
        """
        cfg = self.config
        n = len(water_input)
        hsg = np.array([support["hsg"]], dtype=object)
        slope = np.array([support["slope_deg"]], dtype=np.float64)

        capacity = kernels.storage_capacity(
            np.array([support["awc_mm"]], dtype=np.float64),
        )
        i_cap = kernels.infiltration_capacity_from_hsg(
            hsg,
            hsg_to_value=cfg.runoff.hsg_to_infiltration_mm_day,
            default=cfg.runoff.infiltration_default_mm_day,
        )

        field_capacity = capacity * cfg.runoff.field_capacity_fraction

        coef = np.zeros(n, dtype=np.float64)
        runoff = np.zeros(n, dtype=np.float64)
        infil = np.zeros(n, dtype=np.float64)
        excess = np.zeros(n, dtype=np.float64)
        saturation = np.zeros(n, dtype=np.float64)
        local_drainage = np.zeros(n, dtype=np.float64)

        cap = float(capacity[0])
        storage = 0.0
        for i in range(n):
            if saturation_upstream is not None:
                sat_i = float(saturation_upstream[i])
            else:
                sat_i = float(storage / cap) if cap > 0 else 0.0
            saturation[i] = min(max(sat_i, 0.0), 1.0)

            c = kernels.runoff_coefficient(
                hsg=hsg, slope_deg=slope,
                saturation=np.array([saturation[i]], dtype=np.float64),
                hsg_to_base=cfg.runoff.hsg_to_base,
                base_default=cfg.runoff.base_default,
                slope_factor=cfg.runoff.slope_factor,
                saturation_factor=cfg.runoff.saturation_factor,
            )
            w = np.array([water_input[i]], dtype=np.float64)
            r = kernels.surface_runoff(w, c)
            p_eff = kernels.effective_precipitation(w, r)
            remaining = np.array([max(cap - storage, 0.0)], dtype=np.float64)
            inf = kernels.actual_infiltration(
                p_eff_mm=p_eff, i_cap_mm=i_cap, capacity_remaining_mm=remaining,
            )
            exc = kernels.infiltration_excess(p_eff, inf)

            coef[i] = float(c[0])
            runoff[i] = float(r[0])
            infil[i] = float(inf[0])
            excess[i] = float(exc[0])

            # Local storage is only used when no upstream hydrology is
            # supplied; it is a coarse stand-in for the full foundation
            # soil-water balance, not a replacement for it. It gains
            # infiltration and loses drainage + ET so it can recover
            # between storms.
            if saturation_upstream is None:
                wetted = np.array([min(storage + infil[i], cap)], dtype=np.float64)
                drain = kernels.drainage_above_field_capacity(
                    wetted, field_capacity_mm=field_capacity, k_drain=cfg.runoff.k_drain,
                )
                eta = kernels.actual_evapotranspiration(
                    et0[i:i + 1], np.array([saturation[i]], dtype=np.float64),
                )
                local_drainage[i] = float(drain[0])
                storage = float(
                    np.clip(wetted[0] - drain[0] - eta[0], 0.0, cap),
                )

        return {
            "runoff_coefficient": coef,
            "surface_runoff": runoff,
            "infiltration": infil,
            "infiltration_excess": excess,
            "saturation": saturation,
            "local_drainage": local_drainage,
        }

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
        t_mean_safe = np.nan_to_num(arr["t_mean"], nan=0.0)

        # Section 2: phase partition
        t_wet = kernels.wet_bulb_proxy(t_mean_safe, arr["rh"])
        f_liq = kernels.liquid_fraction(
            t_wet, t_phase_c=cfg.phase.t_phase_c, slope=cfg.phase.slope,
        )
        f_snow = kernels.snow_fraction(f_liq)
        p_liq = kernels.liquid_precipitation(arr["precip"], f_liq)
        p_snow = kernels.snowfall_swe(arr["precip"], f_snow)

        # Section 3: snowpack + melt. The foundation melt kernel takes a
        # surface temperature; the flood model has no roughness or
        # land-cover inputs to drive the full surface-temperature proxy,
        # so mean air temperature is used directly as the surface proxy.
        radiation_norm = np.clip(arr["radiation"] / 1000.0, 0.0, 1.0)
        melt_sup = kernels.melt_support(
            t_mean_safe,
            radiation_norm=radiation_norm,
            temp_scale_c=cfg.snowpack.melt_temp_scale_c,
            rad_weight=cfg.snowpack.melt_rad_weight,
        )
        swe_start, melt = kernels.snowpack_balance(
            p_snow, melt_sup,
            max_melt_rate_mm_day=cfg.snowpack.max_melt_rate_mm_day,
            initial_swe_mm=cfg.snowpack.initial_swe_mm,
        )
        snow_state = kernels.snow_state_indicator(
            swe_start, swe_reference_mm=cfg.snowpack.swe_reference_mm,
        )
        ros = kernels.rain_on_snow_support(f_liq, snow_state)

        # Section 4: total water input
        water_input = kernels.total_water_input(p_liq, melt)

        # Section 5: runoff generation. ET0 drives the local soil-store
        # recovery used when no upstream hydrology frame is supplied.
        et0 = np.nan_to_num(
            kernels.reference_et_hargreaves(
                t_mean_safe,
                np.nan_to_num(arr["t_min"], nan=0.0),
                np.nan_to_num(arr["t_max"], nan=0.0),
                np.full(n, cfg.runoff.default_ra_mj_m2_day, dtype=np.float64),
            ),
            nan=0.0,
        )
        sat_upstream, drainage = self._resolve_saturation(n, dates, hydrology)
        balance = self._runoff_balance(water_input, support, sat_upstream, et0)
        runoff_total = kernels.total_runoff(
            balance["surface_runoff"], balance["infiltration_excess"],
        )
        # Without an upstream frame, the locally-modelled drainage feeds the
        # groundwater recursion instead of a column of zeros.
        if sat_upstream is None:
            drainage = balance["local_drainage"]

        # Section 6: antecedent wetness
        ap_3 = kernels.antecedent_precipitation(
            arr["precip"], cfg.antecedent.short_window_days,
        )
        ap_7 = kernels.antecedent_precipitation(
            arr["precip"], cfg.antecedent.medium_window_days,
        )
        ap_30 = kernels.antecedent_precipitation(
            arr["precip"], cfg.antecedent.long_window_days,
        )
        sat_persist = kernels.wetness_persistence(
            balance["saturation"], window=cfg.antecedent.persistence_window_days,
        )
        awi = kernels.antecedent_wetness_index(
            ap_7, sat_persist,
            saturating_precip_mm=cfg.antecedent.saturating_precip_mm,
            w_precip=cfg.antecedent.w_precip,
            w_saturation=cfg.antecedent.w_saturation,
        )

        # Section 7: terrain routing
        flow_accum = np.full(n, support["flow_accumulation"], dtype=np.float64)
        slope_arr = np.full(n, support["slope_deg"], dtype=np.float64)
        twi = kernels.topographic_wetness_index(
            flow_accum, slope_arr, cfg.terrain.twi_epsilon,
        )
        relief = kernels.relief_position(
            np.full(n, support["elevation_m"], dtype=np.float64),
            support["reference_elevation_m"],
            cfg.terrain.relief_half_range_m,
        )
        flow_conc = kernels.flow_concentration(runoff_total, flow_accum)
        ponding = kernels.ponding_proxy(
            flow_concentration_mm=flow_conc, slope_deg=slope_arr, twi=twi,
        )
        groundwater = kernels.groundwater_series(
            balance["saturation"], drainage, twi,
            alpha=cfg.terrain.groundwater_alpha,
            initial=cfg.terrain.initial_groundwater,
        )

        # Section 8: storm burst
        windowed = [
            kernels.rolling_water_input(water_input, w)
            for w in cfg.burst.window_days
        ]
        burst = kernels.burst_intensity(windowed, cfg.burst.threshold_mm)
        peak = kernels.peak_water_input(water_input, cfg.burst.peak_window_days)

        # Section 9: static susceptibility
        susceptibility = kernels.inundation_susceptibility(
            twi, relief, slope_arr,
            twi_reference=cfg.terrain.twi_reference,
            slope_reference_deg=cfg.terrain.slope_reference_deg,
            w_twi=cfg.susceptibility.w_twi,
            w_relief=cfg.susceptibility.w_relief,
            w_slope=cfg.susceptibility.w_slope,
        )

        # Section 10: favorability composite
        favorability = kernels.flood_favorability(
            burst, awi, susceptibility,
            w_burst=cfg.favorability.w_burst,
            w_antecedent=cfg.favorability.w_antecedent,
            w_susceptibility=cfg.favorability.w_susceptibility,
        )

        # Section 11: chronic functional
        chronic = kernels.chronic_flood_functional(
            favorability, kappa=cfg.chronic.kappa,
        )

        # Section 12: climatology + anomaly + percentile
        months = dates.dt.month.values.astype(np.int32)
        clim_mean = kernels.monthly_climatology(favorability, months)
        clim_mean_ts = np.array([clim_mean.get(int(m), 0.0) for m in months])
        anom = kernels.anomaly(favorability, months, clim_mean)
        pct = kernels.empirical_percentile_rank(favorability)

        # Padded window series so the schema always has the 1/3/7d columns
        # regardless of how many burst windows the config declares.
        window_map = dict(zip(cfg.burst.window_days, windowed, strict=True))
        nan_series = np.full(n, np.nan)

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
            "wet_bulb_temperature": np.round(t_wet, 3),
            "liquid_fraction": np.round(f_liq, 4),
            "liquid_precipitation_mm": np.round(p_liq, 3),
            "snowfall_swe_mm": np.round(p_snow, 3),
            "snowpack_swe_mm": np.round(swe_start, 3),
            "snowmelt_mm": np.round(melt, 3),
            "rain_on_snow_support": np.round(ros, 4),
            "water_input_mm": np.round(water_input, 3),
            "runoff_coefficient": np.round(balance["runoff_coefficient"], 4),
            "surface_runoff_mm": np.round(balance["surface_runoff"], 3),
            "infiltration_mm": np.round(balance["infiltration"], 3),
            "infiltration_excess_mm": np.round(balance["infiltration_excess"], 3),
            "total_runoff_mm": np.round(runoff_total, 3),
            "antecedent_precipitation_3d": np.round(ap_3, 3),
            "antecedent_precipitation_7d": np.round(ap_7, 3),
            "antecedent_precipitation_30d": np.round(ap_30, 3),
            "saturation_persistence": np.round(sat_persist, 4),
            "antecedent_wetness_index": np.round(awi, 4),
            "water_input_1d": np.round(window_map.get(1, nan_series), 3),
            "water_input_3d": np.round(window_map.get(3, nan_series), 3),
            "water_input_7d": np.round(window_map.get(7, nan_series), 3),
            "peak_water_input_7d": np.round(peak, 3),
            "burst_intensity": np.round(burst, 4),
            "topographic_wetness_index": np.round(twi, 4),
            "relief_position": np.round(relief, 4),
            "flow_concentration_mm": np.round(flow_conc, 3),
            "ponding_proxy_mm": np.round(ponding, 3),
            "shallow_groundwater_proxy": np.round(groundwater, 4),
            "inundation_susceptibility": np.round(susceptibility, 4),
            "flood_favorability": np.round(favorability, 4),
            "chronic_flood_functional": np.round(chronic, 4),
            "flood_climatology_mean": np.round(clim_mean_ts, 6),
            "flood_anomaly": np.round(anom, 6),
            "flood_percentile": np.round(pct, 2),
            "coverage_flag": coverage,
        })

    def _apply_global_normalization(self, result: pd.DataFrame) -> pd.DataFrame:
        result["_runoff_n"] = kernels.min_max_normalize(
            result["total_runoff_mm"].values.astype(np.float64),
        )
        result["_ponding_n"] = kernels.min_max_normalize(
            result["ponding_proxy_mm"].values.astype(np.float64),
        )
        return result

    def _compute_hazard_index(self, result: pd.DataFrame) -> pd.DataFrame:
        hi = self.config.hazard_index
        clip = self.config.clipping
        amplification = kernels.rain_on_snow_amplification(
            result["rain_on_snow_support"].values.astype(np.float64),
            max_amplification=self.config.rain_on_snow.max_amplification,
        )
        idx = kernels.flood_hazard_index(
            result["_runoff_n"].values,
            result["burst_intensity"].values.astype(np.float64),
            result["antecedent_wetness_index"].values.astype(np.float64),
            result["inundation_susceptibility"].values.astype(np.float64),
            result["_ponding_n"].values,
            result["shallow_groundwater_proxy"].values.astype(np.float64),
            ros_amplification=amplification,
            w_runoff=hi.w_runoff,
            w_burst=hi.w_burst,
            w_antecedent=hi.w_antecedent,
            w_susceptibility=hi.w_susceptibility,
            w_ponding=hi.w_ponding,
            w_groundwater=hi.w_groundwater,
            scale=hi.sigmoid_scale, center=hi.sigmoid_center,
        )
        result["flood_hazard_index"] = np.round(
            np.clip(idx, clip.index_min, clip.index_max), 6,
        )
        return result.drop(columns=["_runoff_n", "_ponding_n"])
