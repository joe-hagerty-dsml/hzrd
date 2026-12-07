"""Frost Heave Support hazard model pipeline.

Foundation-consuming greenfield pipeline (Phase E). Per-cell daily
processing:

1.  Validation
2.  Surface energy -> surface temperature (foundation.energy_balance)
3.  Precipitation phase split + snowpack (foundation.phase) -> insulation
4.  Freezing / thawing degree-days and the windowed freezing index
5.  Equilibrium frost depth, damped by snow insulation
6.  Frost-front advance / thaw retreat, penetration rate, thermal gradient
7.  Soil-water balance + shallow groundwater (foundation.hydrology)
8.  Capillary water supply to the front
9.  Frost susceptibility + frozen state (foundation.soil_state)
10. Segregation potential -> heave rate -> cumulative heave
11. Thaw weakening on the ice-rich, saturated spring profile
12. Freeze-thaw cycling
13. Favorability composite + chronic functional
14. Monthly climatology + anomaly + percentile
15. Composite frost-heave hazard index

Execution model
---------------

Cells are processed as **panels**: arrays of shape ``(n_cells, n_days)``
with time on the last axis, via :mod:`foundation.temporal.panels`. Five
steps are genuinely sequential in time - the snowpack bucket, the soil
water store, the shallow-groundwater recursion, the frost-front position
and the cumulative heave - but none couples one cell to another, so each
advances every cell in the panel together, one vectorized step per day.

Panels group cells that share a date axis; ragged coverage falls into
smaller panels and ``config.execution.max_cells_per_panel`` caps the
width. Neither changes a value.

A note on ordering
------------------

The surface-temperature proxy wants a wetness-cooling term, and the soil
water store wants a surface temperature - taken literally that is
circular. The proxy is therefore built from a **precipitation-derived**
wetness stand-in rather than from the soil store, which keeps the whole
surface-energy and degree-day block outside the recursion and lets the
freezing index stay a vectorized rolling sum. The soil store still feeds
everything downstream of it.
"""

from __future__ import annotations

import logging
import uuid

import numpy as np
import pandas as pd

from hazard_platform.foundation.numerics import kernels as _numerics
from hazard_platform.foundation.temporal import panels as _panels
from hazard_platform.foundation.uncertainty.confidence import default_hazard_confidence
from hazard_platform.hazards import met_columns as _met_columns
from hazard_platform.hazards.frost_heave import kernels
from hazard_platform.hazards.frost_heave.config import FrostHeaveHazardModelConfig
from hazard_platform.hazards.frost_heave.schemas import HAZARD_DAILY_FROST_HEAVE

logger = logging.getLogger(__name__)

_STRING_SUPPORT_COLUMNS = {
    "grid_cell_id": "",
    "h3_res7": "",
    "h3_res8": "",
}


class FrostHeaveHazardPipeline:
    """Orchestrates the Frost Heave Support model on per-cell daily data."""

    def __init__(self, config: FrostHeaveHazardModelConfig | None = None) -> None:
        self.config = config or FrostHeaveHazardModelConfig()
        self.run_id = str(uuid.uuid4())

    # ------------------------------------------------------------------ run

    def run(
        self,
        met_df: pd.DataFrame,
        support_df: pd.DataFrame,
        hydrology_df: pd.DataFrame | None = None,
        source_forcing: str = "historical",
    ) -> pd.DataFrame:
        """Execute the Frost Heave Support pipeline.

        Args:
            met_df: Daily meteorology with ``h3_index_res9``, ``date``,
                ``temperature_min_c``, ``temperature_max_c``,
                ``precipitation_mm`` and optionally
                ``relative_humidity_pct``, ``wind_speed_mps``,
                ``radiation_wm2``.
            support_df: Per-cell support with ``h3_index_res9``,
                ``grid_cell_id``, ``h3_res7``, ``h3_res8``,
                ``centroid_lat``, ``centroid_lon``, and optionally
                ``silt_fraction``, ``clay_fraction``, ``awc_mm``,
                ``slope_deg``, ``flow_accumulation``, ``z0_m``,
                ``land_cover_modifier``, ``drainage_limitation``,
                ``ra_mj_m2_day``. Missing columns fall back to config
                defaults.
            hydrology_df: Optional upstream ``foundation.hydrology``
                output with ``h3_index_res9``, ``date`` and
                ``saturation_ratio`` / ``drainage_mm``. When absent the
                model evolves its own local water store.
            source_forcing: Provenance label.

        Returns:
            DataFrame matching ``gold.grid_daily_frost_heave``.
        """
        logger.info("Starting frost heave pipeline (run_id=%s)", self.run_id)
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
        coverage = (
            result["coverage_flag"].fillna(False).astype(bool).to_numpy()
            if "coverage_flag" in result.columns
            else np.ones(len(result), dtype=bool)
        )
        result["confidence_score"] = default_hazard_confidence(coverage)

        # Emit columns in registered-schema order so the frame can be
        # handed to Spark against gold.grid_daily_frost_heave without a
        # reorder.
        result = result[[f.name for f in HAZARD_DAILY_FROST_HEAVE.fields]]

        logger.info("Frost heave pipeline complete: %d rows", len(result))
        return result

    # ------------------------------------------------------- input assembly

    def _build_support_lookup(self, support_df: pd.DataFrame) -> dict[str, dict]:
        """Per-cell support as a dict keyed by cell id."""
        cfg = self.config
        numeric_defaults = {
            "centroid_lat": 0.0,
            "centroid_lon": 0.0,
            "silt_fraction": cfg.susceptibility.default_silt_fraction,
            "clay_fraction": cfg.susceptibility.default_clay_fraction,
            "awc_mm": cfg.soil_water.default_awc_mm,
            "slope_deg": 3.0,
            "flow_accumulation": 40.0,
            "z0_m": 0.1,
            "land_cover_modifier": cfg.surface_temperature.default_land_cover_modifier,
            "drainage_limitation": cfg.thaw_weakening.default_drainage_limitation,
            "ra_mj_m2_day": cfg.soil_water.default_ra_mj_m2_day,
            "albedo": cfg.surface_temperature.default_albedo,
        }
        out: dict[str, dict] = {}
        for row in support_df.to_dict("records"):
            entry: dict = {}
            for name, default in _STRING_SUPPORT_COLUMNS.items():
                value = row.get(name, default)
                entry[name] = default if pd.isna(value) else str(value)
            for name, default in numeric_defaults.items():
                value = row.get(name, default)
                entry[name] = float(default if pd.isna(value) else value)
            out[row["h3_index_res9"]] = entry
        return out

    def _align_hydrology(
        self, met: pd.DataFrame, hydrology_df: pd.DataFrame | None,
    ) -> dict | None:
        """Join upstream hydrology onto the panel-sorted met frame in one pass.

        Returns ``None`` when nothing usable was supplied. Otherwise the
        dict carries flat ``saturation`` / ``drainage`` arrays aligned to
        ``met``, plus the set of cells that actually have upstream rows -
        cells outside that set keep evolving their own local water
        balance, exactly as when no frame is supplied at all.
        """
        if hydrology_df is None or len(hydrology_df) == 0:
            return None
        hydro = hydrology_df.copy()
        hydro["date"] = pd.to_datetime(hydro["date"])
        keys = ["h3_index_res9", "date"]
        joined = met[keys].merge(
            hydro.drop_duplicates(subset=keys), on=keys, how="left",
        )
        n = len(met)
        saturation = np.clip(
            np.nan_to_num(
                joined["saturation_ratio"].to_numpy(dtype=np.float64)
                if "saturation_ratio" in joined.columns
                else np.zeros(n),
                nan=0.0,
            ),
            0.0, 1.0,
        )
        drainage = np.nan_to_num(
            joined["drainage_mm"].to_numpy(dtype=np.float64)
            if "drainage_mm" in joined.columns
            else np.zeros(n),
            nan=0.0,
        )
        return {
            "saturation": saturation,
            "drainage": drainage,
            "cells": set(hydro["h3_index_res9"].unique()),
        }

    # --------------------------------------------------------- panel physics

    def _process_panel(
        self,
        panel: _panels.CellPanel,
        met: pd.DataFrame,
        support_lookup: dict[str, dict],
        hydrology: dict | None,
    ) -> pd.DataFrame:
        """Run every section for a whole ``(n_cells, n_days)`` panel."""
        cfg = self.config
        n_cells, n_days = panel.n_cells, panel.n_days
        shape = (n_cells, n_days)
        support = [support_lookup[c] for c in panel.cells]

        def _met(
            name: str | tuple[str, ...], default: float,
        ) -> np.ndarray:
            """Fetch a met column, accepting a canonical-first alias tuple.

            The fallback to ``default`` is silent by design - not every caller
            supplies every optional input - which is precisely why the NAME
            must be resolved through :mod:`hazards.met_columns` rather than
            hard-coded here. See that module for the humidity defect this
            resolution fixes.
            """
            resolved = _met_columns.first_present(name, met.columns)
            if resolved is not None:
                return panel.gather(met[resolved].to_numpy(dtype=np.float64))
            return np.full(shape, default, dtype=np.float64)

        def per_cell(key: str) -> np.ndarray:
            return np.array([s[key] for s in support], dtype=np.float64)[:, None]

        # --- Section 1: Validation ------------------------------------
        v = cfg.validation
        t_min = kernels.validate_range(
            _met("temperature_min_c", np.nan), v.temp_min_c, v.temp_max_c,
        )
        t_max = kernels.validate_range(
            _met("temperature_max_c", np.nan), v.temp_min_c, v.temp_max_c,
        )
        precip = kernels.validate_precipitation(
            _met("precipitation_mm", 0.0), v.precip_max_mm,
        )
        rh = np.clip(np.nan_to_num(_met(_met_columns.RELATIVE_HUMIDITY, 75.0), nan=75.0),
                     0.0, 100.0)
        wind = np.clip(
            np.nan_to_num(_met("wind_speed_mps", 3.0), nan=3.0), 0.0, v.wind_max_mps,
        )
        radiation = np.clip(
            np.nan_to_num(_met("radiation_wm2", 150.0), nan=150.0),
            0.0, v.radiation_max_wm2,
        )
        coverage = ~np.isnan(t_min)
        t_mean = kernels.mean_temperature(t_min, t_max)

        # --- Section 2: Surface energy --------------------------------
        st = cfg.surface_temperature
        radiation_norm = np.clip(radiation / st.radiation_reference_wm2, 0.0, 1.0)
        # Precipitation-derived wetness stand-in: keeps the surface-energy
        # block out of the water-balance recursion (see module docstring).
        wet_day = (precip > 0.2).astype(np.float64)
        time_of_wetness = np.clip(
            np.nan_to_num(kernels.rolling_mean_partial(wet_day, 7), nan=0.0), 0.0, 1.0,
        )
        wetness_proxy = np.clip(
            np.nan_to_num(kernels.rolling_mean_partial(precip, 7), nan=0.0) / 5.0, 0.0, 1.0,
        )
        solar_exposure = kernels.solar_warming_support(
            np.ones(shape, dtype=np.float64), radiation,
        )
        wind_cooling = kernels.wind_cooling_support(
            wind, np.broadcast_to(per_cell("z0_m"), shape),
            scale_mps=st.wind_scale_mps,
        )
        wetness_cooling = kernels.wetness_cooling_support(
            wetness_proxy, time_of_wetness,
        )
        t_surface = kernels.surface_temperature_proxy(
            t_mean,
            radiation_norm=radiation_norm,
            solar_exposure=solar_exposure,
            wind_cooling=wind_cooling,
            wetness_cooling=wetness_cooling,
            land_cover_modifier=np.broadcast_to(
                per_cell("land_cover_modifier"), shape,
            ),
            b1=st.b1_radiation, b2=st.b2_solar, b3=st.b3_wind,
            b4=st.b4_wetness, b5=st.b5_land_cover,
        )

        # --- Section 3: Phase split for the snowpack ------------------
        sn = cfg.snow
        t_wet = kernels.wet_bulb_proxy_stull(t_mean, rh)
        f_liq = kernels.liquid_fraction(
            t_wet, t_phase_c=sn.phase_temp_c, slope=sn.phase_slope,
        )
        p_liquid = precip * f_liq
        snowfall_swe = precip * (1.0 - f_liq)

        # --- Section 4: Degree days + freezing index ------------------
        dd = cfg.degree_day
        fdd = kernels.freezing_degree_days(t_surface, dd.freeze_reference_c)
        tdd = kernels.thawing_degree_days(t_surface, dd.thaw_reference_c)
        afi = kernels.air_freezing_index(fdd, dd.freezing_index_window_days)
        equilibrium_depth = kernels.frost_depth_from_index(
            afi,
            coefficient_m_per_sqrt_dd=cfg.frost_depth.coefficient_m_per_sqrt_dd,
            max_depth_m=cfg.frost_depth.max_depth_m,
        )

        # --- Section 5: Thaw + cycling energetics ---------------------
        tw = cfg.thaw_weakening
        warming = kernels.warming_rate(t_surface)
        thaw = kernels.thaw_support(
            t_surface,
            radiation_norm=radiation_norm,
            warming_rate_c_per_day=warming,
            temp_scale_c=tw.temp_scale_c,
            rad_weight=tw.rad_weight,
            warming_weight=tw.warming_weight,
        )
        ft_support = kernels.freeze_thaw_transition_support(
            t_surface, sigma_c=cfg.cycling.transition_sigma_c,
        )

        # --- Static soil properties -----------------------------------
        silt = np.broadcast_to(per_cell("silt_fraction"), shape)
        clay = np.broadcast_to(per_cell("clay_fraction"), shape)
        susceptibility = kernels.frost_susceptibility(
            silt_fraction=silt,
            clay_fraction=clay,
            silt_weight=cfg.susceptibility.silt_weight,
            clay_weight=cfg.susceptibility.clay_weight,
        )
        awc = per_cell("awc_mm")[:, 0]
        capacity = kernels.storage_capacity(awc)
        field_capacity = capacity * cfg.soil_water.field_capacity_fraction
        twi = kernels.topographic_wetness_index(
            per_cell("flow_accumulation")[:, 0],
            per_cell("slope_deg")[:, 0],
            cfg.soil_water.twi_epsilon,
        )
        et0 = kernels.reference_et_hargreaves(
            t_mean_c=t_mean,
            t_min_c=t_min,
            t_max_c=t_max,
            extraterrestrial_radiation_mj_m2_day=np.broadcast_to(
                per_cell("ra_mj_m2_day"), shape,
            ),
        )
        et0 = np.nan_to_num(et0, nan=0.0)

        has_upstream = np.array(
            [c in hydrology["cells"] for c in panel.cells], dtype=bool,
        ) if hydrology is not None else np.zeros(n_cells, dtype=bool)
        upstream_sat = (
            panel.gather(hydrology["saturation"]) if hydrology is not None else None
        )
        upstream_drain = (
            panel.gather(hydrology["drainage"]) if hydrology is not None else None
        )

        # --- Sections 3/6/7/10: the sequential day loop ---------------
        state = self._advance_state(
            n_cells=n_cells,
            n_days=n_days,
            p_liquid=p_liquid,
            snowfall_swe=snowfall_swe,
            fdd=fdd,
            tdd=tdd,
            et0=et0,
            t_surface=t_surface,
            equilibrium_depth=equilibrium_depth,
            susceptibility=susceptibility,
            capacity=capacity,
            field_capacity=field_capacity,
            twi=twi,
            has_upstream=has_upstream,
            upstream_saturation=upstream_sat,
            upstream_drainage=upstream_drain,
        )

        # --- Section 11: Thaw weakening --------------------------------
        ice_rich = kernels.ice_richness(
            state["cumulative_heave"],
            reference_mm=cfg.segregation.ice_richness_reference_mm,
        )
        drainage_limitation = np.broadcast_to(per_cell("drainage_limitation"), shape)
        thaw_weakening = kernels.thaw_weakening_index(
            thaw, ice_rich, state["saturation"], drainage_limitation,
            ice_exponent=tw.ice_exponent,
            w_saturation=tw.w_saturation,
            w_drainage=tw.w_drainage,
        )

        # --- Section 12: Cycling ---------------------------------------
        cy = cfg.cycling
        cycles_30d = kernels.rolling_exceedance_count_partial(
            ft_support, cy.cycle_window_days, cy.cycle_threshold,
        )
        # GATED ON THE SOIL before it enters the index. The raw count is a
        # property of the air alone, so ungated it scored a clean sand and
        # a lensing silt identically - see ``cyclic_loosening_index``.
        cyclic_loosening = kernels.cyclic_loosening_index(
            cycles_30d, susceptibility, window_days=cy.cycle_window_days,
        )
        amplitude = kernels.moisture_cycle_amplitude(
            state["saturation"], window=cy.amplitude_window_days,
        )

        # --- Section 13: Favorability + chronic ------------------------
        gradient_norm = np.clip(
            state["thermal_gradient"] / cfg.frost_depth.gradient_reference_c_per_m,
            0.0, 1.0,
        )
        favorability = kernels.frost_heave_favorability(
            state["segregation_potential"],
            state["frozen_state"],
            gradient_norm,
            gradient_weight=cfg.favorability.gradient_weight,
        )
        chronic = kernels.chronic_frost_heave_functional(
            favorability, cfg.chronic.kappa,
        )

        # --- Section 14: Climatology -----------------------------------
        # Every cell in a panel shares one date axis, so the month vector
        # is shared too.
        months = panel.dates.month.to_numpy().astype(np.int32)
        clim_mean = kernels.monthly_climatology_panel(favorability, months)
        clim_std = kernels.monthly_climatology_std_panel(
            favorability, months, cfg.climatology.min_obs_for_std,
        )
        clim_mean_ts = kernels.monthly_climatology_series_panel(clim_mean, months)
        anomaly = kernels.anomaly_panel(favorability, months, clim_mean)
        anomaly_norm = kernels.normalized_anomaly_panel(anomaly, months, clim_std)
        percentile = kernels.empirical_percentile_rank_panel(favorability)

        # --- Emit ------------------------------------------------------
        flat = panel.flatten

        def cell_col(key: str) -> np.ndarray:
            return np.repeat(np.array([s[key] for s in support]), n_days)

        return pd.DataFrame({
            "h3_index_res9": np.repeat(panel.cells, n_days),
            "grid_cell_id": cell_col("grid_cell_id"),
            "h3_res7": cell_col("h3_res7"),
            "h3_res8": cell_col("h3_res8"),
            "centroid_lat": cell_col("centroid_lat"),
            "centroid_lon": cell_col("centroid_lon"),
            "date": np.tile(panel.dates.strftime("%Y-%m-%d").to_numpy(), n_cells),
            "timestamp": np.tile(panel.dates.to_numpy(), n_cells),
            "min_temperature": np.round(flat(t_min), 2),
            "max_temperature": np.round(flat(t_max), 2),
            "mean_temperature": np.round(flat(t_mean), 2),
            "precipitation": np.round(flat(precip), 2),
            "surface_temperature_c": np.round(flat(t_surface), 3),
            "radiation_norm": np.round(flat(radiation_norm), 4),
            "snowfall_swe_mm": np.round(flat(snowfall_swe), 3),
            "snowpack_swe_mm": np.round(flat(state["snowpack"]), 3),
            "snow_insulation_damping": np.round(flat(state["snow_damping"]), 4),
            "freezing_degree_days": np.round(flat(fdd), 3),
            "thawing_degree_days": np.round(flat(tdd), 3),
            "air_freezing_index": np.round(flat(afi), 3),
            "frost_depth_m": np.round(flat(state["frost_depth"]), 4),
            "frost_penetration_rate_mm_day": np.round(
                flat(state["penetration_rate"]), 4,
            ),
            "thermal_gradient_c_per_m": np.round(flat(state["thermal_gradient"]), 4),
            "soil_saturation": np.round(flat(state["saturation"]), 4),
            "shallow_groundwater_proxy": np.round(flat(state["groundwater"]), 4),
            "capillary_water_supply": np.round(flat(state["water_supply"]), 4),
            "frost_susceptibility": np.round(flat(susceptibility), 4),
            "frozen_state_support": np.round(flat(state["frozen_state"]), 4),
            "segregation_potential": np.round(
                flat(state["segregation_potential"]), 6,
            ),
            "heave_rate_mm_day": np.round(flat(state["heave_rate"]), 4),
            "cumulative_heave_mm": np.round(flat(state["cumulative_heave"]), 3),
            "ice_richness": np.round(flat(ice_rich), 4),
            "thaw_support": np.round(flat(thaw), 4),
            "thaw_weakening_index": np.round(flat(thaw_weakening), 4),
            "freeze_thaw_transition_support": np.round(flat(ft_support), 4),
            "freeze_thaw_cycles_30d": np.round(flat(cycles_30d), 1),
            "cyclic_loosening_index": np.round(flat(cyclic_loosening), 6),
            "moisture_cycle_amplitude": np.round(flat(amplitude), 4),
            "frost_heave_favorability": np.round(flat(favorability), 6),
            "chronic_frost_heave_functional": np.round(flat(chronic), 4),
            "frost_heave_climatology_mean": np.round(flat(clim_mean_ts), 6),
            "frost_heave_anomaly": np.round(flat(anomaly), 6),
            "frost_heave_anomaly_normalized": np.round(flat(anomaly_norm), 4),
            "frost_heave_percentile": np.round(flat(percentile), 2),
            "silt_fraction": np.round(flat(silt), 4),
            "clay_fraction": np.round(flat(clay), 4),
            "drainage_limitation": np.round(flat(drainage_limitation), 4),
            "coverage_flag": flat(coverage).astype(bool),
            "_panel_cell_rank": np.repeat(panel.cell_rank, n_days),
        })

    def _advance_state(
        self,
        *,
        n_cells: int,
        n_days: int,
        p_liquid: np.ndarray,
        snowfall_swe: np.ndarray,
        fdd: np.ndarray,
        tdd: np.ndarray,
        et0: np.ndarray,
        t_surface: np.ndarray,
        equilibrium_depth: np.ndarray,
        susceptibility: np.ndarray,
        capacity: np.ndarray,
        field_capacity: np.ndarray,
        twi: np.ndarray,
        has_upstream: np.ndarray,
        upstream_saturation: np.ndarray | None,
        upstream_drainage: np.ndarray | None,
    ) -> dict[str, np.ndarray]:
        """Advance the five coupled recursions one day at a time.

        Snowpack, soil water store, shallow groundwater, frost-front
        position and cumulative heave all depend on their own previous
        value, so the time loop is irreducible. Cells do not interact,
        so each day is one vectorized step across the whole panel and
        every operation inside the loop is elementwise.

        Two of these recursions carry an explicit **recovery** term - the
        front retreats on thawing degree-days and accumulated heave
        relaxes as lenses melt - without which a cell would latch into a
        frozen, heaved state after its first winter and never leave it.
        """
        cfg = self.config
        sn = cfg.snow
        sw = cfg.soil_water
        fd = cfg.frost_depth
        ws = cfg.water_supply
        sg = cfg.segregation
        shape = (n_cells, n_days)

        out = {
            name: np.zeros(shape, dtype=np.float64)
            for name in (
                "snowpack", "snow_damping", "saturation", "groundwater",
                "frost_depth", "penetration_rate", "thermal_gradient",
                "water_supply", "frozen_state", "segregation_potential",
                "heave_rate", "cumulative_heave",
            )
        }

        positive_capacity = capacity > 0
        safe_capacity = np.where(positive_capacity, capacity, 1.0)
        local_only = ~has_upstream
        snowpack = np.zeros(n_cells, dtype=np.float64)
        storage = capacity * sw.initial_saturation_fraction
        groundwater = np.zeros(n_cells, dtype=np.float64)
        depth = np.zeros(n_cells, dtype=np.float64)
        heave = np.zeros(n_cells, dtype=np.float64)
        infil_cap = np.full(n_cells, sw.infiltration_capacity_mm_day)

        for i in range(n_days):
            # Snowpack: accumulate snowfall, melt on thawing degree-days.
            melt = np.minimum(snowpack, sn.melt_rate_mm_per_dd * tdd[:, i])
            snowpack = np.maximum(snowpack + snowfall_swe[:, i] - melt, 0.0)
            out["snowpack"][:, i] = snowpack
            # Snow insulates: a deep pack keeps the front shallow even in
            # a cold snap, so damping scales with pack depth.
            damping = sn.max_damping * np.clip(
                snowpack / sn.insulation_depth_mm, 0.0, 1.0,
            )
            out["snow_damping"][:, i] = damping

            # Soil water: liquid precipitation plus snowmelt.
            water_in = p_liquid[:, i] + melt
            local_sat = np.where(
                positive_capacity, storage / safe_capacity, 0.0,
            )
            sat_i = (
                local_sat if upstream_saturation is None
                else np.where(has_upstream, upstream_saturation[:, i], local_sat)
            )
            sat_i = np.clip(sat_i, 0.0, 1.0)
            out["saturation"][:, i] = sat_i

            infiltration = kernels.actual_infiltration(
                p_eff_mm=water_in,
                i_cap_mm=infil_cap,
                capacity_remaining_mm=np.maximum(capacity - storage, 0.0),
            )
            wetted = np.minimum(storage + infiltration, capacity)
            drain = kernels.drainage_above_field_capacity(
                wetted, field_capacity_mm=field_capacity, k_drain=sw.k_drain,
            )
            eta = kernels.actual_evapotranspiration(et0[:, i], sat_i)
            updated = np.clip(wetted - drain - eta, 0.0, capacity)
            storage = np.where(local_only, updated, storage)
            drain_i = (
                drain if upstream_drainage is None
                else np.where(has_upstream, upstream_drainage[:, i], drain)
            )

            groundwater = kernels.shallow_groundwater_proxy(
                groundwater,
                saturation=sat_i,
                drainage_mm=drain_i,
                twi=twi,
                alpha=sw.groundwater_alpha,
            )
            out["groundwater"][:, i] = groundwater

            # Freezing front, damped by the snow cover overhead.
            target = np.nan_to_num(equilibrium_depth[:, i], nan=0.0) * (1.0 - damping)
            previous_depth = depth
            depth = kernels.frost_depth_step(
                previous_depth,
                equilibrium_depth_m=target,
                freezing_degree_days=fdd[:, i],
                thawing_degree_days=tdd[:, i],
                advance_fraction=fd.advance_fraction,
                thaw_retreat_m_per_dd=fd.thaw_retreat_m_per_dd,
                max_depth_m=fd.max_depth_m,
            )
            out["frost_depth"][:, i] = depth
            rate = kernels.frost_penetration_rate(depth, previous_depth)
            out["penetration_rate"][:, i] = rate
            gradient = kernels.thermal_gradient(
                t_surface[:, i], depth,
                base_temp_c=fd.base_temperature_c,
                min_depth_m=fd.min_gradient_depth_m,
            )
            out["thermal_gradient"][:, i] = gradient

            supply = kernels.capillary_water_supply(
                sat_i, groundwater, depth,
                capillary_rise_m=ws.capillary_rise_m,
                saturation_weight=ws.saturation_weight,
                groundwater_weight=ws.groundwater_weight,
            )
            out["water_supply"][:, i] = supply

            frozen = kernels.frozen_state_support(
                soil_temp_c=t_surface[:, i],
                saturation=sat_i,
                temp_slope=cfg.susceptibility.frozen_temp_slope,
            )
            out["frozen_state"][:, i] = frozen

            sp = kernels.segregation_potential(
                susceptibility[:, i], supply, rate,
                optimal_rate_mm_day=sg.optimal_rate_mm_day,
                rate_sigma_mm_day=sg.rate_sigma_mm_day,
            )
            out["segregation_potential"][:, i] = sp

            rate_mm = kernels.heave_rate(
                sp, gradient, frozen,
                scale_mm_per_day=sg.heave_scale_mm_per_day,
                gradient_ref_c_per_m=fd.gradient_reference_c_per_m,
            )
            out["heave_rate"][:, i] = rate_mm

            heave = kernels.cumulative_heave_step(
                heave,
                heave_rate_mm_day=rate_mm,
                thawing_degree_days=tdd[:, i],
                relaxation_mm_per_dd=sg.heave_relaxation_mm_per_dd,
                max_heave_mm=sg.max_cumulative_heave_mm,
            )
            out["cumulative_heave"][:, i] = heave

        return out

    # ------------------------------------------------------- domain scoring

    def _apply_global_normalization(self, result: pd.DataFrame) -> pd.DataFrame:
        """Min-max across the whole result frame (deliberately domain-wide)."""
        # FIXED REFERENCES, replacing min-max against the run's own
        # extremes. Min-max made this index a statement about whichever
        # cells and days happened to be in the call: measured, the same
        # severity ordering failed six times when each regime was scored
        # in its own run and held when they shared one normalisation.
        # See ``examples/validate_physics_conformance.py``, and
        # ``foundation.numerics.kernels.normalize_to_reference`` for the
        # cap guard, which warns on ANY binding because the rows that
        # bind are by definition the most severe ones.
        # The heave state's OWN physical ceiling, already declared: the
        # recursion is clip(h + rate - relax*TDD, 0, max_cumulative_heave_mm),
        # so this reference cannot bind by construction.
        result["_heave_n"] = _numerics.normalize_to_reference(
            result["cumulative_heave_mm"].to_numpy(dtype=np.float64),
            self.config.segregation.max_cumulative_heave_mm,
            label="frost_heave cumulative_heave_mm",
        )
        # The cycling term needs no reference here: ``cyclic_loosening_index``
        # already divides the count by its own window - a 30-day window
        # cannot hold more cycles than it has days - and multiplies by a
        # susceptibility in [0, 1], so it arrives bounded and gated. The
        # raw ``freeze_thaw_cycles_30d`` normalisation this replaced was
        # UNGATED, which is the defect that put 80 % of a frost-immune
        # sand's index into its cycle count.
        result["_cycles_n"] = result["cyclic_loosening_index"].to_numpy(
            dtype=np.float64,
        )
        # chronic and anomaly carry weight 0.0 and are left unnormalised:
        # the chronic functional is an unbounded running cumsum, so it has
        # no fixed reference to normalise AGAINST - its scale is set by how
        # long the record is, not by any physical quantity.
        result["_chronic_n"] = result[
            "chronic_frost_heave_functional"
        ].to_numpy(dtype=np.float64)
        result["_anom_n"] = result["frost_heave_anomaly"].to_numpy(
            dtype=np.float64,
        )
        return result

    def _compute_hazard_index(self, result: pd.DataFrame) -> pd.DataFrame:
        hi = self.config.hazard_index
        clip = self.config.clipping
        index = kernels.frost_heave_index(
            result["_heave_n"].to_numpy(),
            result["frost_heave_favorability"].to_numpy(dtype=np.float64),
            result["thaw_weakening_index"].to_numpy(dtype=np.float64),
            result["_cycles_n"].to_numpy(),
            result["_chronic_n"].to_numpy(),
            result["_anom_n"].to_numpy(),
            c1=hi.c1_heave, c2=hi.c2_favorability, c3=hi.c3_thaw_weakening,
            c4=hi.c4_cycles, c5=hi.c5_chronic, c6=hi.c6_anomaly,
        )
        result = result.drop(
            columns=["_heave_n", "_cycles_n", "_chronic_n", "_anom_n"],
        )
        result["frost_heave_hazard_index"] = np.round(
            np.clip(index, clip.index_min, clip.index_max), 6,
        )
        return result
