"""Wet-Dry Cycling hazard model pipeline.

Foundation-consuming greenfield pipeline (Phase E). Per-cell daily
processing:

1.  Validation
2.  ET0 + effective precipitation (foundation.energy_balance / hydrology)
3.  Soil-water balance -> the saturation series (foundation.hydrology)
4.  Deadband turning-point extraction -> half-cycle **ranges**
5.  Swell strain per half-cycle (foundation.soil_state susceptibility)
6.  Miner-style amplitude-weighted damage accumulation
7.  Desiccation crack depth + its infiltration feedback
8.  Surface wetness / drying -> material cycling (foundation.moisture)
9.  Favorability composite + chronic functional
10. Monthly climatology + anomaly + percentile
11. Composite wet-dry hazard index

Execution model
---------------

Cells are processed as **panels**: arrays of shape ``(n_cells, n_days)``
with time on the last axis, via :mod:`foundation.temporal.panels`. Three
things are genuinely sequential in time - the soil water store, the
turning-point detector state, and the crack depth - but none couples one
cell to another, so each advances every cell in the panel together, one
vectorized step per day.

The coupling that forces one loop
---------------------------------

These three cannot be separated into passes. Crack depth depends on
saturation; the crack-enhanced infiltration capacity then feeds back into
the *next* day's water balance, which sets the next saturation, which the
turning-point detector consumes. That feedback is the physical point of
the model - cracked soil wets faster and therefore swings wider - so it
is resolved day by day inside a single loop rather than approximated.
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
from hazard_platform.hazards.wet_dry import kernels
from hazard_platform.hazards.wet_dry.config import WetDryHazardModelConfig
from hazard_platform.hazards.wet_dry.schemas import HAZARD_DAILY_WET_DRY

logger = logging.getLogger(__name__)

_STRING_SUPPORT_COLUMNS = {
    "grid_cell_id": "",
    "h3_res7": "",
    "h3_res8": "",
}


class WetDryHazardPipeline:
    """Orchestrates the Wet-Dry Cycling model on per-cell daily data."""

    def __init__(self, config: WetDryHazardModelConfig | None = None) -> None:
        self.config = config or WetDryHazardModelConfig()
        self.run_id = str(uuid.uuid4())

    # ------------------------------------------------------------------ run

    def run(
        self,
        met_df: pd.DataFrame,
        support_df: pd.DataFrame,
        hydrology_df: pd.DataFrame | None = None,
        source_forcing: str = "historical",
    ) -> pd.DataFrame:
        """Execute the Wet-Dry Cycling pipeline.

        Args:
            met_df: Daily meteorology with ``h3_index_res9``, ``date``,
                ``temperature_min_c``, ``temperature_max_c``,
                ``precipitation_mm`` and optionally
                ``relative_humidity_pct``, ``wind_speed_mps``,
                ``radiation_wm2``, ``vpd_kpa``.
            support_df: Per-cell support with ``h3_index_res9``,
                ``grid_cell_id``, ``h3_res7``, ``h3_res8``,
                ``centroid_lat``, ``centroid_lon``, and optionally
                ``clay_fraction``, ``awc_mm``, ``canopy_fraction``,
                ``ra_mj_m2_day``. Missing columns fall back to config
                defaults.
            hydrology_df: Optional upstream ``foundation.hydrology``
                output with ``h3_index_res9``, ``date`` and
                ``saturation_ratio``. When absent the model evolves its
                own local water store - which is also the only branch
                where the crack-infiltration feedback can act.
            source_forcing: Provenance label.

        Returns:
            DataFrame matching ``gold.grid_daily_wet_dry``.
        """
        logger.info("Starting wet-dry cycling pipeline (run_id=%s)", self.run_id)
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
        # handed to Spark against gold.grid_daily_wet_dry without a
        # reorder.
        result = result[[f.name for f in HAZARD_DAILY_WET_DRY.fields]]

        logger.info("Wet-dry cycling pipeline complete: %d rows", len(result))
        return result

    # ------------------------------------------------------- input assembly

    def _build_support_lookup(self, support_df: pd.DataFrame) -> dict[str, dict]:
        """Per-cell support as a dict keyed by cell id."""
        cfg = self.config
        numeric_defaults = {
            "centroid_lat": 0.0,
            "centroid_lon": 0.0,
            "clay_fraction": cfg.susceptibility.default_clay_fraction,
            "awc_mm": cfg.soil_water.default_awc_mm,
            "canopy_fraction": cfg.surface.default_canopy_fraction,
            "ra_mj_m2_day": cfg.soil_water.default_ra_mj_m2_day,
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

        Returns ``None`` when nothing usable was supplied. Cells outside
        the returned set keep evolving their own local water balance,
        exactly as when no frame is supplied at all.
        """
        if hydrology_df is None or len(hydrology_df) == 0:
            return None
        hydro = hydrology_df.copy()
        hydro["date"] = pd.to_datetime(hydro["date"])
        keys = ["h3_index_res9", "date"]
        joined = met[keys].merge(
            hydro.drop_duplicates(subset=keys), on=keys, how="left",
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
        return {
            "saturation": saturation,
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
        rh = np.clip(
            np.nan_to_num(_met(_met_columns.RELATIVE_HUMIDITY, 75.0), nan=75.0), 0.0, 100.0,
        )
        wind = np.clip(
            np.nan_to_num(_met("wind_speed_mps", 3.0), nan=3.0), 0.0, v.wind_max_mps,
        )
        radiation = np.clip(
            np.nan_to_num(_met("radiation_wm2", 180.0), nan=180.0),
            0.0, v.radiation_max_wm2,
        )
        vpd = np.maximum(
            np.nan_to_num(
                _met("vpd_kpa", cfg.surface.default_vpd_kpa),
                nan=cfg.surface.default_vpd_kpa,
            ),
            0.0,
        )
        coverage = ~np.isnan(t_min)
        t_mean = kernels.mean_temperature(t_min, t_max)

        # --- Section 2: ET0 + effective precipitation -----------------
        sw = cfg.soil_water
        et0 = kernels.reference_et_hargreaves(
            t_mean_c=t_mean,
            t_min_c=t_min,
            t_max_c=t_max,
            extraterrestrial_radiation_mj_m2_day=np.broadcast_to(
                per_cell("ra_mj_m2_day"), shape,
            ),
        )
        et0 = np.nan_to_num(et0, nan=0.0)
        p_eff = precip * (1.0 - sw.runoff_coefficient)

        # --- Static soil properties -----------------------------------
        clay = np.broadcast_to(per_cell("clay_fraction"), shape)
        susceptibility = kernels.shrink_swell_susceptibility(
            clay,
            clay_threshold=cfg.susceptibility.clay_threshold,
            clay_scale=cfg.susceptibility.clay_scale,
        )
        awc = per_cell("awc_mm")[:, 0]
        capacity = kernels.storage_capacity(awc)
        field_capacity = capacity * sw.field_capacity_fraction

        has_upstream = np.array(
            [c in hydrology["cells"] for c in panel.cells], dtype=bool,
        ) if hydrology is not None else np.zeros(n_cells, dtype=bool)
        upstream_sat = (
            panel.gather(hydrology["saturation"]) if hydrology is not None else None
        )

        # --- Sections 3/4/5/6/7: the coupled day loop -----------------
        state = self._advance_state(
            n_cells=n_cells,
            n_days=n_days,
            p_eff=p_eff,
            et0=et0,
            capacity=capacity,
            field_capacity=field_capacity,
            susceptibility=susceptibility,
            has_upstream=has_upstream,
            upstream_saturation=upstream_sat,
        )

        # --- Section 8: Surface wetness / drying / material -----------
        sc = cfg.surface
        wetness = kernels.wetness_indicator(
            rh, precip,
            rh_wet_threshold_pct=sc.rh_wet_threshold_pct,
            precip_wet_threshold_mm=sc.precip_wet_threshold_mm,
        )
        tow = kernels.time_of_wetness(wetness, sc.time_of_wetness_window_days)
        surface_cycles = kernels.wet_dry_cycle_count(
            wetness, sc.surface_cycle_window_days,
        )
        drying = kernels.drying_rate_proxy(
            vpd_kpa=vpd,
            wind_mps=wind,
            sw_in_w_m2=radiation,
            t_surface_c=t_mean,
            vpd_coef=sc.vpd_coef,
            wind_coef=sc.wind_coef,
            radiation_coef=sc.radiation_coef,
            temp_coef=sc.temp_coef,
            intercept=sc.intercept,
        )
        retention = kernels.surface_retention(
            wetness=wetness,
            rh_pct=rh,
            wind_mps=wind,
            sw_in_w_m2=radiation,
            canopy_fraction=np.broadcast_to(per_cell("canopy_fraction"), shape),
            canopy_weight=sc.canopy_weight,
        )
        material = kernels.material_cycling_damage(
            surface_cycles, drying, retention,
            cycle_reference=cfg.material.cycle_reference,
            severity_weight=cfg.material.severity_weight,
        )

        # --- Section 9: Amplitude, favorability, chronic --------------
        amplitude = kernels.moisture_cycle_amplitude(
            state["saturation"], window=cfg.cycle.amplitude_window_days,
        )
        amplitude_filled = np.nan_to_num(amplitude, nan=0.0)
        favorability = kernels.wet_dry_favorability(
            amplitude_filled, susceptibility, state["crack_depth"],
            w_amplitude=cfg.favorability.w_amplitude,
            w_crack=cfg.favorability.w_crack,
        )
        chronic = kernels.chronic_wet_dry_functional(
            favorability, cfg.chronic.kappa,
        )

        # --- Section 10: Climatology ---------------------------------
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

        # --- Emit -----------------------------------------------------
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
            "relative_humidity_pct": np.round(flat(rh), 1),
            "et0_mm": np.round(flat(et0), 3),
            "effective_precipitation_mm": np.round(flat(p_eff), 3),
            "infiltration_mm": np.round(flat(state["infiltration"]), 3),
            "soil_moisture_mm": np.round(flat(state["storage"]), 2),
            "soil_saturation": np.round(flat(state["saturation"]), 4),
            "drainage_mm": np.round(flat(state["drainage"]), 3),
            "half_cycle_range": np.round(flat(state["half_cycle_range"]), 4),
            "half_cycle_count": np.round(flat(state["half_cycle_count"]), 1),
            "swell_strain": np.round(flat(state["swell_strain"]), 6),
            "cycle_damage_increment": np.round(flat(state["damage_increment"]), 6),
            "cumulative_cycle_damage": np.round(
                flat(state["cumulative_damage"]), 4,
            ),
            "moisture_cycle_amplitude": np.round(flat(amplitude), 4),
            "surface_wet_dry_cycles": np.round(flat(surface_cycles), 1),
            "desiccation_crack_depth": np.round(flat(state["crack_depth"]), 4),
            "crack_enhanced_infiltration_mm_day": np.round(
                flat(state["crack_infiltration_capacity"]), 3,
            ),
            "surface_wetness": np.round(flat(wetness), 4),
            "time_of_wetness": np.round(flat(tow), 4),
            "drying_rate": np.round(flat(drying), 4),
            "surface_retention": np.round(flat(retention), 4),
            "material_cycling_damage": np.round(flat(material), 4),
            "shrink_swell_susceptibility": np.round(flat(susceptibility), 4),
            "wet_dry_favorability": np.round(flat(favorability), 6),
            "chronic_wet_dry_functional": np.round(flat(chronic), 4),
            "wet_dry_climatology_mean": np.round(flat(clim_mean_ts), 6),
            "wet_dry_anomaly": np.round(flat(anomaly), 6),
            "wet_dry_anomaly_normalized": np.round(flat(anomaly_norm), 4),
            "wet_dry_percentile": np.round(flat(percentile), 2),
            "clay_fraction": np.round(flat(clay), 4),
            "awc_mm": np.round(flat(np.broadcast_to(per_cell("awc_mm"), shape)), 2),
            "coverage_flag": flat(coverage).astype(bool),
            "_panel_cell_rank": np.repeat(panel.cell_rank, n_days),
        })

    def _advance_state(
        self,
        *,
        n_cells: int,
        n_days: int,
        p_eff: np.ndarray,
        et0: np.ndarray,
        capacity: np.ndarray,
        field_capacity: np.ndarray,
        susceptibility: np.ndarray,
        has_upstream: np.ndarray,
        upstream_saturation: np.ndarray | None,
    ) -> dict[str, np.ndarray]:
        """Advance the coupled recursions one day at a time.

        Soil store, turning-point detector and crack depth are resolved
        together because they feed each other: crack depth follows
        saturation, the crack-enhanced infiltration capacity feeds the
        next day's water balance, and the detector consumes the resulting
        saturation series. Cells never interact, so each day is one
        vectorized step across the whole panel and every operation inside
        the loop is elementwise.
        """
        cfg = self.config
        sw = cfg.soil_water
        cr = cfg.crack
        dm = cfg.damage
        shape = (n_cells, n_days)

        out = {
            name: np.zeros(shape, dtype=np.float64)
            for name in (
                "storage", "saturation", "infiltration", "drainage",
                "half_cycle_range", "half_cycle_count", "swell_strain",
                "damage_increment", "cumulative_damage", "crack_depth",
                "crack_infiltration_capacity",
            )
        }

        positive_capacity = capacity > 0
        safe_capacity = np.where(positive_capacity, capacity, 1.0)
        local_only = ~has_upstream
        storage = capacity * sw.initial_saturation_fraction
        crack_depth = np.zeros(n_cells, dtype=np.float64)
        cumulative_damage = np.zeros(n_cells, dtype=np.float64)
        half_cycle_count = np.zeros(n_cells, dtype=np.float64)
        base_infil_cap = np.full(n_cells, sw.infiltration_capacity_mm_day)

        # Turning-point detector state, seeded at the initial saturation so
        # the first confirmed reversal measures a real swing rather than a
        # swing away from zero.
        initial_sat = np.where(
            positive_capacity, storage / safe_capacity, 0.0,
        )
        last_tp = initial_sat.copy()
        running_extreme = initial_sat.copy()
        direction = np.zeros(n_cells, dtype=np.float64)

        for i in range(n_days):
            # Cracks opened by earlier drying raise today's infiltration
            # capacity - the feedback that widens the next swing.
            infil_cap = kernels.crack_enhanced_infiltration(
                base_infil_cap, crack_depth,
                max_enhancement=cr.max_infiltration_enhancement,
            )
            out["crack_infiltration_capacity"][:, i] = infil_cap

            infiltration = kernels.actual_infiltration(
                p_eff_mm=p_eff[:, i],
                i_cap_mm=infil_cap,
                capacity_remaining_mm=np.maximum(capacity - storage, 0.0),
            )
            wetted = np.minimum(storage + infiltration, capacity)
            sat_pre = np.where(
                positive_capacity, wetted / safe_capacity, 0.0,
            )
            drain = kernels.drainage_above_field_capacity(
                wetted, field_capacity_mm=field_capacity, k_drain=sw.k_drain,
            )
            eta = kernels.actual_evapotranspiration(et0[:, i], sat_pre)
            updated = np.clip(wetted - drain - eta, 0.0, capacity)
            storage = np.where(local_only, updated, storage)

            local_sat = np.where(
                positive_capacity, storage / safe_capacity, 0.0,
            )
            sat = (
                local_sat if upstream_saturation is None
                else np.where(has_upstream, upstream_saturation[:, i], local_sat)
            )
            sat = np.clip(sat, 0.0, 1.0)
            out["storage"][:, i] = storage
            out["saturation"][:, i] = sat
            out["infiltration"][:, i] = infiltration
            out["drainage"][:, i] = drain

            # Amplitude-resolved cycle extraction on the saturation series.
            step = kernels.turning_point_step(
                sat,
                last_turning_point=last_tp,
                running_extreme=running_extreme,
                direction=direction,
                deadband=cfg.cycle.deadband,
            )
            last_tp = step["last_turning_point"]
            running_extreme = step["running_extreme"]
            direction = step["direction"]
            half_range = step["half_cycle_range"]
            out["half_cycle_range"][:, i] = half_range
            half_cycle_count = half_cycle_count + (half_range > 0.0)
            out["half_cycle_count"][:, i] = half_cycle_count

            strain = kernels.swell_strain(
                half_range, susceptibility[:, i],
                strain_per_unit_saturation=dm.strain_per_unit_saturation,
            )
            out["swell_strain"][:, i] = strain
            increment = np.where(
                half_range > 0.0,
                kernels.cycle_damage_increment(
                    strain,
                    strain_reference=dm.strain_reference,
                    exponent=dm.exponent,
                ),
                0.0,
            )
            out["damage_increment"][:, i] = increment
            cumulative_damage = cumulative_damage + increment
            out["cumulative_damage"][:, i] = cumulative_damage

            crack_depth = kernels.desiccation_crack_step(
                crack_depth,
                saturation=sat,
                susceptibility=susceptibility[:, i],
                crack_threshold=cr.crack_threshold,
                open_rate=cr.open_rate,
                close_rate=cr.close_rate,
                max_depth=cr.max_depth,
            )
            out["crack_depth"][:, i] = crack_depth

        return out

    # ------------------------------------------------------- domain scoring

    def _apply_global_normalization(self, result: pd.DataFrame) -> pd.DataFrame:
        """Min-max across the whole result frame (deliberately domain-wide)."""
        # FIXED REFERENCES, replacing min-max against the run's own
        # extremes, which made this index a statement about whichever
        # cells and days were in the call rather than about the world.
        # See ``examples/validate_physics_conformance.py``: the same
        # severity ordering failed when regimes were scored in separate
        # runs and held when they shared one normalisation.
        # MINER'S RULE GIVES THE REFERENCE. Cumulative damage of 1.0 is
        # failure by definition, so the index reads as the fraction of
        # fatigue life consumed - a sentence an engineer can act on. The
        # sum is unbounded and values past 1.0 saturate, which is
        # defensible in principle: beyond design life there is nothing
        # further to rank.
        #
        # THE CAP BINDS HARD ON THE CONFORMANCE FIXTURE AND THAT IS NOT
        # YET RESOLVED. Measured there, 220 of 960 rows (22.9 %) exceed
        # 1.0, reaching 9.74 - nearly ten times the fatigue life. 22.9 %
        # is far past anything that can be called an edge case, and a
        # saturated fifth of the data has no ordering left in it.
        #
        # Two readings, and this does not settle between them. The
        # fixture is deliberately severe - a 240-day run of 10-day wet-dry
        # cycles in a strongly expansive clay, chosen to make the ordering
        # unmistakable, not to be climatologically typical - so the
        # binding may be the fixture rather than the model. Or the damage
        # increments are calibrated too large, in which case the model
        # reports a decade of life consumed in eight months.
        #
        # Deciding needs the binding measured on real forcing, which this
        # commit does not do. Until then the guard reports it on every
        # run, which is the right failure mode: loud rather than hidden.
        result["_damage_n"] = _numerics.normalize_to_reference(
            result["cumulative_cycle_damage"].to_numpy(dtype=np.float64),
            1.0, label="wet_dry cumulative_cycle_damage",
        )
        # A saturation-RATIO amplitude is bounded [0, 1] by construction,
        # so 1.0 is the quantity's own ceiling rather than a choice. This
        # is the same misreading that put soil's reference at 0.10: the
        # quantity is a ratio, not a water content.
        result["_amp_n"] = _numerics.normalize_to_reference(
            result["moisture_cycle_amplitude"].to_numpy(dtype=np.float64),
            1.0, label="wet_dry moisture_cycle_amplitude",
        )
        # Both carry weight 0.0; see the config for why neither can be
        # given a fixed reference.
        result["_chronic_n"] = result["chronic_wet_dry_functional"].to_numpy(
            dtype=np.float64,
        )
        result["_anom_n"] = result["wet_dry_anomaly"].to_numpy(
            dtype=np.float64,
        )
        return result

    def _compute_hazard_index(self, result: pd.DataFrame) -> pd.DataFrame:
        hi = self.config.hazard_index
        clip = self.config.clipping
        index = kernels.wet_dry_index(
            result["_damage_n"].to_numpy(),
            result["wet_dry_favorability"].to_numpy(dtype=np.float64),
            result["material_cycling_damage"].to_numpy(dtype=np.float64),
            result["_amp_n"].to_numpy(),
            result["_chronic_n"].to_numpy(),
            result["_anom_n"].to_numpy(),
            c1=hi.c1_damage, c2=hi.c2_favorability, c3=hi.c3_material,
            c4=hi.c4_amplitude, c5=hi.c5_chronic, c6=hi.c6_anomaly,
            scale=hi.sigmoid_scale, center=hi.sigmoid_center,
        )
        result = result.drop(
            columns=["_damage_n", "_amp_n", "_chronic_n", "_anom_n"],
        )
        result["wet_dry_hazard_index"] = np.round(
            np.clip(index, clip.index_min, clip.index_max), 6,
        )
        return result
