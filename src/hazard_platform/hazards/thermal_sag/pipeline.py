"""Thermal Sag Support hazard model pipeline.

Foundation-consuming greenfield pipeline (Phase E), and a **support**
model: it takes the Wind hazard's gold output alongside meteorology and
scores loss of ground clearance as conductors heat, elongate and sag.

Per-cell daily processing:

1.  Validation
2.  Wind speed / direction from the Wind hazard gold (or met fallback)
3.  Wind-direction cooling factor against the line bearing
4.  Steady-state conductor temperature (iterated heat balance)
5.  Thermal elongation -> catenary sag
6.  Ground clearance, margin against design, violation risk
7.  Favorability composite + chronic functional
8.  Monthly climatology + anomaly + percentile
9.  Composite thermal-sag hazard index

Execution model
---------------

Cells are processed as **panels** of shape ``(n_cells, n_days)`` with time
on the last axis, via :mod:`foundation.temporal.panels`.

There is **no day loop**. The heat balance is implicit and has to be
iterated, but that is an *inner* solve at each timestep rather than a
recursion through time, so the whole pipeline stays a single vectorized
pass per panel.

Which wind speed, and the third sign on wind
--------------------------------------------

This model wants the **sustained site-adjusted** speed. The reason differs
again from its two neighbours: here wind is *protective*, so taking the
gust would systematically under-predict the hazard - it would report a
cooler conductor than the sustained flow can actually deliver. Between the
three wind-consuming hazards the same variable therefore carries three
different signs, and taking "the biggest available speed column" is wrong
in three different ways.
"""

from __future__ import annotations

import logging
import uuid

import numpy as np
import pandas as pd

from hazard_platform.foundation.temporal import panels as _panels
from hazard_platform.foundation.uncertainty.confidence import default_hazard_confidence
from hazard_platform.hazards.gold_cadence import assert_daily_gold
from hazard_platform.foundation.numerics import kernels as _numerics
from hazard_platform.hazards.thermal_sag import kernels
from hazard_platform.hazards.thermal_sag.config import ThermalSagHazardModelConfig
from hazard_platform.hazards.thermal_sag.schemas import HAZARD_DAILY_THERMAL_SAG

logger = logging.getLogger(__name__)

_STRING_SUPPORT_COLUMNS = {
    "grid_cell_id": "",
    "h3_res7": "",
    "h3_res8": "",
}

# Sustained speed, deliberately not the gust - see the module docstring.
_WIND_SPEED_COLUMNS = (
    "wind_speed_terrain_adj_mps",
    "wind_speed_coastal_adj_mps",
    "wind_speed_raw_mps",
)


class ThermalSagHazardPipeline:
    """Orchestrates the Thermal Sag model on per-cell daily data."""

    def __init__(
        self, config: ThermalSagHazardModelConfig | None = None,
    ) -> None:
        self.config = config or ThermalSagHazardModelConfig()
        self.run_id = str(uuid.uuid4())

    # ------------------------------------------------------------------ run

    def run(
        self,
        met_df: pd.DataFrame,
        support_df: pd.DataFrame,
        wind_gold_df: pd.DataFrame | None = None,
        source_forcing: str = "historical",
    ) -> pd.DataFrame:
        """Execute the Thermal Sag pipeline.

        Args:
            met_df: Daily meteorology with ``h3_index_res9``, ``date``,
                ``temperature_min_c``, ``temperature_max_c`` and optionally
                ``wind_speed_mps``, ``wind_direction_deg``,
                ``radiation_wm2``.
            support_df: Per-cell support with ``h3_index_res9``,
                ``grid_cell_id``, ``h3_res7``, ``h3_res8``,
                ``centroid_lat``, ``centroid_lon``, and optionally
                ``span_m``, ``attachment_height_m``,
                ``design_clearance_m``, ``conductor_diameter_m``,
                ``line_bearing_deg``, ``current_a``. Missing columns fall
                back to config defaults.
            wind_gold_df: Optional ``gold.grid_daily_wind`` output. The
                sustained site-adjusted speed is taken from it; the gust is
                deliberately not used, because wind is *protective* here and
                a gust would under-predict the hazard.
            source_forcing: Provenance label.

        Returns:
            DataFrame matching ``gold.grid_daily_thermal_sag``.
        """
        logger.info("Starting thermal sag pipeline (run_id=%s)", self.run_id)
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
        wind = self._align_wind(met, wind_gold_df)

        results = [
            self._process_panel(block, met, support_lookup, wind)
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

        # Emit columns in registered-schema order so the frame can be handed
        # to Spark against gold.grid_daily_thermal_sag without a reorder.
        result = result[[f.name for f in HAZARD_DAILY_THERMAL_SAG.fields]]

        logger.info("Thermal sag pipeline complete: %d rows", len(result))
        return result

    # ------------------------------------------------------- input assembly

    def _build_support_lookup(self, support_df: pd.DataFrame) -> dict[str, dict]:
        """Per-cell support as a dict keyed by cell id."""
        cfg = self.config
        numeric_defaults = {
            "centroid_lat": 0.0,
            "centroid_lon": 0.0,
            "span_m": cfg.geometry.default_span_m,
            "attachment_height_m": cfg.geometry.default_attachment_height_m,
            "design_clearance_m": cfg.geometry.default_design_clearance_m,
            "conductor_diameter_m": cfg.conductor.default_diameter_m,
            "line_bearing_deg": cfg.heat_balance.default_line_bearing_deg,
            "current_a": cfg.conductor.default_current_a,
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

    def _align_wind(
        self, met: pd.DataFrame, wind_gold_df: pd.DataFrame | None,
    ) -> dict | None:
        """Join the wind hazard gold onto the panel-sorted met frame.

        Returns ``None`` when nothing usable was supplied, in which case
        the caller falls back to met wind. Cells outside the returned set
        keep the met fallback, so a run can mix covered and uncovered cells.
        """
        if wind_gold_df is None or len(wind_gold_df) == 0:
            logger.info(
                "No wind hazard gold supplied; falling back to met wind. "
                "Wind is protective in this model, so the speed source "
                "moves the answer in the opposite direction from the Wind "
                "Loading hazard.",
            )
            return None
        speed_col = next(
            (c for c in _WIND_SPEED_COLUMNS if c in wind_gold_df.columns), None,
        )
        if speed_col is None:
            logger.warning(
                "Wind gold has none of %s; falling back to met wind",
                list(_WIND_SPEED_COLUMNS),
            )
            return None
        logger.info("Using wind hazard gold column %r", speed_col)

        # The wind hazard can now be run at sub-daily cadence, and the
        # join below keeps one row per cell-day - whichever sorts first.
        # See hazards/gold_cadence for why this refuses rather than
        # aggregating on the caller's behalf.
        assert_daily_gold(wind_gold_df, source="wind hazard gold")

        wind = wind_gold_df.copy()
        wind["date"] = pd.to_datetime(wind["date"])
        keys = ["h3_index_res9", "date"]
        joined = met[keys].merge(
            wind.drop_duplicates(subset=keys), on=keys, how="left",
        )
        n = len(met)
        return {
            "speed": np.nan_to_num(
                joined[speed_col].to_numpy(dtype=np.float64), nan=0.0,
            ),
            "direction": (
                np.nan_to_num(
                    joined["wind_direction_deg"].to_numpy(dtype=np.float64),
                    nan=0.0,
                )
                if "wind_direction_deg" in joined.columns
                else np.zeros(n, dtype=np.float64)
            ),
            "cells": set(wind["h3_index_res9"].unique()),
        }

    # --------------------------------------------------------- panel physics

    def _process_panel(
        self,
        panel: _panels.CellPanel,
        met: pd.DataFrame,
        support_lookup: dict[str, dict],
        wind: dict | None,
    ) -> pd.DataFrame:
        """Run every section for a whole ``(n_cells, n_days)`` panel.

        Fully vectorized. The heat balance is iterated, but that iteration
        is an inner solve at each timestep, not a walk through time.
        """
        cfg = self.config
        n_cells, n_days = panel.n_cells, panel.n_days
        shape = (n_cells, n_days)
        support = [support_lookup[c] for c in panel.cells]

        def _met(name: str, default: float) -> np.ndarray:
            if name in met.columns:
                return panel.gather(met[name].to_numpy(dtype=np.float64))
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
        radiation = np.clip(
            np.nan_to_num(
                _met("radiation_wm2", cfg.heat_balance.default_radiation_wm2),
                nan=cfg.heat_balance.default_radiation_wm2,
            ),
            0.0, v.radiation_max_wm2,
        )
        coverage = ~np.isnan(t_max)
        t_mean = kernels.mean_temperature(t_min, t_max)
        # Sag is a daily-peak problem, so the balance is driven by the
        # afternoon maximum rather than the daily mean.
        t_air = np.where(np.isnan(t_max), t_mean, t_max)

        # --- Section 2: Wind, preferring the wind hazard gold ---------
        met_speed = np.clip(
            np.nan_to_num(_met("wind_speed_mps", 2.0), nan=2.0),
            0.0, v.wind_max_mps,
        )
        met_direction = np.nan_to_num(_met("wind_direction_deg", 90.0), nan=90.0)
        if wind is None:
            wind_speed, wind_direction = met_speed, met_direction
        else:
            has_gold = np.array(
                [c in wind["cells"] for c in panel.cells], dtype=bool,
            )[:, None]
            wind_speed = np.clip(
                np.where(has_gold, panel.gather(wind["speed"]), met_speed),
                0.0, v.wind_max_mps,
            )
            wind_direction = np.where(
                has_gold, panel.gather(wind["direction"]), met_direction,
            )

        # --- Section 3: Direction factor -------------------------------
        hb = cfg.heat_balance
        line_bearing = per_cell("line_bearing_deg")
        direction_factor = kernels.wind_direction_factor(
            wind_direction, np.broadcast_to(line_bearing, shape),
            parallel_floor=hb.parallel_wind_floor,
        )

        # --- Section 4: Conductor temperature --------------------------
        cd = cfg.conductor
        diameter = per_cell("conductor_diameter_m")
        current = per_cell("current_a")
        solved = kernels.conductor_temperature(
            t_air, wind_speed, direction_factor, radiation,
            np.broadcast_to(current, shape), np.broadcast_to(diameter, shape),
            natural_coefficient=hb.natural_coefficient,
            forced_coefficient=hb.forced_coefficient,
            forced_exponent=hb.forced_exponent,
            emissivity=hb.emissivity,
            absorptivity=hb.absorptivity,
            resistance_ohm_per_m_at_20c=cd.resistance_ohm_per_m_at_20c,
            temperature_coefficient=cd.resistance_temperature_coefficient,
            iterations=hb.solve_iterations,
            relaxation=hb.solve_relaxation,
            max_rise_c=hb.max_rise_c,
        )
        t_cond = solved["temperature_c"]

        # Diagnostic terms, reported so the balance can be audited.
        convective = kernels.convective_cooling(
            t_cond, t_air, wind_speed, direction_factor,
            np.broadcast_to(diameter, shape),
            natural_coefficient=hb.natural_coefficient,
            forced_coefficient=hb.forced_coefficient,
            forced_exponent=hb.forced_exponent,
        )
        radiative = kernels.radiative_cooling(
            t_cond, t_air, np.broadcast_to(diameter, shape),
            emissivity=hb.emissivity,
        )
        solar = kernels.solar_heat_gain(
            radiation, np.broadcast_to(diameter, shape),
            absorptivity=hb.absorptivity,
        )
        joule = kernels.joule_heating(
            np.broadcast_to(current, shape), t_cond,
            resistance_ohm_per_m_at_20c=cd.resistance_ohm_per_m_at_20c,
            temperature_coefficient=cd.resistance_temperature_coefficient,
        )

        # --- Section 5: Sag --------------------------------------------
        gm = cfg.geometry
        span = per_cell("span_m")
        elongation = kernels.thermal_elongation(
            t_cond,
            reference_temp_c=cd.reference_temp_c,
            expansion_coefficient_per_c=cd.expansion_coefficient_per_c,
        )
        sag = kernels.sag_from_temperature(
            np.broadcast_to(span, shape), elongation,
            reference_sag_fraction=gm.reference_sag_fraction,
        )
        reference_sag = np.broadcast_to(span, shape) * gm.reference_sag_fraction
        sag_increase = sag - reference_sag

        # --- Section 6: Clearance --------------------------------------
        clearance = kernels.ground_clearance(
            np.broadcast_to(per_cell("attachment_height_m"), shape), sag,
        )
        margin = kernels.clearance_margin(
            clearance, np.broadcast_to(per_cell("design_clearance_m"), shape),
        )
        violation = kernels.clearance_violation_risk(
            margin, scale_m=gm.violation_scale_m,
        )
        # Partial windows accumulate, so the index does not step up on the
        # day the 30-day window first fills - see the kernel docstring.
        exceedance_days = kernels.sag_exceedance_days(
            sag_increase, gm.exceedance_window_days,
            gm.sag_exceedance_threshold_m,
        )

        # --- Section 7: Favorability + chronic -------------------------
        fv = cfg.favorability
        calm = kernels.calm_index(
            wind_speed, reference_mps=fv.calm_reference_mps,
        )
        rise_norm = np.clip(solved["rise_c"] / fv.rise_reference_c, 0.0, 1.0)
        solar_norm = np.clip(radiation / fv.solar_reference_wm2, 0.0, 1.0)
        favorability = kernels.thermal_sag_favorability(
            rise_norm, calm, solar_norm,
            w_rise=fv.w_rise, w_calm=fv.w_calm, w_solar=fv.w_solar,
        )
        chronic = kernels.chronic_sag_functional(
            favorability, cfg.chronic.kappa,
        )

        # --- Section 8: Climatology ------------------------------------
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
            "max_temperature": np.round(flat(t_max), 2),
            "mean_temperature": np.round(flat(t_mean), 2),
            "wind_speed_mps": np.round(flat(wind_speed), 3),
            "wind_direction_deg": np.round(flat(wind_direction), 1),
            "radiation_wm2": np.round(flat(radiation), 1),
            "current_a": np.round(
                flat(np.broadcast_to(current, shape)), 1,
            ),
            "wind_direction_factor": np.round(flat(direction_factor), 4),
            "calm_index": np.round(flat(calm), 4),
            "conductor_temperature_c": np.round(flat(t_cond), 3),
            "conductor_temperature_rise_c": np.round(flat(solved["rise_c"]), 3),
            "heat_balance_residual_w_m": flat(solved["residual_w_m"]),
            "convective_cooling_w_m": np.round(flat(convective), 4),
            "radiative_cooling_w_m": np.round(flat(radiative), 4),
            "solar_heat_gain_w_m": np.round(flat(solar), 4),
            "joule_heating_w_m": np.round(flat(joule), 4),
            "thermal_elongation": flat(elongation),
            "sag_m": np.round(flat(sag), 4),
            "sag_increase_m": np.round(flat(sag_increase), 4),
            "ground_clearance_m": np.round(flat(clearance), 4),
            "clearance_margin_m": np.round(flat(margin), 4),
            "clearance_violation_risk": np.round(flat(violation), 6),
            "sag_exceedance_days_30d": np.round(flat(exceedance_days), 1),
            "thermal_sag_favorability": np.round(flat(favorability), 6),
            "chronic_sag_functional": np.round(flat(chronic), 4),
            "thermal_sag_climatology_mean": np.round(flat(clim_mean_ts), 6),
            "thermal_sag_anomaly": np.round(flat(anomaly), 6),
            "thermal_sag_anomaly_normalized": np.round(flat(anomaly_norm), 4),
            "thermal_sag_percentile": np.round(flat(percentile), 2),
            "span_m": np.round(flat(span), 2),
            "attachment_height_m": np.round(
                flat(np.broadcast_to(per_cell("attachment_height_m"), shape)), 3,
            ),
            "design_clearance_m": np.round(
                flat(np.broadcast_to(per_cell("design_clearance_m"), shape)), 3,
            ),
            "conductor_diameter_m": np.round(flat(diameter), 5),
            "line_bearing_deg": np.round(flat(line_bearing), 1),
            "coverage_flag": flat(coverage).astype(bool),
            "_panel_cell_rank": np.repeat(panel.cell_rank, n_days),
        })

    # ------------------------------------------------------- domain scoring

    def _apply_global_normalization(self, result: pd.DataFrame) -> pd.DataFrame:
        """Fixed references, each anchored on a quantity this model declares.

        Min-max against the run's own extremes made this index a statement
        about whichever cells and days were in the call, so two regimes
        scored separately could not be compared at all - the comparability
        defect corrected for seven other hazards and not for this one.
        """
        cfg = self.config
        # PER-SPAN, not a domain extreme: a sag increase matters in
        # proportion to the clearance it eats into, and that clearance is a
        # static attribute of the span already emitted beside it. So this
        # is the fraction of ITS OWN clearance each span has given up -
        # physically meaningful, and independent of which other spans
        # happen to be in the call.
        clearance = result["design_clearance_m"].to_numpy(dtype=np.float64)
        clearance = np.where(
            np.isfinite(clearance) & (clearance > 0.0),
            clearance, cfg.geometry.default_design_clearance_m,
        )
        result["_sag_n"] = np.clip(
            result["sag_increase_m"].to_numpy(dtype=np.float64) / clearance,
            0.0, 1.0,
        )
        # A count of days in a k-day window cannot exceed the window.
        result["_exc_n"] = _numerics.normalize_to_reference(
            result["sag_exceedance_days_30d"].to_numpy(dtype=np.float64),
            float(cfg.geometry.exceedance_window_days),
            label="thermal_sag sag_exceedance_days_30d",
        )
        # chronic and anomaly carry weight 0.0 and are left unnormalised;
        # see ``config.HazardIndexConfig``.
        result["_chronic_n"] = result["chronic_sag_functional"].to_numpy(
            dtype=np.float64,
        )
        result["_anom_n"] = result["thermal_sag_anomaly"].to_numpy(
            dtype=np.float64,
        )
        return result

    def _compute_hazard_index(self, result: pd.DataFrame) -> pd.DataFrame:
        hi = self.config.hazard_index
        clip = self.config.clipping
        index = kernels.thermal_sag_index(
            result["clearance_violation_risk"].to_numpy(dtype=np.float64),
            result["thermal_sag_favorability"].to_numpy(dtype=np.float64),
            result["_sag_n"].to_numpy(),
            result["_exc_n"].to_numpy(),
            result["_chronic_n"].to_numpy(),
            result["_anom_n"].to_numpy(),
            c1=hi.c1_violation, c2=hi.c2_favorability, c3=hi.c3_sag,
            c4=hi.c4_exceedance, c5=hi.c5_chronic, c6=hi.c6_anomaly,
        )
        result = result.drop(
            columns=["_sag_n", "_exc_n", "_chronic_n", "_anom_n"],
        )
        result["thermal_sag_hazard_index"] = np.round(
            np.clip(index, clip.index_min, clip.index_max), 6,
        )
        return result
