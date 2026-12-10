"""Wind-Induced Fatigue Support hazard model pipeline.

Foundation-consuming greenfield pipeline (Phase E), and a **support**
model: it takes the Wind hazard's gold output as an input and scores
conductor strand fatigue at suspension clamps from aeolian vibration.

Per-cell daily processing:

1.  Validation
2.  Wind speed from the Wind hazard gold (or met fallback)
3.  Turbulence intensity from roughness -> suppression of coherent shedding
4.  Aeolian wind window + steadiness
5.  Strouhal shedding frequency and cycles per day
6.  Tension factor from temperature
7.  Vibration amplitude -> clamp bending strain
8.  Endurance-limited Miner damage increment -> cumulative damage
9.  Favorability composite + chronic functional
10. Monthly climatology + anomaly + percentile
11. Composite wind-fatigue hazard index

Execution model
---------------

Cells are processed as **panels** of shape ``(n_cells, n_days)`` with time
on the last axis, via :mod:`foundation.temporal.panels`.

Unlike every other Phase-E hazard here, this one has **no sequential day
loop at all**. Fatigue accumulation is irreversible, so it is a plain
cumulative sum along the time axis rather than a recursion with a recovery
term, and the whole pipeline is a single vectorized pass over the panel.

Which wind speed, and why it matters differently here
-----------------------------------------------------

The Wind hazard's gold carries several speeds. This model wants the
**sustained site-adjusted** speed, for a different reason than Salt Spray
did: the excitation window is a narrow band around 1-7 m/s, so a gust
multiplier does not merely inflate the answer - it pushes the cell *out of
the band entirely* and reports zero fatigue on exactly the days that cause
it. Taking the largest available speed column would invert the result
rather than scale it.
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
from hazard_platform.hazards.wind_fatigue import kernels
from hazard_platform.hazards.wind_fatigue.config import WindFatigueHazardModelConfig
from hazard_platform.hazards.wind_fatigue.schemas import HAZARD_DAILY_WIND_FATIGUE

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


class WindFatigueHazardPipeline:
    """Orchestrates the Wind-Induced Fatigue model on per-cell daily data."""

    def __init__(
        self, config: WindFatigueHazardModelConfig | None = None,
    ) -> None:
        self.config = config or WindFatigueHazardModelConfig()
        self.run_id = str(uuid.uuid4())

    # ------------------------------------------------------------------ run

    def run(
        self,
        met_df: pd.DataFrame,
        support_df: pd.DataFrame,
        wind_gold_df: pd.DataFrame | None = None,
        source_forcing: str = "historical",
    ) -> pd.DataFrame:
        """Execute the Wind-Induced Fatigue pipeline.

        Args:
            met_df: Daily meteorology with ``h3_index_res9``, ``date``,
                ``temperature_min_c``, ``temperature_max_c`` and optionally
                ``wind_speed_mps``.
            support_df: Per-cell support with ``h3_index_res9``,
                ``grid_cell_id``, ``h3_res7``, ``h3_res8``,
                ``centroid_lat``, ``centroid_lon``, and optionally
                ``conductor_diameter_m``, ``damping_index``, ``z0_m``.
                Missing columns fall back to config defaults.
            wind_gold_df: Optional ``gold.grid_daily_wind`` output. The
                sustained site-adjusted speed is taken from it; the gust
                column is deliberately not used, because the excitation
                window is a narrow band and a gust multiplier pushes cells
                out of it rather than merely scaling the answer.
            source_forcing: Provenance label.

        Returns:
            DataFrame matching ``gold.grid_daily_wind_fatigue``.
        """
        logger.info("Starting wind fatigue pipeline (run_id=%s)", self.run_id)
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
        # to Spark against gold.grid_daily_wind_fatigue without a reorder.
        result = result[[f.name for f in HAZARD_DAILY_WIND_FATIGUE.fields]]

        logger.info("Wind fatigue pipeline complete: %d rows", len(result))
        return result

    # ------------------------------------------------------- input assembly

    def _build_support_lookup(self, support_df: pd.DataFrame) -> dict[str, dict]:
        """Per-cell support as a dict keyed by cell id."""
        cfg = self.config
        numeric_defaults = {
            "centroid_lat": 0.0,
            "centroid_lon": 0.0,
            "conductor_diameter_m": cfg.conductor.default_diameter_m,
            "damping_index": cfg.conductor.default_damping_index,
            "z0_m": cfg.flow.default_z0_m,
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
                "The excitation window is a narrow 1-7 m/s band, so the "
                "speed source materially changes which days count.",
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
        return {
            "speed": np.nan_to_num(
                joined[speed_col].to_numpy(dtype=np.float64), nan=0.0,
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

        Fully vectorized - there is no inner day loop, because fatigue
        accumulation is a cumulative sum rather than a recursion with a
        recovery term.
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
        coverage = ~np.isnan(t_min)
        t_mean = kernels.mean_temperature(t_min, t_max)

        # --- Section 2: Wind, preferring the wind hazard gold ---------
        met_speed = np.clip(
            np.nan_to_num(_met("wind_speed_mps", 4.0), nan=4.0),
            0.0, v.wind_max_mps,
        )
        if wind is None:
            wind_speed = met_speed
        else:
            has_gold = np.array(
                [c in wind["cells"] for c in panel.cells], dtype=bool,
            )[:, None]
            wind_speed = np.clip(
                np.where(has_gold, panel.gather(wind["speed"]), met_speed),
                0.0, v.wind_max_mps,
            )

        # --- Section 3: Flow character --------------------------------
        fl = cfg.flow
        z0 = per_cell("z0_m")
        ti = kernels.turbulence_intensity(
            z0[:, 0],
            height_m=fl.measurement_height_m,
            floor=fl.ti_floor,
            ceiling=fl.ti_ceiling,
        )
        suppression = kernels.turbulence_suppression(
            np.broadcast_to(ti[:, None], shape),
            reference_ti=fl.reference_ti,
            exponent=fl.ti_exponent,
        )
        window = kernels.aeolian_wind_window(
            wind_speed,
            low_mps=fl.low_mps,
            high_mps=fl.high_mps,
            edge_sigma_mps=fl.edge_sigma_mps,
        )
        wind_std = kernels.rolling_std_partial(wind_speed, fl.steadiness_window_days)
        steady = kernels.steadiness(
            np.nan_to_num(wind_std, nan=0.0),
            reference_std_mps=fl.steadiness_reference_std_mps,
        )

        # --- Sections 4-5: Conductor response -------------------------
        cd = cfg.conductor
        diameter = per_cell("conductor_diameter_m")
        shedding = kernels.vortex_shedding_frequency(
            wind_speed, np.broadcast_to(diameter, shape), strouhal=cd.strouhal,
        )
        tension = kernels.tension_factor(
            t_mean,
            reference_temp_c=cd.tension_reference_temp_c,
            per_degree=cd.tension_per_degree,
            max_factor=cd.tension_max_factor,
        )
        amplitude = kernels.vibration_amplitude_ratio(
            window, suppression, steady, tension,
            np.broadcast_to(per_cell("damping_index"), shape),
            max_amplitude_ratio=cd.max_amplitude_ratio,
        )
        strain = kernels.bending_strain_microstrain(
            amplitude, shedding, np.broadcast_to(diameter, shape),
            scale=cfg.bending.scale,
        )
        cycles = kernels.cycles_per_day(
            shedding, np.full(shape, cd.active_fraction),
        )

        # --- Section 6: Endurance-limited damage ----------------------
        dm = cfg.damage
        increment = kernels.endurance_limited_damage(
            strain, cycles,
            endurance_limit_microstrain=dm.endurance_limit_microstrain,
            cycles_to_failure_at_reference=dm.cycles_to_failure_at_reference,
            reference_strain_microstrain=dm.reference_strain_microstrain,
            slope_exponent=dm.slope_exponent,
        )
        # Irreversible, so a cumulative sum rather than a recursion.
        cumulative = np.cumsum(increment, axis=-1)
        remaining = kernels.remaining_life_fraction(cumulative)
        above_limit = strain > dm.endurance_limit_microstrain
        exceedance_days = kernels.rolling_sum_partial(
            above_limit.astype(np.float64), dm.exceedance_window_days,
        )

        # --- Section 7: Favorability + chronic ------------------------
        fv = cfg.favorability
        favorability = kernels.wind_fatigue_favorability(
            window, suppression, steady,
            w_window=fv.w_window,
            w_suppression=fv.w_suppression,
            w_steadiness=fv.w_steadiness,
        )
        chronic = kernels.chronic_fatigue_functional(
            favorability, cfg.chronic.kappa,
        )

        # --- Section 8: Climatology -----------------------------------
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
            "mean_temperature": np.round(flat(t_mean), 2),
            "wind_speed_mps": np.round(flat(wind_speed), 3),
            "wind_speed_std_3d": np.round(flat(wind_std), 4),
            "turbulence_intensity": np.round(flat(ti), 4),
            "turbulence_suppression": np.round(flat(suppression), 4),
            "aeolian_wind_window": np.round(flat(window), 4),
            "steadiness": np.round(flat(steady), 4),
            "vortex_shedding_frequency_hz": np.round(flat(shedding), 3),
            "tension_factor": np.round(flat(tension), 4),
            "vibration_amplitude_ratio": np.round(flat(amplitude), 5),
            "bending_strain_ue": np.round(flat(strain), 3),
            "cycles_per_day": np.round(flat(cycles), 1),
            "above_endurance_limit": flat(above_limit).astype(bool),
            "endurance_exceedance_days_30d": np.round(flat(exceedance_days), 1),
            "daily_damage_increment": flat(increment),
            "cumulative_fatigue_damage": flat(cumulative),
            "remaining_life_fraction": np.round(flat(remaining), 6),
            "wind_fatigue_favorability": np.round(flat(favorability), 6),
            "chronic_fatigue_functional": np.round(flat(chronic), 4),
            "wind_fatigue_climatology_mean": np.round(flat(clim_mean_ts), 6),
            "wind_fatigue_anomaly": np.round(flat(anomaly), 6),
            "wind_fatigue_anomaly_normalized": np.round(flat(anomaly_norm), 4),
            "wind_fatigue_percentile": np.round(flat(percentile), 2),
            "conductor_diameter_m": np.round(flat(diameter), 5),
            "damping_index": np.round(
                flat(np.broadcast_to(per_cell("damping_index"), shape)), 4,
            ),
            "z0_m": np.round(flat(z0), 5),
            "coverage_flag": flat(coverage).astype(bool),
            "_panel_cell_rank": np.repeat(panel.cell_rank, n_days),
        })

    # ------------------------------------------------------- domain scoring

    def _apply_global_normalization(self, result: pd.DataFrame) -> pd.DataFrame:
        """Fixed references, each anchored on a quantity this model declares.

        Min-max against the run's own extremes made this index a statement
        about whichever cells and days happened to be in the call: two
        regimes scored in separate runs each had their own narrow spread
        stretched across [0, 1] and could not be compared at all. Measured
        for frost heave, wet-dry and galloping, that artefact alone turned
        six holding orderings into failures. Corrected for wind, ice, snow
        and soil by dcb7f9c and for those three by eec7f5b; this hazard
        never received it.
        """
        cfg = self.config
        # MINER'S RULE: damage 1.0 IS failure, so the index term reads as
        # the fraction of fatigue life consumed. The same reference
        # wet-dry uses for its own Miner accumulation.
        result["_damage_n"] = _numerics.normalize_to_reference(
            result["cumulative_fatigue_damage"].to_numpy(dtype=np.float64),
            1.0, label="wind_fatigue cumulative_fatigue_damage",
        )
        # THE MODEL'S OWN CREDIBLE MAXIMUM, not the endurance limit. The
        # limit was used first and the cap guard was right to object: once
        # the strain scale was derived from Poffenberger-Swart rather than
        # hand-set, strain exceeded 150 on 100 % of a light-wind fixture
        # (max 169.7), so the reference saturated everywhere and destroyed
        # the ordering among exactly the rows that matter.
        #
        # The worst this model can produce is the amplitude cap at the top
        # of the aeolian band, and the diameter CANCELS:
        #
        #   scale * (r_max * d) * (S * v_high / d) = scale * r_max * S * v_high
        #
        # so the reference is a property of the model's declared limits
        # alone - 873 microstrain for the shipped values - and no new
        # constant is introduced.
        strain_reference = (
            cfg.bending.scale
            * cfg.conductor.max_amplitude_ratio
            * cfg.conductor.strouhal
            * cfg.flow.high_mps
        )
        result["_strain_n"] = _numerics.normalize_to_reference(
            result["bending_strain_ue"].to_numpy(dtype=np.float64),
            strain_reference,
            label="wind_fatigue bending_strain_ue",
        )
        # A count of days in a k-day window cannot exceed the window.
        result["_exc_n"] = _numerics.normalize_to_reference(
            result["endurance_exceedance_days_30d"].to_numpy(dtype=np.float64),
            float(cfg.damage.exceedance_window_days),
            label="wind_fatigue endurance_exceedance_days_30d",
        )
        # chronic and anomaly carry weight 0.0 and are left unnormalised:
        # the chronic functional is an unbounded running cumsum with no
        # fixed reference to divide by, and the anomaly is a value minus
        # its own climatology, which works against an absolute-severity
        # index. See ``config.HazardIndexConfig``.
        result["_chronic_n"] = result[
            "chronic_fatigue_functional"
        ].to_numpy(dtype=np.float64)
        result["_anom_n"] = result["wind_fatigue_anomaly"].to_numpy(
            dtype=np.float64,
        )
        return result

    def _compute_hazard_index(self, result: pd.DataFrame) -> pd.DataFrame:
        hi = self.config.hazard_index
        clip = self.config.clipping
        index = kernels.wind_fatigue_index(
            result["_damage_n"].to_numpy(),
            result["wind_fatigue_favorability"].to_numpy(dtype=np.float64),
            result["_strain_n"].to_numpy(),
            result["_exc_n"].to_numpy(),
            result["_chronic_n"].to_numpy(),
            result["_anom_n"].to_numpy(),
            c1=hi.c1_damage, c2=hi.c2_favorability, c3=hi.c3_strain,
            c4=hi.c4_exceedance, c5=hi.c5_chronic, c6=hi.c6_anomaly,
        )
        result = result.drop(
            columns=["_damage_n", "_strain_n", "_exc_n", "_chronic_n", "_anom_n"],
        )
        result["wind_fatigue_hazard_index"] = np.round(
            np.clip(index, clip.index_min, clip.index_max), 6,
        )
        return result
