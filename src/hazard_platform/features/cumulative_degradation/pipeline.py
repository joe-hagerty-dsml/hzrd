"""Cumulative Degradation Pipeline.

Consumes existing daily hazard model outputs and integrates them over time:

- **Daily integration** — cumsum of daily rates shows real-time damage
  accumulation within the observation window (what you SEE in charts).
- **Power-law projection** — projects forward from current state to
  estimate remaining life at planning horizons (5/10/25/40 years).

Three sub-pipelines:
    1. ``run_corrosion``  — metal loss on hardware/conductors
    2. ``run_wood_decay`` — shell loss on wood poles
    3. ``run_thermal``    — annealing + connector fatigue
"""

from __future__ import annotations

import logging
import uuid

import numpy as np
import pandas as pd

from hazard_platform.features.cumulative_degradation.config import (
    CumulativeDegradationConfig,
)
from hazard_platform.features.cumulative_degradation import kernels

logger = logging.getLogger(__name__)

_H3 = "h3_index_res9"
_DATE = "date"


class CumulativeDegradationPipeline:

    def __init__(self, config: CumulativeDegradationConfig | None = None) -> None:
        self.config = config or CumulativeDegradationConfig()
        self.run_id = str(uuid.uuid4())

    # ═══════════════════════════════════════════════════════════════════════
    # 1. Corrosion metal loss
    # ═══════════════════════════════════════════════════════════════════════

    def run_corrosion(
        self,
        corrosion_hazard: pd.DataFrame,
        asset_ages_years: pd.DataFrame,
    ) -> pd.DataFrame:
        """Compute corrosion degradation with day-by-day integration.

        ``corrosion_cumulative_um`` = prior_damage + cumsum(daily_rate/365).
        This evolves visibly day-over-day so animated charts show the
        gradient building from low to high.
        """
        cfg = self.config.corrosion
        hcfg = self.config.horizon
        df = corrosion_hazard.copy()

        tow = df.get("time_of_wetness", df.get("tow_fraction",
              df.get("corrosion_hazard_index", pd.Series(0.5, index=df.index))))
        cl = df.get("chloride_loading", df.get("chloride_loading_index",
             pd.Series(0.3, index=df.index)))
        marine = df.get("marine_exposure", pd.Series(0.1, index=df.index))
        temp = df.get("temperature_mean_c", df.get("temperature_factor",
               pd.Series(15.0, index=df.index)))

        # Per-row daily rate
        marine_val = float(marine.mean()) if marine.nunique() > 10 else float(marine.iloc[0])
        daily_rate = kernels.corrosion_daily_rate(
            tow.values.astype(np.float64),
            cl.values.astype(np.float64),
            marine_val,
            temp.values.astype(np.float64),
            k_base=cfg.k_base_um_per_year, cl_scale=cfg.chloride_scale,
            marine_amp=cfg.marine_amplification,
            temp_ref=cfg.temp_ref_c, temp_sens=cfg.temp_sensitivity,
        )

        result = df[[_H3, _DATE]].copy()
        result["corrosion_daily_rate_um_yr"] = np.round(daily_rate, 2)

        rows = []
        for cell, g in result.sort_values([_H3, _DATE]).groupby(_H3, sort=False):
            rates = g["corrosion_daily_rate_um_yr"].values

            age_row = asset_ages_years[asset_ages_years[_H3] == cell]
            base_age = float(age_row["age_years"].iloc[0]) if len(age_row) > 0 else 20.0

            # Prior damage from power-law at asset's current age
            annual_rate_mean = float(np.mean(rates))
            prior_damage = kernels.corrosion_cumulative_loss(
                np.array([annual_rate_mean]), np.array([base_age]), cfg.n_exponent)[0]

            # Day-by-day integration ON TOP of prior damage
            daily_increment_um = rates / 365.0
            cum = prior_damage + np.cumsum(daily_increment_um)

            ages = base_age + np.arange(len(g)) / 365.0

            g_out = g.copy()
            g_out["corrosion_cumulative_um"] = np.round(cum, 1)
            g_out["asset_age_years"] = np.round(ages, 2)

            # Remaining life + exceedance
            current_damage = float(cum[-1])
            rl = kernels.remaining_life_probabilistic(
                current_damage, annual_rate_mean, hcfg.rate_cv,
                cfg.critical_threshold_um, hcfg.n_samples)
            g_out["corrosion_remaining_life_p50"] = rl["p50"]

            for horizon in hcfg.projection_years:
                prob = kernels.threshold_exceedance_probability(
                    current_damage, annual_rate_mean, hcfg.rate_cv,
                    cfg.critical_threshold_um, float(horizon), hcfg.n_samples)
                g_out[f"corrosion_fail_prob_{horizon}y"] = round(prob, 3)

            damage_frac = min(current_damage / cfg.critical_threshold_um, 1.0)
            age_frac = min(float(ages[-1]) / 40.0, 1.0)
            env_sev = float(np.clip(np.mean(tow.loc[g.index].values), 0, 1))
            g_out["corrosion_inspection_priority"] = round(
                kernels.inspection_priority(
                    damage_frac, 0.5, age_frac, env_sev,
                    **self.config.inspection.model_dump()), 3)
            rows.append(g_out)

        return pd.concat(rows, ignore_index=True)

    # ═══════════════════════════════════════════════════════════════════════
    # 2. Wood pole decay
    # ═══════════════════════════════════════════════════════════════════════

    def run_wood_decay(
        self,
        soil_hazard: pd.DataFrame,
        asset_ages_years: pd.DataFrame,
    ) -> pd.DataFrame:
        """Compute wood decay with day-by-day shell loss integration."""
        cfg = self.config.wood_decay
        hcfg = self.config.horizon
        df = soil_hazard.copy()

        sat = df.get("saturation_ratio", df.get("hazard_index",
              pd.Series(0.4, index=df.index)))
        temp = df.get("temperature_mean_c", pd.Series(15.0, index=df.index))

        result = df[[_H3, _DATE]].copy()
        rows = []

        for cell, g in result.sort_values([_H3, _DATE]).groupby(_H3, sort=False):
            age_row = asset_ages_years[asset_ages_years[_H3] == cell]
            base_age = float(age_row["age_years"].iloc[0]) if len(age_row) > 0 else 25.0
            ages = base_age + np.arange(len(g)) / 365.0

            cell_sat = sat.loc[g.index].values.astype(np.float64)
            cell_temp = temp.loc[g.index].values.astype(np.float64)

            daily_rate = kernels.wood_daily_decay_rate(
                cell_sat, cell_temp, ages,
                k_base=cfg.k_base_mm_per_year,
                moisture_optimal=cfg.moisture_optimal_fraction,
                moisture_sigma=cfg.moisture_sigma,
                temp_optimal=cfg.temp_optimal_c,
                temp_sigma=cfg.temp_sigma_c,
                temp_floor=cfg.temp_floor_c,
                retention_initial=cfg.preservative_retention_initial,
                half_life=cfg.preservative_half_life_years,
                soil_ph=cfg.default_soil_ph,
                ph_sensitivity=cfg.ph_sensitivity,
            )

            # Prior damage estimate: average rate × base_age years
            avg_rate = float(np.mean(daily_rate))
            prior_loss = avg_rate * base_age * 0.4  # discount — preservative was stronger earlier

            # Day-by-day integration
            daily_increment_mm = daily_rate / 365.0
            cum = prior_loss + np.cumsum(daily_increment_mm)

            remaining_shell = kernels.wood_remaining_shell(cum, cfg.original_diameter_mm)

            g_out = g.copy()
            g_out["decay_daily_rate_mm_yr"] = np.round(daily_rate, 3)
            g_out["decay_cumulative_mm"] = np.round(cum, 2)
            g_out["remaining_shell_mm"] = np.round(remaining_shell, 1)
            g_out["asset_age_years"] = np.round(ages, 2)

            current_loss = float(cum[-1])
            rl = kernels.remaining_life_probabilistic(
                current_loss, avg_rate, hcfg.rate_cv,
                cfg.critical_threshold_mm, hcfg.n_samples)
            g_out["decay_remaining_life_p50"] = rl["p50"]

            for horizon in hcfg.projection_years:
                prob = kernels.threshold_exceedance_probability(
                    current_loss, avg_rate, hcfg.rate_cv,
                    cfg.critical_threshold_mm, float(horizon), hcfg.n_samples)
                g_out[f"decay_fail_prob_{horizon}y"] = round(prob, 3)

            damage_frac = min(current_loss / cfg.critical_threshold_mm, 1.0)
            age_frac = min(float(ages[-1]) / 50.0, 1.0)
            env_sev = float(np.clip(np.mean(cell_sat), 0, 1))
            g_out["decay_inspection_priority"] = round(
                kernels.inspection_priority(
                    damage_frac, 0.5, age_frac, env_sev,
                    **self.config.inspection.model_dump()), 3)
            rows.append(g_out)

        return pd.concat(rows, ignore_index=True)

    # ═══════════════════════════════════════════════════════════════════════
    # 3. Thermal conductor aging
    # ═══════════════════════════════════════════════════════════════════════

    def run_thermal(
        self,
        thermal_hazard: pd.DataFrame,
        asset_ages_years: pd.DataFrame,
    ) -> pd.DataFrame:
        """Compute thermal aging with day-by-day accumulation."""
        cfg = self.config.thermal_aging
        hcfg = self.config.horizon
        df = thermal_hazard.copy()

        t_max = df.get("temperature_max_c", df.get("max_temperature",
                pd.Series(30.0, index=df.index)))
        t_min = df.get("temperature_min_c", df.get("min_temperature",
                pd.Series(10.0, index=df.index)))
        diurnal = df.get("diurnal_temperature_range",
                         (t_max - t_min).clip(lower=0))

        result = df[[_H3, _DATE]].copy()
        rows = []

        for cell, g in result.sort_values([_H3, _DATE]).groupby(_H3, sort=False):
            cell_tmax = t_max.loc[g.index].values.astype(np.float64)
            cell_diurnal = diurnal.loc[g.index].values.astype(np.float64)

            t_cond = kernels.conductor_temperature_proxy(
                cell_tmax, cfg.solar_gain_c, cfg.load_gain_c)

            # Annealing — day-by-day
            anneal_daily = kernels.annealing_daily_damage(
                t_cond, cfg.annealing_onset_c, cfg.annealing_rate_pct_per_1000h)

            # Add prior annealing from asset age (estimate based on avg daily damage)
            age_row = asset_ages_years[asset_ages_years[_H3] == cell]
            base_age = float(age_row["age_years"].iloc[0]) if len(age_row) > 0 else 15.0
            avg_anneal_daily = float(np.mean(anneal_daily))
            prior_anneal = min(avg_anneal_daily * base_age * 365 * 0.3, cfg.max_strength_loss_pct * 0.5)
            anneal_cum = np.minimum(prior_anneal + np.cumsum(anneal_daily), cfg.max_strength_loss_pct)

            # Fatigue — day-by-day
            fatigue_daily = kernels.connector_fatigue_daily(
                cell_diurnal, cfg.delta_t_ref_c,
                cfg.cycle_fatigue_exponent, cfg.cycles_to_failure)
            avg_fatigue_daily = float(np.mean(fatigue_daily))
            prior_fatigue = avg_fatigue_daily * base_age * 365 * 0.5
            fatigue_cum = prior_fatigue + np.cumsum(fatigue_daily)

            combined = kernels.thermal_combined_capacity_loss(anneal_cum, fatigue_cum)

            g_out = g.copy()
            g_out["annealing_strength_loss_pct"] = np.round(anneal_cum, 2)
            g_out["fatigue_damage_index"] = np.round(fatigue_cum, 6)
            g_out["thermal_capacity_loss_frac"] = np.round(combined, 4)

            current_loss = float(combined[-1])
            daily_combined_rate = float(np.mean(np.diff(combined))) if len(combined) > 1 else 0.0
            annual_rate = max(daily_combined_rate * 365.0, 1e-6)

            rl = kernels.remaining_life_probabilistic(
                current_loss, annual_rate, hcfg.rate_cv,
                cfg.critical_threshold_frac, hcfg.n_samples)
            g_out["thermal_remaining_life_p50"] = rl["p50"]

            for horizon in hcfg.projection_years:
                prob = kernels.threshold_exceedance_probability(
                    current_loss, annual_rate, hcfg.rate_cv,
                    cfg.critical_threshold_frac, float(horizon), hcfg.n_samples)
                g_out[f"thermal_fail_prob_{horizon}y"] = round(prob, 3)

            damage_frac = min(current_loss / cfg.critical_threshold_frac, 1.0)
            age_frac = min(base_age / 40.0, 1.0)
            env_sev = float(np.clip(np.mean(cell_tmax) / 50.0, 0, 1))
            g_out["thermal_inspection_priority"] = round(
                kernels.inspection_priority(
                    damage_frac, 0.5, age_frac, env_sev,
                    **self.config.inspection.model_dump()), 3)
            rows.append(g_out)

        return pd.concat(rows, ignore_index=True)
