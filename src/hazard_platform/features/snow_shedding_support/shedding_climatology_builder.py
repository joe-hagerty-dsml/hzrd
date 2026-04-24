"""Climatology builders for shedding support.

Produces monthly and seasonal climatologies, empirical percentiles, and a
static threshold table used for downstream normalization / regime tagging.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from hazard_platform.features.snow_shedding_support.config import (
    SheddingClimatologyConfig,
)

logger = logging.getLogger(__name__)

_H3 = "h3_index_res9"
_DATE = "date"


class SheddingClimatologyBuilder:
    """Builds shedding climatology / percentile / threshold tables.

    Args:
        config: Climatology config with percentiles and seasons.
    """

    def __init__(self, config: SheddingClimatologyConfig) -> None:
        self.config = config

    # ── Main climatology ───────────────────────────────────────────────────
    def build_shedding_climatology(
        self,
        baseline: pd.DataFrame,
        temperature_trigger: pd.DataFrame,
        radiation_trigger: pd.DataFrame,
        wind_trigger: pd.DataFrame,
        load_instability: pd.DataFrame,
        retention_loss: pd.DataFrame,
    ) -> pd.DataFrame:
        """Build monthly means for all shedding support quantities.

        Returns:
            DataFrame with ``h3_index_res9, period_type, period_value,
            mean_shedding_baseline, mean_temperature_trigger,
            mean_radiation_trigger, mean_wind_trigger,
            mean_load_instability, mean_retention_loss``.
        """
        merged = (
            baseline.merge(temperature_trigger, on=[_H3, _DATE])
            .merge(radiation_trigger, on=[_H3, _DATE])
            .merge(wind_trigger, on=[_H3, _DATE])
            .merge(load_instability, on=[_H3, _DATE])
            .merge(retention_loss, on=[_H3, _DATE])
        )
        merged["_month"] = pd.to_datetime(merged[_DATE]).dt.month

        recs = []
        for (cell, month), g in merged.groupby([_H3, "_month"]):
            recs.append({
                _H3: cell, "period_type": "monthly",
                "period_value": f"{month:02d}",
                "mean_shedding_baseline": round(float(g["shedding_favorability_baseline"].mean()), 4),
                "mean_temperature_trigger": round(float(g["temperature_trigger_support"].mean()), 4),
                "mean_radiation_trigger": round(float(g["radiation_trigger_support"].mean()), 4),
                "mean_wind_trigger": round(float(g["wind_trigger_support"].mean()), 4),
                "mean_load_instability": round(float(g["load_instability_support"].mean()), 4),
                "mean_retention_loss": round(float(g["retention_loss_support"].mean()), 4),
            })
        return pd.DataFrame(recs)

    # ── Percentiles ────────────────────────────────────────────────────────
    def build_shedding_percentiles(self, baseline: pd.DataFrame) -> pd.DataFrame:
        """Compute empirical percentiles of the shedding baseline by month."""
        df = baseline.copy()
        df["_month"] = pd.to_datetime(df[_DATE]).dt.month
        recs = []
        for (cell, month), g in df.groupby([_H3, "_month"]):
            vals = g["shedding_favorability_baseline"].dropna()
            if len(vals) == 0:
                continue
            row = {_H3: cell, "period_type": "monthly",
                   "period_value": f"{month:02d}"}
            for p in self.config.percentiles:
                row[f"p{p}_shedding_baseline"] = round(float(np.percentile(vals, p)), 4)
            recs.append(row)
        return pd.DataFrame(recs)

    # ── Threshold table (static) ───────────────────────────────────────────
    def build_shedding_threshold_support(self) -> pd.DataFrame:
        """Static threshold table for regime tagging.

        Regimes: ``low``, ``moderate``, ``high``, ``severe``.
        """
        rows = [
            ("low",      0.15, 0.15, 0.15, 0.15),
            ("moderate", 0.35, 0.30, 0.35, 0.30),
            ("high",     0.60, 0.55, 0.60, 0.55),
            ("severe",   0.80, 0.80, 0.80, 0.80),
        ]
        return pd.DataFrame([
            {"exposure_regime": r,
             "temperature_trigger_threshold": t,
             "radiation_trigger_threshold": rd,
             "wind_trigger_threshold": w,
             "shedding_baseline_threshold": b}
            for (r, t, rd, w, b) in rows
        ])

    # ── Transition event baseline ─────────────────────────────────────────
    def build_transition_event_baseline(
        self,
        transition: pd.DataFrame,
        above_freezing: pd.DataFrame,
        freezing_exit: pd.DataFrame,
    ) -> pd.DataFrame:
        """Monthly baseline counts of rapid-warming, above-freezing, and exit events.

        The output is a climatology-style table suitable for anomaly
        detection by the downstream support model.
        """
        df = (
            transition[[_H3, _DATE, "rapid_warming_flag"]].merge(
                above_freezing[[_H3, _DATE, "above_freezing_flag"]],
                on=[_H3, _DATE],
            ).merge(
                freezing_exit[[_H3, _DATE, "exited_wet_snow_band"]],
                on=[_H3, _DATE],
            )
        )
        df["_month"] = pd.to_datetime(df[_DATE]).dt.month
        recs = []
        for (cell, month), g in df.groupby([_H3, "_month"]):
            recs.append({
                _H3: cell, "period_type": "monthly",
                "period_value": f"{month:02d}",
                "mean_rapid_warming_days": round(float(g["rapid_warming_flag"].mean()), 4),
                "mean_above_freezing_days": round(float(g["above_freezing_flag"].mean()), 4),
                "mean_exit_events": round(float(g["exited_wet_snow_band"].mean()), 4),
            })
        return pd.DataFrame(recs)
