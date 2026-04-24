"""Forecast propagation modes for the Line Slap Support Model (Section 15).

- Historical: pass-through wrapper around the main pipeline.
- Short-term: initializes from latest analyzed antecedent ice+snow state and
  propagates forecast forcings through the pipeline.
- Medium-term: ensemble members → mean + ``P(H > h*)`` exceedance probs.
- Long-term / planning: climatological forcing → monthly/seasonal envelopes.
"""

from __future__ import annotations

import datetime
import logging
from typing import Literal

import numpy as np
import pandas as pd

from hazard_platform.features.line_slap_support.config import LineSlapModelConfig
from hazard_platform.features.line_slap_support.line_slap_pipeline import (
    LineSlapSupportPipeline,
)
from hazard_platform.features.line_slap_support import kernels

logger = logging.getLogger(__name__)

_H3 = "h3_index_res9"
_DATE = "date"


class LineSlapForecastPropagator:
    """Deterministic + probabilistic forecast propagation for line slap."""

    def __init__(self, config: LineSlapModelConfig | None = None) -> None:
        self.config = config or LineSlapModelConfig()

    # ── Historical ─────────────────────────────────────────────────────────
    def run_historical(
        self, precursors: dict[str, pd.DataFrame], support_df: pd.DataFrame,
    ) -> pd.DataFrame:
        """Pass-through historical run."""
        pipe = LineSlapSupportPipeline(self.config)
        return pipe.run(precursors, support_df, source_forcing="historical")

    # ── Short-term deterministic ───────────────────────────────────────────
    def run_short_term(
        self,
        precursors: dict[str, pd.DataFrame],
        support_df: pd.DataFrame,
        initial_ice: pd.DataFrame,
        initial_snow: pd.DataFrame,
        horizon_days: int = 7,
        issue_time: datetime.datetime | None = None,
    ) -> pd.DataFrame:
        """Short-term deterministic forecast.

        Propagates the antecedent ice + snow state via exponential decay
        (no fresh accretion assumed during the forecast window), then runs
        the pipeline as normal.
        """
        issue = issue_time or datetime.datetime.utcnow()
        pipe = LineSlapSupportPipeline(self.config)

        precursors = self._apply_state_propagation(
            precursors, initial_ice, initial_snow, horizon_days,
        )

        out = pipe.run(precursors, support_df, source_forcing="forecast")
        out["forecast_issue_time"] = pd.Timestamp(issue)
        out["forecast_valid_time"] = pd.to_datetime(out[_DATE])
        out["forecast_horizon_hours"] = (
            (out["forecast_valid_time"] - out["forecast_issue_time"])
            .dt.total_seconds() // 3600
        ).astype("Int64")
        return out

    # ── Medium-term / ensemble ─────────────────────────────────────────────
    def run_medium_term(
        self,
        member_precursors: list[dict[str, pd.DataFrame]],
        support_df: pd.DataFrame,
        issue_time: datetime.datetime | None = None,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Run an ensemble and return (mean_df, exceedance_df)."""
        if not member_precursors:
            raise ValueError("At least one member's precursors required")
        issue = issue_time or datetime.datetime.utcnow()
        pipe = LineSlapSupportPipeline(self.config)

        member_results: list[pd.DataFrame] = []
        for m, prec in enumerate(member_precursors):
            out = pipe.run(prec, support_df, source_forcing="forecast")
            out["forecast_issue_time"] = pd.Timestamp(issue)
            out["forecast_valid_time"] = pd.to_datetime(out[_DATE])
            out["forecast_horizon_hours"] = (
                (out["forecast_valid_time"] - out["forecast_issue_time"])
                .dt.total_seconds() // 3600
            ).astype("Int64")
            out["_member"] = m
            member_results.append(out)
        combined = pd.concat(member_results, ignore_index=True)

        # Ensemble mean
        mean_df = (
            combined.groupby([_H3, _DATE], as_index=False)["line_slap_support_index"]
            .mean()
            .rename(columns={
                "line_slap_support_index": "line_slap_support_index_mean",
            })
        )

        # Exceedance probabilities
        rows = []
        thresholds = self.config.forecast.ensemble_exceedance_thresholds
        for (cell, date_val), g in combined.groupby([_H3, _DATE], sort=False):
            vals = g["line_slap_support_index"].values.astype(np.float64)
            for th in thresholds:
                rows.append({
                    _H3: cell, _DATE: date_val,
                    "threshold": th,
                    "exceedance_probability":
                        kernels.ensemble_exceedance_probability(vals, th),
                })
        exceedance_df = pd.DataFrame(rows)
        return mean_df, exceedance_df

    # ── Long-term / planning ───────────────────────────────────────────────
    def run_long_term(
        self,
        climatological_precursors: dict[str, pd.DataFrame],
        support_df: pd.DataFrame,
        aggregation: Literal["monthly", "seasonal"] = "monthly",
    ) -> pd.DataFrame:
        """Produce monthly/seasonal envelopes from climatological forcing."""
        pipe = LineSlapSupportPipeline(self.config)
        out = pipe.run(climatological_precursors, support_df,
                       source_forcing="climatological")
        out[_DATE] = pd.to_datetime(out[_DATE])

        if aggregation == "monthly":
            out["_period"] = out[_DATE].dt.month.astype(str).str.zfill(2)
            period_type = "monthly"
        elif aggregation == "seasonal":
            mapping = {
                12: "winter", 1: "winter", 2: "winter",
                3: "spring", 4: "spring", 5: "spring",
                6: "summer", 7: "summer", 8: "summer",
                9: "fall", 10: "fall", 11: "fall",
            }
            out["_period"] = out[_DATE].dt.month.map(mapping)
            period_type = "seasonal"
        else:
            raise ValueError(f"Unknown aggregation: {aggregation}")

        envelope = (
            out.groupby([_H3, "_period"], as_index=False)
            .agg(
                mean_index=("line_slap_support_index", "mean"),
                p90_index=("line_slap_support_index",
                            lambda s: float(np.nanpercentile(s, 90)) if len(s) else np.nan),
                p99_index=("line_slap_support_index",
                            lambda s: float(np.nanpercentile(s, 99)) if len(s) else np.nan),
            )
            .rename(columns={"_period": "period_value"})
        )
        envelope["period_type"] = period_type
        return envelope

    # ── Internal helpers ───────────────────────────────────────────────────
    def _apply_state_propagation(
        self,
        precursors: dict[str, pd.DataFrame],
        initial_ice: pd.DataFrame,
        initial_snow: pd.DataFrame,
        horizon_days: int,
    ) -> dict[str, pd.DataFrame]:
        """Replace antecedent ice/snow with decayed profiles from initial state."""
        decay = self.config.forecast.load_decay_per_day

        def _propagate(table: pd.DataFrame, init: pd.DataFrame,
                        value_col: str) -> pd.DataFrame:
            tbl = table.copy().sort_values([_H3, _DATE])
            new_rows: list[pd.DataFrame] = []
            for cell, g in tbl.groupby(_H3, sort=False):
                if (init[_H3] == cell).any():
                    init_val = float(init.loc[init[_H3] == cell, value_col].iloc[0])
                else:
                    init_val = 0.0
                n = min(len(g), horizon_days) if horizon_days > 0 else len(g)
                propagated = kernels.propagate_antecedent_load(init_val, n, decay)
                g_out = g.iloc[:n].copy()
                g_out[value_col] = np.round(propagated, 4)
                new_rows.append(g_out)
            return pd.concat(new_rows, ignore_index=True) if new_rows else tbl

        out = dict(precursors)

        # Ice
        ice_tbl = precursors["ice_hazard"]
        ice_col = ("ice_hazard_index" if "ice_hazard_index" in ice_tbl.columns
                   else "icing_baseline")
        init_ice_col = ("ice_hazard_index" if "ice_hazard_index" in initial_ice.columns
                         else "icing_baseline")
        out["ice_hazard"] = _propagate(
            ice_tbl, initial_ice.rename(columns={init_ice_col: ice_col}), ice_col,
        )

        # Snow
        snow_tbl = precursors["snow_hazard"]
        snow_col = ("snow_hazard_index" if "snow_hazard_index" in snow_tbl.columns
                    else "snow_baseline")
        init_snow_col = ("snow_hazard_index" if "snow_hazard_index" in initial_snow.columns
                          else "snow_baseline")
        out["snow_hazard"] = _propagate(
            snow_tbl, initial_snow.rename(columns={init_snow_col: snow_col}),
            snow_col,
        )

        return out
