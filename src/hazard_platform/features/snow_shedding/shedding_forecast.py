"""Forecast propagation modes for the Snow Shedding Support Model (Section 15).

Provides four modes:

1. **Historical** — pass-through wrapper around the main pipeline.
2. **Short-term** — initializes from analyzed antecedent load and propagates
   deterministic forecast forcings (T, R, H, V) through the pipeline.
3. **Medium-term** — same as short-term but supports ensemble members and
   returns exceedance probabilities ``P(H > h*)``.
4. **Long-term / planning** — drives the pipeline from climatological or
   scenario forcing and produces monthly/seasonal envelopes.
"""

from __future__ import annotations

import datetime
import logging
from typing import Literal

import numpy as np
import pandas as pd

from hazard_platform.features.snow_shedding.config import SnowSheddingModelConfig
from hazard_platform.features.snow_shedding.shedding_pipeline import (
    SnowSheddingSupportPipeline,
)
from hazard_platform.features.snow_shedding import kernels

logger = logging.getLogger(__name__)

_H3 = "h3_index_res9"
_DATE = "date"


class SnowSheddingForecastPropagator:
    """Deterministic + probabilistic forecast propagation.

    Args:
        config: Snow shedding model config.
    """

    def __init__(self, config: SnowSheddingModelConfig | None = None) -> None:
        self.config = config or SnowSheddingModelConfig()

    # ── Historical ─────────────────────────────────────────────────────────
    def run_historical(
        self, precursors: dict[str, pd.DataFrame], support_df: pd.DataFrame,
    ) -> pd.DataFrame:
        """Run the historical pipeline (pass-through)."""
        pipe = SnowSheddingSupportPipeline(self.config)
        out = pipe.run(precursors, support_df, source_forcing="historical")
        return out

    # ── Short-term deterministic ───────────────────────────────────────────
    def run_short_term(
        self,
        precursors: dict[str, pd.DataFrame],
        support_df: pd.DataFrame,
        initial_load: pd.DataFrame,
        horizon_days: int = 7,
        issue_time: datetime.datetime | None = None,
    ) -> pd.DataFrame:
        """Run a short-term deterministic forecast.

        Args:
            precursors: Precursor tables — treated as forecast-derived when
                ``source_forcing`` is set to ``forecast`` downstream. Callers
                are expected to supply forecast-aligned versions of the
                precursor tables.
            support_df: Spatial support.
            initial_load: DataFrame with ``h3_index_res9, antecedent_snow_load_kg_m2``
                representing the latest analyzed state at issue time.
            horizon_days: Number of forecast days to propagate.
            issue_time: Forecast issue time (defaults to now).

        Returns:
            Pipeline output with forecast_issue_time / forecast_valid_time /
            forecast_horizon_hours filled in and source_forcing='forecast'.
        """
        issue = issue_time or datetime.datetime.utcnow()
        pipe = SnowSheddingSupportPipeline(self.config)

        # Propagate antecedent load via exponential decay unless the caller
        # has already supplied a forecast-aligned load table.
        precursors = self._apply_load_propagation(
            precursors, initial_load, horizon_days,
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
        """Run an ensemble and return (deterministic_mean, exceedance_probs).

        Args:
            member_precursors: List of precursor-dicts, one per member.
            support_df: Spatial support.
            issue_time: Forecast issue time.

        Returns:
            Tuple ``(mean_df, exceedance_df)``:

            * ``mean_df`` is the ensemble mean of ``snow_shedding_support_index``
              along with all the metadata columns of the first member.
            * ``exceedance_df`` has columns ``h3_index_res9, date, threshold,
              exceedance_probability`` for each threshold in
              ``config.forecast.ensemble_exceedance_thresholds``.
        """
        if not member_precursors:
            raise ValueError("At least one member's precursors required")

        issue = issue_time or datetime.datetime.utcnow()
        pipe = SnowSheddingSupportPipeline(self.config)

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

        # Ensemble mean of the final support index
        mean_df = (
            combined.groupby([_H3, _DATE], as_index=False)["snow_shedding_support_index"]
            .mean()
            .rename(columns={
                "snow_shedding_support_index": "snow_shedding_support_index_mean",
            })
        )

        # Exceedance probabilities per threshold
        rows = []
        thresholds = self.config.forecast.ensemble_exceedance_thresholds
        for (cell, date_val), g in combined.groupby([_H3, _DATE], sort=False):
            vals = g["snow_shedding_support_index"].values.astype(np.float64)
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
        """Run the planning mode and produce monthly/seasonal envelopes.

        Args:
            climatological_precursors: Precursor tables built from climatological
                / scenario forcing.
            support_df: Spatial support.
            aggregation: ``"monthly"`` or ``"seasonal"``.

        Returns:
            DataFrame with per-cell per-period envelope statistics
            (mean + p90 + p99 of the support index).
        """
        pipe = SnowSheddingSupportPipeline(self.config)
        out = pipe.run(climatological_precursors, support_df,
                       source_forcing="climatological")
        out[_DATE] = pd.to_datetime(out[_DATE])

        if aggregation == "monthly":
            out["_period"] = out[_DATE].dt.month.astype(str).str.zfill(2)
            period_type = "monthly"
        elif aggregation == "seasonal":
            month_to_season = {
                12: "winter", 1: "winter", 2: "winter",
                3: "spring", 4: "spring", 5: "spring",
                6: "summer", 7: "summer", 8: "summer",
                9: "fall", 10: "fall", 11: "fall",
            }
            out["_period"] = out[_DATE].dt.month.map(month_to_season)
            period_type = "seasonal"
        else:
            raise ValueError(f"Unknown aggregation: {aggregation}")

        envelope = (
            out.groupby([_H3, "_period"], as_index=False)
            .agg(
                mean_index=("snow_shedding_support_index", "mean"),
                p90_index=("snow_shedding_support_index",
                            lambda s: float(np.nanpercentile(s, 90)) if len(s) else np.nan),
                p99_index=("snow_shedding_support_index",
                            lambda s: float(np.nanpercentile(s, 99)) if len(s) else np.nan),
            )
            .rename(columns={"_period": "period_value"})
        )
        envelope["period_type"] = period_type
        return envelope

    # ── Internal helpers ───────────────────────────────────────────────────
    def _apply_load_propagation(
        self,
        precursors: dict[str, pd.DataFrame],
        initial_load: pd.DataFrame,
        horizon_days: int,
    ) -> dict[str, pd.DataFrame]:
        """Replace antecedent load with a propagated version from initial state.

        Only used when the caller does not supply a forecast-aligned load table.
        Produces an exponential-decay load profile per cell.
        """
        decay = self.config.forecast.load_decay_per_day

        current_load_table = precursors["antecedent_snow_load_support"].copy()
        # Sort by cell+date for deterministic grouping
        current_load_table = current_load_table.sort_values([_H3, _DATE])

        new_rows: list[pd.DataFrame] = []
        for cell, g in current_load_table.groupby(_H3, sort=False):
            init = float(
                initial_load.loc[initial_load[_H3] == cell,
                                 "antecedent_snow_load_kg_m2"].iloc[0]
            ) if (initial_load[_H3] == cell).any() else 0.0
            n = min(len(g), horizon_days) if horizon_days > 0 else len(g)
            propagated = kernels.propagate_antecedent_load(init, n, decay)

            g_out = g.iloc[:n].copy()
            g_out["antecedent_snow_load_kg_m2"] = np.round(propagated, 2)
            new_rows.append(g_out)

        out_precursors = dict(precursors)
        out_precursors["antecedent_snow_load_support"] = pd.concat(
            new_rows, ignore_index=True) if new_rows else current_load_table
        return out_precursors
