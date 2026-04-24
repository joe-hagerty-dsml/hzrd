"""Climatology / percentile / threshold / baseline builders for Section 5G."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from hazard_platform.features.dynamic_release_support.config import (
    DynamicReleaseClimatologyConfig,
)

logger = logging.getLogger(__name__)

_H3 = "h3_index_res9"
_DATE = "date"


class DynamicReleaseClimatologyBuilder:
    """Builder for climatology / percentiles / thresholds / event baselines."""

    def __init__(self, config: DynamicReleaseClimatologyConfig) -> None:
        self.config = config

    # ── Climatology ────────────────────────────────────────────────────────
    def build_climatology(
        self,
        baseline: pd.DataFrame,
        recent_release: pd.DataFrame,
        release_transition: pd.DataFrame,
        asymmetric_loading: pd.DataFrame,
        dynamic_excitation: pd.DataFrame,
        rebound_opportunity: pd.DataFrame,
    ) -> pd.DataFrame:
        """Monthly means for all five supports + the baseline."""
        merged = (
            baseline.merge(recent_release, on=[_H3, _DATE])
            .merge(release_transition, on=[_H3, _DATE])
            .merge(asymmetric_loading, on=[_H3, _DATE])
            .merge(dynamic_excitation, on=[_H3, _DATE])
            .merge(rebound_opportunity, on=[_H3, _DATE])
        )
        merged["_month"] = pd.to_datetime(merged[_DATE]).dt.month
        rows = []
        for (cell, month), g in merged.groupby([_H3, "_month"], sort=False):
            rows.append({
                _H3: cell, "period_type": "monthly",
                "period_value": f"{month:02d}",
                "mean_line_slap_baseline":
                    round(float(g["line_slap_favorability_baseline"].mean()), 4),
                "mean_recent_release":
                    round(float(g["recent_release_support"].mean()), 4),
                "mean_release_transition":
                    round(float(g["release_transition_support"].mean()), 4),
                "mean_asymmetric_loading":
                    round(float(g["asymmetric_loading_support"].mean()), 4),
                "mean_dynamic_excitation":
                    round(float(g["dynamic_excitation_support"].mean()), 4),
                "mean_rebound_opportunity":
                    round(float(g["rebound_opportunity_support"].mean()), 4),
            })
        return pd.DataFrame(rows)

    # ── Percentiles ────────────────────────────────────────────────────────
    def build_percentiles(self, baseline: pd.DataFrame) -> pd.DataFrame:
        """Monthly empirical percentiles of the line-slap baseline."""
        df = baseline.copy()
        df["_month"] = pd.to_datetime(df[_DATE]).dt.month
        rows = []
        for (cell, month), g in df.groupby([_H3, "_month"], sort=False):
            vals = g["line_slap_favorability_baseline"].dropna()
            if len(vals) == 0:
                continue
            row = {_H3: cell, "period_type": "monthly",
                   "period_value": f"{month:02d}"}
            for p in self.config.percentiles:
                row[f"p{p}_line_slap_baseline"] = round(
                    float(np.percentile(vals, p)), 4)
            rows.append(row)
        return pd.DataFrame(rows)

    # ── Thresholds (static) ────────────────────────────────────────────────
    def build_thresholds(self) -> pd.DataFrame:
        """Exposure regime thresholds matching the spec's naming."""
        rows = [
            ("low",      0.15, 0.15, 0.15, 0.15, 0.15),
            ("moderate", 0.35, 0.35, 0.30, 0.35, 0.30),
            ("high",     0.60, 0.60, 0.55, 0.60, 0.55),
            ("severe",   0.80, 0.80, 0.80, 0.80, 0.80),
        ]
        return pd.DataFrame([
            {"exposure_regime": r,
             "recent_release_threshold": rr,
             "release_transition_threshold": rt,
             "asymmetric_loading_threshold": al,
             "dynamic_excitation_threshold": de,
             "line_slap_baseline_threshold": b}
            for (r, rr, rt, al, de, b) in rows
        ])

    # ── Release transition event baseline ─────────────────────────────────
    def build_transition_event_baseline(
        self,
        release_transition: pd.DataFrame,
        recent_release: pd.DataFrame,
        dynamic_excitation: pd.DataFrame,
        threshold: float = 0.5,
    ) -> pd.DataFrame:
        """Monthly mean day-count where each support exceeds ``threshold``."""
        df = (
            release_transition.merge(recent_release, on=[_H3, _DATE])
            .merge(dynamic_excitation, on=[_H3, _DATE])
        )
        df["_month"] = pd.to_datetime(df[_DATE]).dt.month
        df["_rt_hit"] = (df["release_transition_support"] > threshold).astype(float)
        df["_rr_hit"] = (df["recent_release_support"] > threshold).astype(float)
        df["_de_hit"] = (df["dynamic_excitation_support"] > threshold).astype(float)
        rows = []
        for (cell, month), g in df.groupby([_H3, "_month"], sort=False):
            rows.append({
                _H3: cell, "period_type": "monthly",
                "period_value": f"{month:02d}",
                "mean_release_transition_days":
                    round(float(g["_rt_hit"].mean()), 4),
                "mean_recent_release_days":
                    round(float(g["_rr_hit"].mean()), 4),
                "mean_dynamic_excitation_days":
                    round(float(g["_de_hit"].mean()), 4),
            })
        return pd.DataFrame(rows)
