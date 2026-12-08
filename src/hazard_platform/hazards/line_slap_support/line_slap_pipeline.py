"""Line Slap Support Model pipeline orchestrator (Section 5H).

Consumes the precursor tables produced by Section 5G
(:mod:`hazard_platform.features.dynamic_release_support`) and produces the
full gold-layer output matching ``gold.grid_daily_line_slap_support``.

Processing order:

1. Refine the 5 precursor triggers (Sections 3–7)
2. Build / pass-through line slap baseline (Section 8)
3. Compute probability (Section 9)
4. Compute intensity (Section 9)
5. Temporal operators (Section 10)
6. Chronic functional (Section 13)
7. Climatology + anomaly + percentile rank (Section 11)
8. (Optional) spatial smoothing (Section 12)
9. Global normalization + final support index (Section 14)
10. Metadata stamping
"""

from __future__ import annotations

import logging
import uuid
from typing import Literal

import numpy as np
import pandas as pd

from hazard_platform.foundation.uncertainty.confidence import default_hazard_confidence
from hazard_platform.hazards.line_slap_support.config import LineSlapModelConfig
from hazard_platform.hazards.line_slap_support import (
    asymmetric_loading as asymmetric_loading_mod,
    dynamic_excitation as dynamic_excitation_mod,
    kernels,
    line_slap_baseline as line_slap_baseline_mod,
    line_slap_climatology as line_slap_climatology_mod,
    line_slap_support as line_slap_support_mod,
    rebound_opportunity as rebound_opportunity_mod,
    recent_release as recent_release_mod,
    release_transition as release_transition_mod,
)

logger = logging.getLogger(__name__)

_H3 = "h3_index_res9"
_DATE = "date"


class LineSlapSupportPipeline:
    """Orchestrates the Line Slap Support Model.

    Args:
        config: Model config (all thresholds, weights, windows).
    """

    def __init__(self, config: LineSlapModelConfig | None = None) -> None:
        self.config = config or LineSlapModelConfig()
        self.run_id = str(uuid.uuid4())

    # ── Main entrypoint ────────────────────────────────────────────────────
    def run(
        self,
        precursors: dict[str, pd.DataFrame],
        support_df: pd.DataFrame,
        source_forcing: Literal["historical", "forecast", "climatological"]
            = "historical",
    ) -> pd.DataFrame:
        """Run the full pipeline.

        Args:
            precursors: Dict of short-name → DataFrame produced by
                :class:`DynamicReleaseSupportPipeline` (5G). Must contain:
                ``recent_release_support``,
                ``release_transition_support``,
                ``asymmetric_loading_support``,
                ``dynamic_excitation_support``,
                ``rebound_opportunity_support``,
                ``line_slap_favorability_baseline_support``,
                ``ice_hazard``, ``snow_hazard``.
            support_df: Spatial lookup with ``h3_index_res9, grid_cell_id,
                h3_res7, h3_res8, centroid_lat, centroid_lon``.
            source_forcing: Label for provenance.

        Returns:
            DataFrame matching the gold ``grid_daily_line_slap_support`` schema.
        """
        logger.info("Starting line slap support pipeline (run_id=%s)",
                    self.run_id)
        cfg = self.config

        # ── 1. Refine triggers (Sections 3–7) ──────────────────────────────
        rr = recent_release_mod.refine_recent_release(
            precursors["recent_release_support"], cfg.trigger_refinement,
        )
        rt = release_transition_mod.refine_release_transition(
            precursors["release_transition_support"], cfg.trigger_refinement,
        )
        al = asymmetric_loading_mod.refine_asymmetric_loading(
            precursors["asymmetric_loading_support"], cfg.trigger_refinement,
        )
        de = dynamic_excitation_mod.refine_dynamic_excitation(
            precursors["dynamic_excitation_support"], cfg.trigger_refinement,
        )
        rb = rebound_opportunity_mod.refine_rebound_opportunity(
            precursors["rebound_opportunity_support"], cfg.trigger_refinement,
        )

        # ── 2. Baseline (Section 8) ───────────────────────────────────────
        baseline = line_slap_baseline_mod.compute_line_slap_baseline(
            precursor_baseline=precursors.get(
                "line_slap_favorability_baseline_support"),
            recent_release=rr, release_transition=rt,
            asymmetric_loading=al, dynamic_excitation=de,
            rebound_opportunity=rb, cfg=cfg.baseline,
        )

        # ── 3. Probability (Section 9) ────────────────────────────────────
        probability = line_slap_support_mod.compute_line_slap_probability(
            baseline, al, cfg.probability,
        )

        # ── 4. Intensity (Section 9) ──────────────────────────────────────
        intensity = line_slap_support_mod.compute_line_slap_intensity(
            probability, precursors["ice_hazard"], precursors["snow_hazard"],
            cfg.intensity,
        )

        # ── 5. Temporal features per cell (Section 10) ────────────────────
        temporal = self._compute_temporal_features(probability, intensity)

        # ── 6. Chronic functional per cell (Section 13) ───────────────────
        chronic = self._compute_chronic_functional(intensity)

        # ── 7. Climatology + anomaly (Section 11) ─────────────────────────
        anomaly = line_slap_climatology_mod.compute_climatology_and_anomaly(
            baseline, cfg.climatology,
        )

        # ── 8. Assemble + join ────────────────────────────────────────────
        result = self._assemble(
            precursors, support_df,
            rr, rt, al, de, rb,
            baseline, probability, intensity,
            temporal, chronic, anomaly,
        )

        # ── 9. Global normalization + final index (Section 14) ────────────
        result = self._apply_global_normalization_and_index(result)

        # ── 10. Metadata ──────────────────────────────────────────────────
        ts = pd.Timestamp.now()
        result["timestamp"] = pd.to_datetime(result[_DATE])
        result[_DATE] = result[_DATE].astype(str)
        result["forecast_issue_time"] = pd.NaT
        result["forecast_valid_time"] = pd.NaT
        result["forecast_horizon_hours"] = pd.NA
        result["source_forcing"] = source_forcing
        result["quality_flag"] = True
        result["model_version"] = cfg.model_version
        result["config_version"] = cfg.config_version
        result["run_id"] = self.run_id
        result["processing_timestamp"] = ts
        # Phase 4e: foundation-wired confidence score.
        coverage = (
            result["quality_flag"].fillna(False).astype(bool).to_numpy()
            if "quality_flag" in result.columns
            else np.ones(len(result), dtype=bool)
        )
        result["confidence_score"] = default_hazard_confidence(coverage)

        logger.info("Line slap pipeline complete: %d rows", len(result))
        return result

    # ── Helpers ────────────────────────────────────────────────────────────

    def _compute_temporal_features(
        self, probability: pd.DataFrame, intensity: pd.DataFrame,
    ) -> pd.DataFrame:
        """Rolling cumulative + exceedance features per cell."""
        merged = probability.merge(intensity, on=[_H3, _DATE])
        merged = merged.sort_values([_H3, _DATE]).reset_index(drop=True)
        cfg = self.config
        th = cfg.temporal.exceedance_threshold

        out_rows: list[pd.DataFrame] = []
        for cell, g in merged.groupby(_H3, sort=False):
            prob = g["line_slap_probability"].values.astype(np.float64)
            inten = g["line_slap_intensity"].values.astype(np.float64)

            cum_3 = kernels.cumulative_line_slap_opportunity(inten, 3)
            cum_7 = kernels.cumulative_line_slap_opportunity(inten, 7)
            cum_30 = kernels.cumulative_line_slap_opportunity(inten, 30)
            exc_7 = kernels.persistence_favorable(prob, 7, th)

            out_rows.append(pd.DataFrame({
                _H3: cell, _DATE: g[_DATE].values,
                "cumulative_line_slap_opportunity_3d":  np.round(cum_3, 6),
                "cumulative_line_slap_opportunity_7d":  np.round(cum_7, 6),
                "cumulative_line_slap_opportunity_30d": np.round(cum_30, 6),
                "line_slap_exceedance_count_7d":        np.round(exc_7, 0),
            }))
        return pd.concat(out_rows, ignore_index=True) if out_rows else pd.DataFrame()

    def _compute_chronic_functional(
        self, intensity: pd.DataFrame,
    ) -> pd.DataFrame:
        """Per-cell ``D_ls = cumsum(LS_int^κ)`` (Section 13)."""
        kappa = self.config.chronic.kappa
        merged = intensity.sort_values([_H3, _DATE]).reset_index(drop=True)
        rows: list[pd.DataFrame] = []
        for cell, g in merged.groupby(_H3, sort=False):
            inten = g["line_slap_intensity"].values.astype(np.float64)
            d = kernels.chronic_line_slap_functional(inten, kappa=kappa)
            rows.append(pd.DataFrame({
                _H3: cell, _DATE: g[_DATE].values,
                "chronic_line_slap_functional": np.round(d, 6),
            }))
        return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()

    def _assemble(
        self, precursors, support_df,
        rr, rt, al, de, rb,
        baseline, probability, intensity, temporal, chronic, anomaly,
    ) -> pd.DataFrame:
        """Join every component frame into the final gold shape."""
        # Antecedent state (pick a canonical column)
        def _pick(df, *cands):
            for c in cands:
                if c in df.columns:
                    return df[[_H3, _DATE, c]].rename(columns={c: "_value"})
            raise ValueError(
                "antecedent frame must contain one of: " + ", ".join(cands),
            )
        ice = _pick(precursors["ice_hazard"], "ice_hazard_index", "icing_baseline")
        ice = ice.rename(columns={"_value": "antecedent_ice_state"})
        snow = _pick(precursors["snow_hazard"], "snow_hazard_index", "snow_baseline")
        snow = snow.rename(columns={"_value": "antecedent_snow_state"})

        result = (
            baseline
            .merge(rr, on=[_H3, _DATE], how="left")
            .merge(rt, on=[_H3, _DATE], how="left")
            .merge(al, on=[_H3, _DATE], how="left")
            .merge(de, on=[_H3, _DATE], how="left")
            .merge(rb, on=[_H3, _DATE], how="left")
            .merge(probability, on=[_H3, _DATE], how="left")
            .merge(intensity, on=[_H3, _DATE], how="left")
            .merge(temporal, on=[_H3, _DATE], how="left")
            .merge(chronic, on=[_H3, _DATE], how="left")
            .merge(anomaly, on=[_H3, _DATE], how="left")
            .merge(ice, on=[_H3, _DATE], how="left")
            .merge(snow, on=[_H3, _DATE], how="left")
        )

        spatial_cols = ["grid_cell_id", "h3_res7", "h3_res8",
                        "centroid_lat", "centroid_lon"]
        support = support_df[[_H3] + [c for c in spatial_cols
                                       if c in support_df.columns]].drop_duplicates(
            subset=[_H3])
        result = result.merge(support, on=_H3, how="left")
        return result

    def _apply_global_normalization_and_index(
        self, result: pd.DataFrame,
    ) -> pd.DataFrame:
        """Normalize 5 components and compute final support index."""
        hi = self.config.hazard_index

        prob_n = kernels.min_max_normalize(
            result["line_slap_probability"].values.astype(np.float64))
        int_n = kernels.min_max_normalize(
            result["line_slap_intensity"].values.astype(np.float64))
        cum_n = kernels.min_max_normalize(
            result["cumulative_line_slap_opportunity_7d"].values.astype(np.float64))
        chronic_n = kernels.min_max_normalize(
            result["chronic_line_slap_functional"].values.astype(np.float64))
        anom_n = kernels.min_max_normalize(
            result["line_slap_anomaly"].values.astype(np.float64))

        index_vals = kernels.line_slap_hazard_index(
            prob_n, int_n, cum_n, chronic_n, anom_n,
            b1=hi.b1_probability, b2=hi.b2_intensity, b3=hi.b3_cumulative,
            b4=hi.b4_chronic, b5=hi.b5_anomaly,
            scale=hi.sigmoid_scale, center=hi.sigmoid_center,
        )
        clip = self.config.clipping
        result["line_slap_support_index"] = np.round(
            np.clip(index_vals, clip.index_min, clip.index_max), 6,
        )
        return result
