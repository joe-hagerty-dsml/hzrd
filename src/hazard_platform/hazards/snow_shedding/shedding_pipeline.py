"""Snow Shedding Support Model pipeline orchestrator.

Consumes the precursor tables produced by
:mod:`hazard_platform.features.snow_shedding_support` and produces the
full gold-layer output matching
``gold.grid_daily_snow_shedding_support``.

Processing order (per Section 5F):

1. Refine the 5 precursor triggers
2. Build / pass-through shedding baseline (Shed_base)
3. Compute shedding probability (Shed_prob, Section 9)
4. Compute shedding intensity (Shed_int, Section 9)
5. Temporal operators (Section 10)
6. Chronic release functional (Section 13)
7. Climatology + anomaly + percentile rank (Section 11)
8. (Optional) Spatial smoothing (Section 12)
9. Global normalization across all cell-days
10. Final support index (Section 14)
11. Metadata stamping
"""

from __future__ import annotations

import logging
import uuid
from typing import Literal

import numpy as np
import pandas as pd

from hazard_platform.foundation.numerics import kernels as _numerics
from hazard_platform.foundation.uncertainty.confidence import default_hazard_confidence
from hazard_platform.hazards.snow_shedding.config import SnowSheddingModelConfig
from hazard_platform.hazards.snow_shedding import (
    kernels,
    load_instability as load_instability_mod,
    radiation_trigger as radiation_trigger_mod,
    retention_loss as retention_loss_mod,
    shedding_baseline as shedding_baseline_mod,
    shedding_climatology as shedding_climatology_mod,
    shedding_support as shedding_support_mod,
    temperature_trigger as temperature_trigger_mod,
    wind_trigger as wind_trigger_mod,
)

logger = logging.getLogger(__name__)

#: The cumulative window the INDEX weighs. The pipeline emits 3-, 7- and
#: 30-day totals; only the 7-day one enters the composite, and its own
#: ceiling is its length.
_CUMULATIVE_INDEX_WINDOW_DAYS = 7

_H3 = "h3_index_res9"
_DATE = "date"


class SnowSheddingSupportPipeline:
    """Orchestrates the Snow Shedding Support Model.

    Args:
        config: Model config (all thresholds, weights, windows).

    Typical usage:
        >>> pipe = SnowSheddingSupportPipeline(cfg)
        >>> gold = pipe.run(precursors, support_df)
    """

    def __init__(self, config: SnowSheddingModelConfig | None = None) -> None:
        self.config = config or SnowSheddingModelConfig()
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
                :class:`SheddingSupportPipeline` in 5E. Must contain:
                ``shedding_temperature_trigger_support``,
                ``shedding_radiation_trigger_support``,
                ``shedding_wind_trigger_support``,
                ``load_instability_support``,
                ``retention_loss_support``,
                ``shedding_favorability_baseline_support``,
                ``radial_snow_baseline_support``,
                ``antecedent_snow_load_support``.
            support_df: Spatial lookup with ``h3_index_res9, grid_cell_id,
                h3_res7, h3_res8, centroid_lat, centroid_lon``.
            source_forcing: Label for provenance.

        Returns:
            DataFrame matching the gold ``grid_daily_snow_shedding_support``
            schema.
        """
        logger.info("Starting snow shedding support pipeline (run_id=%s)",
                    self.run_id)
        cfg = self.config

        # ── 1. Refine triggers (Sections 3–7) ──────────────────────────────
        t_trig = temperature_trigger_mod.refine_temperature_trigger(
            precursors["shedding_temperature_trigger_support"],
            cfg.trigger_refinement,
        )
        r_trig = radiation_trigger_mod.refine_radiation_trigger(
            precursors["shedding_radiation_trigger_support"],
            cfg.trigger_refinement,
        )
        v_trig = wind_trigger_mod.refine_wind_trigger(
            precursors["shedding_wind_trigger_support"],
            cfg.trigger_refinement,
        )
        l_inst = load_instability_mod.refine_load_instability(
            precursors["load_instability_support"], cfg.trigger_refinement,
        )
        ret_loss = retention_loss_mod.refine_retention_loss(
            precursors["retention_loss_support"], cfg.trigger_refinement,
        )

        # ── 2. Baseline (Section 8) ───────────────────────────────────────
        baseline = shedding_baseline_mod.compute_shedding_baseline(
            precursor_baseline=precursors.get(
                "shedding_favorability_baseline_support"),
            temperature_trigger=t_trig,
            radiation_trigger=r_trig,
            wind_trigger=v_trig,
            load_instability=l_inst,
            retention_loss=ret_loss,
            cfg=cfg.baseline,
        )

        # ── 3. Probability (Section 9) ────────────────────────────────────
        probability = shedding_support_mod.compute_shedding_probability(
            baseline,
            precursors["antecedent_snow_load_support"],
            cfg.probability,
        )

        # ── 4. Intensity (Section 9) ──────────────────────────────────────
        intensity = shedding_support_mod.compute_shedding_intensity(
            probability,
            precursors["antecedent_snow_load_support"],
            cfg.intensity,
        )

        # ── 5. Temporal features per cell (Section 10) ────────────────────
        temporal = self._compute_temporal_features(probability, intensity)

        # ── 6. Chronic functional per cell (Section 13) ───────────────────
        chronic = self._compute_chronic_functional(intensity)

        # ── 7. Climatology + anomaly (Section 11) ─────────────────────────
        anomaly = shedding_climatology_mod.compute_climatology_and_anomaly(
            baseline, cfg.climatology,
        )

        # ── 8. Assemble core frame and join everything (Section 12 optional) ──
        result = self._assemble(
            precursors, support_df,
            t_trig, r_trig, v_trig, l_inst, ret_loss,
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

        logger.info("Shedding pipeline complete: %d rows", len(result))
        return result

    # ── Helpers ────────────────────────────────────────────────────────────

    def _compute_temporal_features(
        self, probability: pd.DataFrame, intensity: pd.DataFrame,
    ) -> pd.DataFrame:
        """Compute rolling cumulative + exceedance features per cell."""
        merged = probability.merge(intensity, on=[_H3, _DATE])
        merged = merged.sort_values([_H3, _DATE]).reset_index(drop=True)

        out_rows: list[pd.DataFrame] = []
        cfg = self.config
        th = cfg.temporal.exceedance_threshold
        for cell, g in merged.groupby(_H3, sort=False):
            prob = g["shedding_probability"].values.astype(np.float64)
            inten = g["shedding_intensity"].values.astype(np.float64)

            cum_3 = kernels.cumulative_shedding_opportunity(inten, 3)
            cum_7 = kernels.cumulative_shedding_opportunity(inten, 7)
            cum_30 = kernels.cumulative_shedding_opportunity(inten, 30)
            exc_7 = kernels.persistence_favorable(prob, 7, th)

            out_rows.append(pd.DataFrame({
                _H3: cell, _DATE: g[_DATE].values,
                "cumulative_shedding_opportunity_3d":  np.round(cum_3, 6),
                "cumulative_shedding_opportunity_7d":  np.round(cum_7, 6),
                "cumulative_shedding_opportunity_30d": np.round(cum_30, 6),
                "shedding_exceedance_count_7d":        np.round(exc_7, 0),
            }))
        return pd.concat(out_rows, ignore_index=True) if out_rows else pd.DataFrame()

    def _compute_chronic_functional(
        self, intensity: pd.DataFrame,
    ) -> pd.DataFrame:
        """Per-cell ``D_shed(x,t) = cumsum(Shed_int^κ)`` (Section 13)."""
        kappa = self.config.chronic.kappa
        merged = intensity.sort_values([_H3, _DATE]).reset_index(drop=True)
        rows: list[pd.DataFrame] = []
        for cell, g in merged.groupby(_H3, sort=False):
            inten = g["shedding_intensity"].values.astype(np.float64)
            d = kernels.chronic_shedding_functional(inten, kappa=kappa)
            rows.append(pd.DataFrame({
                _H3: cell, _DATE: g[_DATE].values,
                "chronic_shedding_functional": np.round(d, 6),
            }))
        return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()

    def _assemble(
        self,
        precursors: dict[str, pd.DataFrame], support_df: pd.DataFrame,
        t_trig, r_trig, v_trig, l_inst, ret_loss,
        baseline, probability, intensity, temporal, chronic, anomaly,
    ) -> pd.DataFrame:
        """Join every component frame into the final gold shape."""
        # Antecedent inputs
        radial = precursors["radial_snow_baseline_support"][
            [_H3, _DATE, "radial_snow_baseline"]].rename(
            columns={"radial_snow_baseline": "antecedent_radial_snow"})
        load = precursors["antecedent_snow_load_support"][
            [_H3, _DATE, "antecedent_snow_load_kg_m2"]].rename(
            columns={"antecedent_snow_load_kg_m2": "antecedent_snow_load"})

        result = (
            baseline
            .merge(t_trig, on=[_H3, _DATE], how="left")
            .merge(r_trig, on=[_H3, _DATE], how="left")
            .merge(v_trig, on=[_H3, _DATE], how="left")
            .merge(l_inst, on=[_H3, _DATE], how="left")
            .merge(ret_loss, on=[_H3, _DATE], how="left")
            .merge(probability, on=[_H3, _DATE], how="left")
            .merge(intensity, on=[_H3, _DATE], how="left")
            .merge(temporal, on=[_H3, _DATE], how="left")
            .merge(chronic, on=[_H3, _DATE], how="left")
            .merge(anomaly, on=[_H3, _DATE], how="left")
            .merge(radial, on=[_H3, _DATE], how="left")
            .merge(load, on=[_H3, _DATE], how="left")
        )

        # Spatial metadata from the support table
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

        # FIXED REFERENCES, replacing min-max against the run's own
        # extremes. Min-max made this index a statement about whichever
        # cells and days happened to be in the call: two regimes scored in
        # separate runs each had their own narrow spread stretched across
        # [0, 1] and could not be compared at all. Measured for frost
        # heave, wet-dry and galloping, that artefact alone turned six
        # holding orderings into failures. Corrected for wind, ice, snow
        # and soil by dcb7f9c and for those three by eec7f5b; this hazard
        # never received it.
        #
        # Probability and intensity need no reference: both are already
        # unit-interval quantities by construction - a probability, and
        # that probability times a normalised load - so dividing by 1.0 is
        # the honest identity rather than a chosen scale.
        prob_n = result["shedding_probability"].to_numpy(dtype=np.float64)
        int_n = result["shedding_intensity"].to_numpy(dtype=np.float64)
        # A k-day rolling SUM of a [0, 1] intensity cannot exceed k, so the
        # window length is the quantity's own ceiling rather than a choice -
        # the same reference frost heave uses for its 30-day cycle count.
        cum_n = _numerics.normalize_to_reference(
            result["cumulative_shedding_opportunity_7d"].to_numpy(
                dtype=np.float64,
            ),
            float(_CUMULATIVE_INDEX_WINDOW_DAYS),
            label="snow_shedding cumulative_shedding_opportunity_7d",
        )
        # Both carry weight 0.0 and are left unnormalised: see
        # ``config.HazardIndexConfig``. The chronic functional is an
        # unbounded running cumsum with no fixed reference to divide by,
        # and the anomaly is identically zero on this forcing.
        chronic_n = result["chronic_shedding_functional"].to_numpy(
            dtype=np.float64,
        )
        anom_n = result["shedding_anomaly"].to_numpy(dtype=np.float64)

        index_vals = kernels.shedding_hazard_index(
            prob_n, int_n, cum_n, chronic_n, anom_n,
            b1=hi.b1_probability, b2=hi.b2_intensity, b3=hi.b3_cumulative,
            b4=hi.b4_chronic, b5=hi.b5_anomaly,
        )
        clip = self.config.clipping
        result["snow_shedding_support_index"] = np.round(
            np.clip(index_vals, clip.index_min, clip.index_max), 6,
        )
        return result
