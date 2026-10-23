"""Galloping Support hazard model pipeline.

Foundation-consuming greenfield pipeline (Phase E), and a **support**
model: it takes the Ice *and* Wind hazards' gold outputs alongside
meteorology and scores self-excited, large-amplitude conductor oscillation.

Per-cell daily processing:

1.  Validation
2.  Wind speed / direction from the Wind gold (or met fallback)
3.  Ice-load proxy from the Ice gold (or zero - no ice, no galloping)
4.  Ice deposit eccentricity from temperature and wind
5.  Den Hartog stability margin -> aerodynamic instability
6.  Crosswind component and the excitation window
7.  Onset as the multiplicative coincidence of instability, wind and ice
8.  Amplitude from span and sag; phase-contact risk from spacing
9.  Favorability composite + chronic functional
10. Monthly climatology + anomaly + percentile
11. Composite galloping hazard index

Execution model
---------------

Cells are processed as **panels** of shape ``(n_cells, n_days)`` with time
on the last axis, via :mod:`foundation.temporal.panels`. There is no day
loop: galloping onset is a same-day coincidence, so the whole pipeline is a
single vectorized pass per panel.

Two parents, and why both are needed
------------------------------------

This is the only hazard here that consumes two other hazards' gold. That is
not convenience: galloping requires ice **and** wind simultaneously, and
neither parent predicts it alone. The Ice hazard's worst day is often a cold
heavy rime event, which this model reads as comparatively *stable* because
the deposit is symmetric; the Wind hazard's worst day is usually ice-free,
which this model reads as harmless. The interesting days are in neither
parent's tail.

When no ice gold is supplied the ice-load proxy is zero and onset is
identically zero throughout - which is the physically correct answer, not a
degenerate one, and the log says so.
"""

from __future__ import annotations

import logging
import uuid

import numpy as np
import pandas as pd

from hazard_platform.foundation.numerics import kernels as _numerics
from hazard_platform.foundation.temporal import panels as _panels
from hazard_platform.foundation.uncertainty.confidence import default_hazard_confidence
from hazard_platform.hazards.galloping import kernels
from hazard_platform.hazards.galloping.config import GallopingHazardModelConfig
from hazard_platform.hazards.galloping.schemas import HAZARD_DAILY_GALLOPING
from hazard_platform.hazards.gold_cadence import assert_daily_gold

logger = logging.getLogger(__name__)

_STRING_SUPPORT_COLUMNS = {
    "grid_cell_id": "",
    "h3_res7": "",
    "h3_res8": "",
}

# Sustained speed. Galloping is a sustained oscillation that takes minutes
# to build, so the gust is the wrong statistic - it describes a transient the
# conductor cannot respond to.
_WIND_SPEED_COLUMNS = (
    "wind_speed_terrain_adj_mps",
    "wind_speed_coastal_adj_mps",
    "wind_speed_raw_mps",
)

# Accumulated icing is a better load proxy than a single day's accretion
# favorability, because what matters is the deposit currently on the wire.
_ICE_LOAD_COLUMNS = (
    "cumulative_icing_exposure_3d",
    "cumulative_icing_exposure_7d",
    "icing_baseline",
)


class GallopingHazardPipeline:
    """Orchestrates the Galloping Support model on per-cell daily data."""

    def __init__(
        self, config: GallopingHazardModelConfig | None = None,
    ) -> None:
        self.config = config or GallopingHazardModelConfig()
        self.run_id = str(uuid.uuid4())

    # ------------------------------------------------------------------ run

    def run(
        self,
        met_df: pd.DataFrame,
        support_df: pd.DataFrame,
        wind_gold_df: pd.DataFrame | None = None,
        ice_gold_df: pd.DataFrame | None = None,
        source_forcing: str = "historical",
    ) -> pd.DataFrame:
        """Execute the Galloping Support pipeline.

        Args:
            met_df: Daily meteorology with ``h3_index_res9``, ``date``,
                ``temperature_min_c``, ``temperature_max_c`` and optionally
                ``wind_speed_mps``, ``wind_direction_deg``.
            support_df: Per-cell support with ``h3_index_res9``,
                ``grid_cell_id``, ``h3_res7``, ``h3_res8``,
                ``centroid_lat``, ``centroid_lon``, and optionally
                ``span_m``, ``sag_fraction``, ``phase_spacing_m``,
                ``line_bearing_deg``, ``wind_exposure``. Missing columns
                fall back to config defaults.
            wind_gold_df: Optional ``gold.grid_daily_wind`` output. The
                sustained site speed is taken from it, not the gust -
                galloping is a sustained oscillation and a gust describes a
                transient the conductor cannot follow.
            ice_gold_df: Optional ``gold.grid_daily_ice`` output, supplying
                the ice-load proxy. **Without it onset is identically
                zero**, which is the physically correct answer: a bare
                conductor does not gallop.
            source_forcing: Provenance label.

        Returns:
            DataFrame matching ``gold.grid_daily_galloping``.
        """
        logger.info("Starting galloping pipeline (run_id=%s)", self.run_id)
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
        wind = self._align_gold(
            met, wind_gold_df, _WIND_SPEED_COLUMNS, "wind",
            extra_columns=("wind_direction_deg",),
        )
        ice = self._align_gold(met, ice_gold_df, _ICE_LOAD_COLUMNS, "ice")
        if ice is None:
            logger.info(
                "No ice hazard gold supplied; galloping onset will be zero "
                "throughout. A bare conductor is aerodynamically stable, so "
                "this is the correct answer rather than a missing input.",
            )

        results = [
            self._process_panel(block, met, support_lookup, wind, ice)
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
        # to Spark against gold.grid_daily_galloping without a reorder.
        result = result[[f.name for f in HAZARD_DAILY_GALLOPING.fields]]

        logger.info("Galloping pipeline complete: %d rows", len(result))
        return result

    # ------------------------------------------------------- input assembly

    def _build_support_lookup(self, support_df: pd.DataFrame) -> dict[str, dict]:
        """Per-cell support as a dict keyed by cell id."""
        cfg = self.config
        numeric_defaults = {
            "centroid_lat": 0.0,
            "centroid_lon": 0.0,
            "span_m": cfg.amplitude.default_span_m,
            "sag_fraction": cfg.amplitude.default_sag_fraction,
            "phase_spacing_m": cfg.amplitude.default_phase_spacing_m,
            "line_bearing_deg": cfg.wind.default_line_bearing_deg,
            "wind_exposure": cfg.wind.default_wind_exposure,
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

    def _align_gold(
        self,
        met: pd.DataFrame,
        gold_df: pd.DataFrame | None,
        preferred_columns: tuple[str, ...],
        label: str,
        *,
        extra_columns: tuple[str, ...] = (),
    ) -> dict | None:
        """Join one upstream hazard gold onto the panel-sorted met frame.

        Shared by both parents: picks the first available column from
        ``preferred_columns``, joins on ``(cell, date)`` so the result
        indexes 1:1 with the panels, and reports which cells are covered so
        a run can mix covered and uncovered cells.
        """
        if gold_df is None or len(gold_df) == 0:
            return None
        value_col = next(
            (c for c in preferred_columns if c in gold_df.columns), None,
        )
        if value_col is None:
            logger.warning(
                "%s gold has none of %s; treating it as absent",
                label, list(preferred_columns),
            )
            return None
        logger.info("Using %s hazard gold column %r", label, value_col)

        # Upstream hazards can now be run at sub-daily cadence, and the
        # join below keeps one row per cell-day - whichever sorts first.
        # See hazards/gold_cadence for why this refuses rather than
        # aggregating on this pipeline's behalf.
        assert_daily_gold(gold_df, source=f"{label} hazard gold")

        gold = gold_df.copy()
        gold["date"] = pd.to_datetime(gold["date"])
        keys = ["h3_index_res9", "date"]
        joined = met[keys].merge(
            gold.drop_duplicates(subset=keys), on=keys, how="left",
        )
        out = {
            "value": np.nan_to_num(
                joined[value_col].to_numpy(dtype=np.float64), nan=0.0,
            ),
            "cells": set(gold["h3_index_res9"].unique()),
        }
        for name in extra_columns:
            out[name] = (
                np.nan_to_num(
                    joined[name].to_numpy(dtype=np.float64), nan=0.0,
                )
                if name in joined.columns
                else np.zeros(len(met), dtype=np.float64)
            )
        return out

    # --------------------------------------------------------- panel physics

    def _process_panel(
        self,
        panel: _panels.CellPanel,
        met: pd.DataFrame,
        support_lookup: dict[str, dict],
        wind: dict | None,
        ice: dict | None,
    ) -> pd.DataFrame:
        """Run every section for a whole ``(n_cells, n_days)`` panel."""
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

        # --- Section 2: Wind from the Wind gold ------------------------
        met_speed = np.clip(
            np.nan_to_num(_met("wind_speed_mps", 5.0), nan=5.0),
            0.0, v.wind_max_mps,
        )
        met_direction = np.nan_to_num(_met("wind_direction_deg", 0.0), nan=0.0)
        if wind is None:
            wind_speed, wind_direction = met_speed, met_direction
        else:
            has_wind = np.array(
                [c in wind["cells"] for c in panel.cells], dtype=bool,
            )[:, None]
            wind_speed = np.clip(
                np.where(has_wind, panel.gather(wind["value"]), met_speed),
                0.0, v.wind_max_mps,
            )
            wind_direction = np.where(
                has_wind,
                panel.gather(wind["wind_direction_deg"]),
                met_direction,
            )

        # --- Section 3: Ice load from the Ice gold ---------------------
        if ice is None:
            ice_load = np.zeros(shape, dtype=np.float64)
        else:
            has_ice = np.array(
                [c in ice["cells"] for c in panel.cells], dtype=bool,
            )[:, None]
            ice_load = np.where(
                has_ice, panel.gather(ice["value"]), 0.0,
            )
        ice_presence = np.clip(
            ice_load / cfg.ice_shape.ice_presence_reference, 0.0, 1.0,
        )

        # --- Section 4: Deposit shape ---------------------------------
        ish = cfg.ice_shape
        near_freezing = kernels.near_freezing_support(
            t_mean, sigma_c=ish.glaze_sigma_c,
        )
        eccentricity = kernels.ice_eccentricity(
            t_mean, wind_speed,
            glaze_temp_c=ish.glaze_temp_c,
            glaze_sigma_c=ish.glaze_sigma_c,
            wind_reference_mps=ish.eccentricity_wind_reference_mps,
        )

        # --- Section 5: Den Hartog ------------------------------------
        margin = kernels.den_hartog_margin(
            eccentricity, ice_load,
            lift_slope_gain=ish.lift_slope_gain,
            drag_coefficient=ish.drag_coefficient,
            load_reference=ish.load_reference,
            thickness_symmetry_scale=ish.thickness_symmetry_scale,
        )
        unstable = kernels.instability(margin, scale=ish.instability_scale)

        # --- Section 6: Crosswind excitation --------------------------
        wc = cfg.wind
        line_bearing = per_cell("line_bearing_deg")
        crosswind = kernels.crosswind_component(
            wind_speed, wind_direction, np.broadcast_to(line_bearing, shape),
        )
        window = kernels.galloping_wind_window(
            crosswind,
            low_mps=wc.low_mps,
            high_mps=wc.high_mps,
            edge_sigma_mps=wc.edge_sigma_mps,
        )
        shelter = kernels.wind_shelter(per_cell("wind_exposure")[:, 0])

        # --- Section 7: Onset ------------------------------------------
        onset = kernels.galloping_onset(
            unstable, window, ice_presence,
            np.broadcast_to(shelter[:, None], shape),
            shelter_weight=wc.shelter_weight,
        )

        # --- Section 8: Amplitude and contact --------------------------
        am = cfg.amplitude
        span = per_cell("span_m")
        sag = per_cell("sag_fraction")
        amplitude = kernels.galloping_amplitude(
            onset, np.broadcast_to(span, shape), np.broadcast_to(sag, shape),
            amplitude_coefficient=am.amplitude_coefficient,
            max_amplitude_m=am.max_amplitude_m,
        )
        contact = kernels.phase_contact_risk(
            amplitude, np.broadcast_to(per_cell("phase_spacing_m"), shape),
            scale_m=am.contact_scale_m,
        )
        # Partial windows accumulate, so the index does not step up on the
        # day the 30-day window first fills - see the kernel docstring.
        episode_days = kernels.galloping_episode_days(
            onset, am.episode_window_days, am.episode_threshold,
        )

        # --- Section 9: Favorability + chronic -------------------------
        fv = cfg.favorability
        favorability = kernels.galloping_favorability(
            unstable, window, ice_presence,
            w_instability=fv.w_instability, w_wind=fv.w_wind, w_ice=fv.w_ice,
        )
        chronic = kernels.chronic_galloping_functional(
            favorability, cfg.chronic.kappa,
        )

        # --- Section 10: Climatology -----------------------------------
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
            "mean_temperature": np.round(flat(t_mean), 2),
            "wind_speed_mps": np.round(flat(wind_speed), 3),
            "wind_direction_deg": np.round(flat(wind_direction), 1),
            "ice_load_proxy": np.round(flat(ice_load), 4),
            "near_freezing_support": np.round(flat(near_freezing), 4),
            "ice_eccentricity": np.round(flat(eccentricity), 4),
            "den_hartog_margin": np.round(flat(margin), 4),
            "aerodynamic_instability": np.round(flat(unstable), 4),
            "ice_presence": np.round(flat(ice_presence), 4),
            "crosswind_mps": np.round(flat(crosswind), 3),
            "galloping_wind_window": np.round(flat(window), 4),
            "wind_shelter": np.round(flat(shelter), 4),
            "galloping_onset": np.round(flat(onset), 6),
            "galloping_amplitude_m": np.round(flat(amplitude), 4),
            "phase_contact_risk": np.round(flat(contact), 6),
            "galloping_episode_days_30d": np.round(flat(episode_days), 1),
            "galloping_favorability": np.round(flat(favorability), 6),
            "chronic_galloping_functional": np.round(flat(chronic), 4),
            "galloping_climatology_mean": np.round(flat(clim_mean_ts), 6),
            "galloping_anomaly": np.round(flat(anomaly), 6),
            "galloping_anomaly_normalized": np.round(flat(anomaly_norm), 4),
            "galloping_percentile": np.round(flat(percentile), 2),
            "span_m": np.round(flat(span), 2),
            "sag_fraction": np.round(flat(sag), 5),
            "phase_spacing_m": np.round(
                flat(np.broadcast_to(per_cell("phase_spacing_m"), shape)), 3,
            ),
            "line_bearing_deg": np.round(flat(line_bearing), 1),
            "coverage_flag": flat(coverage).astype(bool),
            "_panel_cell_rank": np.repeat(panel.cell_rank, n_days),
        })

    # ------------------------------------------------------- domain scoring

    def _apply_global_normalization(self, result: pd.DataFrame) -> pd.DataFrame:
        """Min-max across the whole result frame (deliberately domain-wide)."""
        # FIXED REFERENCES, replacing min-max against the run's own
        # extremes, which made this index a statement about whichever
        # cells and days were in the call rather than about the world.
        # See ``examples/validate_physics_conformance.py``: the same
        # severity ordering failed when regimes were scored in separate
        # runs and held when they shared one normalisation.
        # The amplitude kernel's OWN declared ceiling, so this reference
        # cannot bind by construction.
        result["_amp_n"] = _numerics.normalize_to_reference(
            result["galloping_amplitude_m"].to_numpy(dtype=np.float64),
            self.config.amplitude.max_amplitude_m,
            label="galloping galloping_amplitude_m",
        )
        # Episode days inside a 30-day window cannot exceed the window.
        result["_epi_n"] = _numerics.normalize_to_reference(
            result["galloping_episode_days_30d"].to_numpy(dtype=np.float64),
            float(self.config.amplitude.episode_window_days),
            label="galloping galloping_episode_days_30d",
        )
        # Both carry weight 0.0; see the config for why neither can be
        # given a fixed reference.
        result["_chronic_n"] = result["chronic_galloping_functional"].to_numpy(
            dtype=np.float64,
        )
        result["_anom_n"] = result["galloping_anomaly"].to_numpy(
            dtype=np.float64,
        )
        return result

    def _compute_hazard_index(self, result: pd.DataFrame) -> pd.DataFrame:
        hi = self.config.hazard_index
        clip = self.config.clipping
        index = kernels.galloping_index(
            result["phase_contact_risk"].to_numpy(dtype=np.float64),
            result["galloping_onset"].to_numpy(dtype=np.float64),
            result["_amp_n"].to_numpy(),
            result["_epi_n"].to_numpy(),
            result["_chronic_n"].to_numpy(),
            result["_anom_n"].to_numpy(),
            c1=hi.c1_contact, c2=hi.c2_onset, c3=hi.c3_amplitude,
            c4=hi.c4_episode, c5=hi.c5_chronic, c6=hi.c6_anomaly,
            scale=hi.sigmoid_scale, center=hi.sigmoid_center,
        )
        result = result.drop(
            columns=["_amp_n", "_epi_n", "_chronic_n", "_anom_n"],
        )
        result["galloping_hazard_index"] = np.round(
            np.clip(index, clip.index_min, clip.index_max), 6,
        )
        return result
