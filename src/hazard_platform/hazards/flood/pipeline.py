"""Flood Support hazard model pipeline.

Foundation-consuming greenfield pipeline (Phase E). Per-cell daily
processing:

1.  Validation
2.  Precipitation phase partition (foundation.phase) -> liquid / snow split
3.  Snowpack bucket + melt (foundation.energy_balance.melt_support)
4.  Total water input W = P_liq + melt
5.  Runoff generation (foundation.hydrology) -> Hortonian + saturation excess
6.  Antecedent wetness (foundation.hydrology antecedent / persistence)
7.  Terrain routing: TWI + relief (foundation.terrain), flow concentration,
    ponding, shallow groundwater (foundation.hydrology)
8.  Multi-duration storm-burst intensity (local)
9.  Static inundation susceptibility (local)
10. Flood favorability composite (local)
11. Chronic flood functional (foundation.temporal.rolling)
12. Monthly climatology + anomaly + percentile rank (local)
13. Composite flood hazard index (local sigmoid)

Execution model
---------------

Cells are processed as **panels**: arrays of shape ``(n_cells, n_days)``
with time on the last axis. Three steps are genuinely sequential in time
- the snowpack bucket, the runoff/infiltration balance and the shallow
groundwater recursion - but none of them couples one cell to another, so
each advances every cell in the panel together, one vectorized step per
day. That turns ``n_cells x n_days`` scalar kernel invocations into
``n_days`` array invocations.

Panels are built from groups of cells that share an identical date axis,
which is the normal case for a gridded run. Cells with ragged coverage
fall into their own smaller panels, so the result is identical either
way - only the batching changes. Panels are further capped at
``config.execution.max_cells_per_block`` cells, which bounds the panel
working set and keeps it cache-resident; see ``ExecutionConfig`` for why
that caps neither the run's total footprint nor the output frame.
"""

from __future__ import annotations

import logging
import uuid

import numpy as np
import pandas as pd

from hazard_platform.foundation.uncertainty.confidence import default_hazard_confidence
from hazard_platform.hazards import met_columns as _met_columns
from hazard_platform.hazards.flood import kernels
from hazard_platform.hazards.flood.config import FloodHazardModelConfig
from hazard_platform.hazards.flood.schemas import HAZARD_DAILY_FLOOD

logger = logging.getLogger(__name__)

_STRING_SUPPORT_COLUMNS = {
    "grid_cell_id": "",
    "h3_res7": "",
    "h3_res8": "",
}


class _Block:
    """A set of cells sharing one date axis, plus their row positions.

    ``row_index`` has shape ``(n_cells, n_days)`` and indexes into the
    date-sorted meteorology frame, so any met column can be turned into a
    panel with a single fancy-index.
    """

    __slots__ = ("cells", "dates", "row_index", "support_pos")

    def __init__(
        self,
        cells: np.ndarray,
        support_pos: np.ndarray,
        row_index: np.ndarray,
        dates: pd.DatetimeIndex,
    ) -> None:
        self.cells = cells
        self.support_pos = support_pos
        self.row_index = row_index
        self.dates = dates

    @property
    def n_cells(self) -> int:
        return int(self.row_index.shape[0])

    @property
    def n_days(self) -> int:
        return int(self.row_index.shape[1])


class FloodHazardPipeline:
    """Orchestrates the Flood Support hazard model on per-cell daily data."""

    def __init__(self, config: FloodHazardModelConfig | None = None) -> None:
        self.config = config or FloodHazardModelConfig()
        self.run_id = str(uuid.uuid4())

    def run(
        self,
        met_df: pd.DataFrame,
        support_df: pd.DataFrame,
        hydrology_df: pd.DataFrame | None = None,
        source_forcing: str = "historical",
    ) -> pd.DataFrame:
        """Execute the flood pipeline.

        Args:
            met_df: Daily meteorology with columns ``h3_index_res9, date,
                temperature_min_c, temperature_max_c, precipitation_mm``
                and optionally ``temperature_mean_c, relative_humidity_pct,
                radiation_wm2``.
            support_df: Cell-static support with ``h3_index_res9,
                grid_cell_id, h3_res7, h3_res8, centroid_lat,
                centroid_lon`` and optionally ``slope_deg, elevation_m,
                reference_elevation_m, flow_accumulation, hsg, awc_mm``.
                May also carry per-cell burst thresholds as
                ``burst_threshold_<d>d_mm`` (see
                :mod:`hazard_platform.hazards.flood.config`).
            hydrology_df: Optional upstream foundation hydrology output
                with ``h3_index_res9, date, saturation_ratio`` and
                optionally ``drainage_mm``. When absent, saturation is
                evolved locally from the infiltration balance so the
                runoff coefficient still responds to wetting.
            source_forcing: Provenance label.

        Returns:
            DataFrame matching ``gold.grid_daily_flood``. Rows are
            ordered by cell (in order of first appearance in ``met_df``)
            then by date.
        """
        logger.info("Starting flood hazard pipeline (run_id=%s)", self.run_id)
        cfg = self.config
        support = self._build_support_arrays(support_df)
        met = self._prepare_met(met_df)
        if len(met) == 0:
            return pd.DataFrame()

        blocks = self._build_blocks(met, support["index"])
        if not blocks:
            return pd.DataFrame()
        logger.info(
            "Processing %d cells in %d panel(s)",
            sum(b.n_cells for b in blocks), len(blocks),
        )
        hydrology = self._align_hydrology(met, hydrology_df)

        results = [
            self._process_block(block, met, support, hydrology) for block in blocks
        ]
        result = (
            results[0] if len(results) == 1 else pd.concat(results, ignore_index=True)
        )
        if len(results) > 1:
            # Ragged coverage split the run across panels; restore the
            # canonical (first-appearance cell, date) ordering.
            order = np.lexsort((
                result["timestamp"].to_numpy(),
                result["_cell_rank"].to_numpy(),
            ))
            result = result.iloc[order].reset_index(drop=True)
        result = result.drop(columns=["_cell_rank"])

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

        # Emit columns in registered-schema order so the frame can be
        # handed to Spark against gold.grid_daily_flood without a reorder.
        result = result[[f.name for f in HAZARD_DAILY_FLOOD.fields]]

        logger.info("Flood pipeline complete: %d rows", len(result))
        return result

    # ------------------------------------------------------- input assembly

    def _build_support_arrays(self, support_df: pd.DataFrame) -> dict:
        """Column-wise support extraction.

        Returns a dict of parallel arrays plus a cell-id -> row-position
        index, so a panel can gather its support with one fancy-index
        instead of a per-cell dict lookup.
        """
        cfg = self.config
        n = len(support_df)

        def _num(name: str, default: float | np.ndarray) -> np.ndarray:
            fallback = np.broadcast_to(
                np.asarray(default, dtype=np.float64), (n,),
            ).astype(np.float64, copy=True)
            if name not in support_df.columns:
                return fallback
            values = pd.to_numeric(
                support_df[name], errors="coerce",
            ).to_numpy(dtype=np.float64)
            return np.where(np.isnan(values), fallback, values)

        def _text(name: str, default: str) -> np.ndarray:
            if name not in support_df.columns:
                return np.full(n, default, dtype=object)
            column = support_df[name]
            filled = column.where(column.notna(), default).astype(str)
            return filled.to_numpy(dtype=object)

        elevation = _num("elevation_m", cfg.terrain.default_elevation_m)
        out: dict = {
            "centroid_lat": _num("centroid_lat", 0.0),
            "centroid_lon": _num("centroid_lon", 0.0),
            "slope_deg": _num("slope_deg", cfg.terrain.default_slope_deg),
            "elevation_m": elevation,
            # A cell without an explicit reference elevation is its own
            # reference, so its relief position is 0.
            "reference_elevation_m": _num("reference_elevation_m", elevation),
            "flow_accumulation": _num(
                "flow_accumulation", cfg.terrain.default_flow_accumulation,
            ),
            # A MEASURED TWI if the support carries one, NaN otherwise. NaN
            # rather than a default, because the point is to distinguish
            # "measured" from "absent" - a default here would silently look
            # like a measurement. See the use site in ``_run_panel``.
            "twi": _num("twi", float("nan")),
            "hsg": _text("hsg", "B"),
            "awc_mm": _num("awc_mm", cfg.runoff.default_awc_mm),
        }
        for column, default in _STRING_SUPPORT_COLUMNS.items():
            out[column] = _text(column, default)

        # Optional per-cell depth-duration-frequency burst thresholds.
        for window, default in zip(
            cfg.burst.window_days, cfg.burst.threshold_mm, strict=True,
        ):
            out[f"burst_threshold_{window}d_mm"] = _num(
                f"burst_threshold_{window}d_mm", default,
            )

        cells = support_df["h3_index_res9"].to_numpy()
        # Later duplicates lose, matching the previous row-by-row build.
        out["index"] = {cell: i for i, cell in enumerate(cells)}
        return out

    def _prepare_met(self, met_df: pd.DataFrame) -> pd.DataFrame:
        """Sort meteorology into (cell-first-appearance, date) order.

        Sorting on the first-appearance rank rather than the raw cell id
        means the natural panel layout already matches the row order the
        caller expects, so no post-hoc reordering is needed in the common
        single-panel case.
        """
        met = met_df.copy()
        met["date"] = pd.to_datetime(met["date"])
        codes, _ = pd.factorize(met["h3_index_res9"], sort=False)
        met["_cell_rank"] = codes
        met = met.sort_values(["_cell_rank", "date"], kind="stable")
        return met.reset_index(drop=True)

    def _build_blocks(
        self, met: pd.DataFrame, support_index: dict,
    ) -> list[_Block]:
        """Partition cells into panels that share an identical date axis."""
        max_cells = max(int(self.config.execution.max_cells_per_block), 1)
        ranks = met["_cell_rank"].to_numpy()
        cells = met["h3_index_res9"].to_numpy()
        # Keep the frame's own datetime resolution: it flows through to
        # the emitted ``timestamp`` column, and the byte signatures below
        # only need to be comparable within this call.
        dates = met["date"].to_numpy()

        # Rows are already grouped by cell, so cell extents are contiguous.
        starts = np.flatnonzero(np.r_[True, ranks[1:] != ranks[:-1]])
        ends = np.r_[starts[1:], len(ranks)]
        cell_ids = cells[starts]

        missing = [c for c in cell_ids if c not in support_index]
        if missing:
            logger.warning(
                "No support for %d cell(s) (e.g. %s); skipping them",
                len(missing), missing[0],
            )

        # Group cells by the byte signature of their date vector. Cells
        # that share a signature can share a panel.
        groups: dict[bytes, list[int]] = {}
        for i, (lo, hi) in enumerate(zip(starts, ends, strict=True)):
            if cell_ids[i] not in support_index:
                continue
            groups.setdefault(dates[lo:hi].tobytes(), []).append(i)

        blocks: list[_Block] = []
        for members in groups.values():
            for chunk_start in range(0, len(members), max_cells):
                chunk = members[chunk_start : chunk_start + max_cells]
                lo = starts[chunk]
                hi = ends[chunk]
                n_days = int(hi[0] - lo[0])
                row_index = lo[:, None] + np.arange(n_days, dtype=np.int64)[None, :]
                blocks.append(
                    _Block(
                        cells=cell_ids[chunk],
                        support_pos=np.array(
                            [support_index[c] for c in cell_ids[chunk]],
                            dtype=np.int64,
                        ),
                        row_index=row_index,
                        dates=pd.DatetimeIndex(dates[lo[0] : lo[0] + n_days]),
                    )
                )
        return blocks

    def _align_hydrology(
        self, met: pd.DataFrame, hydrology_df: pd.DataFrame | None,
    ) -> dict | None:
        """Join upstream hydrology onto the sorted met frame in one pass.

        Returns ``None`` when no usable frame was supplied. Otherwise the
        returned dict carries flat ``saturation`` / ``drainage`` arrays
        aligned to ``met``, plus the set of cells that actually have
        upstream rows - cells outside that set keep evolving their own
        local water balance, exactly as when no frame is supplied at all.
        """
        if hydrology_df is None or len(hydrology_df) == 0:
            return None

        hydro = hydrology_df.copy()
        hydro["date"] = pd.to_datetime(hydro["date"])
        # One row per (cell, date); duplicates would otherwise multiply
        # meteorology rows in the join.
        hydro = hydro.drop_duplicates(subset=["h3_index_res9", "date"], keep="first")

        keep = ["h3_index_res9", "date"]
        for column in ("saturation_ratio", "drainage_mm"):
            if column in hydro.columns:
                keep.append(column)
        merged = met[["h3_index_res9", "date"]].merge(
            hydro[keep], on=["h3_index_res9", "date"], how="left",
        )

        n = len(met)
        if "saturation_ratio" in merged.columns:
            saturation = np.clip(
                np.nan_to_num(
                    merged["saturation_ratio"].to_numpy(dtype=np.float64), nan=0.0,
                ),
                0.0, 1.0,
            )
        else:
            saturation = np.zeros(n, dtype=np.float64)
        if "drainage_mm" in merged.columns:
            drainage = np.nan_to_num(
                merged["drainage_mm"].to_numpy(dtype=np.float64), nan=0.0,
            )
        else:
            drainage = np.zeros(n, dtype=np.float64)

        return {
            "saturation": saturation,
            "drainage": drainage,
            "cells": set(hydro["h3_index_res9"].unique().tolist()),
        }

    # --------------------------------------------------------- panel physics

    def _extract_panels(
        self, met: pd.DataFrame, row_index: np.ndarray,
    ) -> dict[str, np.ndarray]:
        cfg = self.config
        shape = row_index.shape

        def _col(
            name: str | tuple[str, ...], default: float,
        ) -> np.ndarray:
            """Fetch a met column, accepting a canonical-first alias tuple.

            See :mod:`hazards.met_columns`: the fallback to ``default`` is
            silent, so the NAME has to be resolved centrally or a mismatch
            substitutes a constant for real weather without any signal.
            """
            resolved = _met_columns.first_present(name, met.columns)
            if resolved is not None:
                return met[resolved].to_numpy(dtype=np.float64)[row_index]
            return np.full(shape, default, dtype=np.float64)

        t_min = kernels.validate_range(
            _col("temperature_min_c", np.nan),
            cfg.validation.temp_min_c, cfg.validation.temp_max_c,
        )
        t_max = kernels.validate_range(
            _col("temperature_max_c", np.nan),
            cfg.validation.temp_min_c, cfg.validation.temp_max_c,
        )
        if "temperature_mean_c" in met.columns:
            t_mean = kernels.validate_range(
                _col("temperature_mean_c", np.nan),
                cfg.validation.temp_min_c, cfg.validation.temp_max_c,
            )
        else:
            t_mean = 0.5 * (t_min + t_max)

        precip = np.maximum(
            kernels.validate_range(
                _col("precipitation_mm", 0.0), 0.0, cfg.validation.precip_max_mm,
            ),
            0.0,
        )
        rh = np.clip(
            np.nan_to_num(
                kernels.validate_range(
                    _col(_met_columns.RELATIVE_HUMIDITY, cfg.phase.default_rh_pct),
                    cfg.validation.rh_min_pct, cfg.validation.rh_max_pct,
                ),
                nan=cfg.phase.default_rh_pct,
            ),
            1.0, 100.0,
        )
        radiation = np.clip(
            np.nan_to_num(
                _col(
                    _met_columns.SOLAR_RADIATION,
                    cfg.snowpack.default_radiation_wm2,
                ),
                nan=cfg.snowpack.default_radiation_wm2,
            ),
            0.0, cfg.validation.radiation_max_wm2,
        )
        return {
            "t_min": t_min, "t_max": t_max, "t_mean": t_mean,
            "precip": precip, "rh": rh, "radiation": radiation,
        }

    def _runoff_balance(
        self,
        water_input: np.ndarray,
        hsg: np.ndarray,
        slope: np.ndarray,
        awc_mm: np.ndarray,
        saturation_upstream: np.ndarray | None,
        has_upstream: np.ndarray,
        et0: np.ndarray,
    ) -> dict[str, np.ndarray]:
        """Sequential runoff / infiltration balance over a panel.

        ``water_input`` and ``et0`` are ``(n_cells, n_days)`` panels;
        ``hsg``, ``slope`` and ``awc_mm`` are per-cell 1-D arrays. Every
        intermediate inside the daily step stays 1-D over cells, which is
        what keeps the foundation kernels elementwise.

        Steps day by day because the runoff coefficient depends on the
        current saturation, which in turn depends on the previous day's
        infiltration. Cells do not interact, so each day's step is one
        vectorized call across the whole panel. Every physics step inside
        the loop is a foundation delegate; only the sequencing is local.

        Cells without upstream hydrology (``has_upstream`` False) evolve a
        local store that also drains above field capacity and loses water
        to ET, both via foundation kernels. Without that recovery the
        store would fill monotonically and pin the runoff coefficient at
        its wet maximum for the remainder of the series.
        """
        cfg = self.config
        n_cells, n_days = water_input.shape

        capacity = kernels.storage_capacity(awc_mm)
        i_cap = kernels.infiltration_capacity_from_hsg(
            hsg,
            hsg_to_value=cfg.runoff.hsg_to_infiltration_mm_day,
            default=cfg.runoff.infiltration_default_mm_day,
        )
        field_capacity = capacity * cfg.runoff.field_capacity_fraction

        coef = np.zeros((n_cells, n_days), dtype=np.float64)
        runoff = np.zeros_like(coef)
        infil = np.zeros_like(coef)
        excess = np.zeros_like(coef)
        saturation = np.zeros_like(coef)
        local_drainage = np.zeros_like(coef)

        positive_capacity = capacity > 0
        safe_capacity = np.where(positive_capacity, capacity, 1.0)
        local_only = ~has_upstream
        storage = np.zeros(n_cells, dtype=np.float64)

        for i in range(n_days):
            local_sat = np.where(positive_capacity, storage / safe_capacity, 0.0)
            if saturation_upstream is None:
                sat_i = local_sat
            else:
                sat_i = np.where(has_upstream, saturation_upstream[:, i], local_sat)
            sat_i = np.clip(sat_i, 0.0, 1.0)
            saturation[:, i] = sat_i

            c = kernels.runoff_coefficient(
                hsg=hsg, slope_deg=slope, saturation=sat_i,
                hsg_to_base=cfg.runoff.hsg_to_base,
                base_default=cfg.runoff.base_default,
                slope_factor=cfg.runoff.slope_factor,
                saturation_factor=cfg.runoff.saturation_factor,
            )
            w = water_input[:, i]
            r = kernels.surface_runoff(w, c)
            p_eff = kernels.effective_precipitation(w, r)
            remaining = np.maximum(capacity - storage, 0.0)
            inf = kernels.actual_infiltration(
                p_eff_mm=p_eff, i_cap_mm=i_cap, capacity_remaining_mm=remaining,
            )
            exc = kernels.infiltration_excess(p_eff, inf)

            coef[:, i] = c
            runoff[:, i] = r
            infil[:, i] = inf
            excess[:, i] = exc

            # The local store stands in for the full foundation soil-water
            # balance only where no upstream frame supplied saturation.
            wetted = np.minimum(storage + inf, capacity)
            drain = kernels.drainage_above_field_capacity(
                wetted, field_capacity_mm=field_capacity, k_drain=cfg.runoff.k_drain,
            )
            eta = kernels.actual_evapotranspiration(et0[:, i], sat_i)
            updated = np.clip(wetted - drain - eta, 0.0, capacity)
            local_drainage[:, i] = np.where(local_only, drain, 0.0)
            storage = np.where(local_only, updated, storage)

        return {
            "runoff_coefficient": coef,
            "surface_runoff": runoff,
            "infiltration": infil,
            "infiltration_excess": excess,
            "saturation": saturation,
            "local_drainage": local_drainage,
        }

    def _process_block(
        self,
        block: _Block,
        met: pd.DataFrame,
        support: dict,
        hydrology: dict | None,
    ) -> pd.DataFrame:
        cfg = self.config
        n_cells, n_days = block.n_cells, block.n_days
        pos = block.support_pos
        arr = self._extract_panels(met, block.row_index)
        coverage = ~np.isnan(arr["t_mean"])
        t_mean_safe = np.nan_to_num(arr["t_mean"], nan=0.0)

        # Cell-static support, held as (n_cells, 1) so it broadcasts
        # against the (n_cells, n_days) panels without materializing a
        # full copy per day.
        slope_col = support["slope_deg"][pos][:, None]
        flow_accum_col = support["flow_accumulation"][pos][:, None]
        hsg = support["hsg"][pos]
        awc = support["awc_mm"][pos]

        # Section 2: phase partition
        t_wet = kernels.wet_bulb_proxy(t_mean_safe, arr["rh"])
        f_liq = kernels.liquid_fraction(
            t_wet, t_phase_c=cfg.phase.t_phase_c, slope=cfg.phase.slope,
        )
        f_snow = kernels.snow_fraction(f_liq)
        p_liq = kernels.liquid_precipitation(arr["precip"], f_liq)
        p_snow = kernels.snowfall_swe(arr["precip"], f_snow)

        # Section 3: snowpack + melt. The foundation melt kernel takes a
        # surface temperature; the flood model has no roughness or
        # land-cover inputs to drive the full surface-temperature proxy,
        # so mean air temperature is used directly as the surface proxy.
        radiation_norm = np.clip(arr["radiation"] / 1000.0, 0.0, 1.0)
        melt_sup = kernels.melt_support(
            t_mean_safe,
            radiation_norm=radiation_norm,
            temp_scale_c=cfg.snowpack.melt_temp_scale_c,
            rad_weight=cfg.snowpack.melt_rad_weight,
        )
        swe_start, melt = kernels.snowpack_balance(
            p_snow, melt_sup,
            max_melt_rate_mm_day=cfg.snowpack.max_melt_rate_mm_day,
            initial_swe_mm=cfg.snowpack.initial_swe_mm,
        )
        snow_state = kernels.snow_state_indicator(
            swe_start, swe_reference_mm=cfg.snowpack.swe_reference_mm,
        )
        ros = kernels.rain_on_snow_support(f_liq, snow_state)

        # Section 4: total water input
        water_input = kernels.total_water_input(p_liq, melt)

        # Section 5: runoff generation. ET0 drives the local soil-store
        # recovery used when no upstream hydrology frame is supplied.
        et0 = np.nan_to_num(
            kernels.reference_et_hargreaves(
                t_mean_safe,
                np.nan_to_num(arr["t_min"], nan=0.0),
                np.nan_to_num(arr["t_max"], nan=0.0),
                np.full((n_cells, n_days), cfg.runoff.default_ra_mj_m2_day),
            ),
            nan=0.0,
        )
        if hydrology is None:
            sat_upstream = None
            has_upstream = np.zeros(n_cells, dtype=bool)
            drainage = np.zeros((n_cells, n_days), dtype=np.float64)
        else:
            sat_upstream = hydrology["saturation"][block.row_index]
            has_upstream = np.fromiter(
                (c in hydrology["cells"] for c in block.cells),
                dtype=bool, count=n_cells,
            )
            drainage = hydrology["drainage"][block.row_index]

        balance = self._runoff_balance(
            water_input, hsg, support["slope_deg"][pos], awc,
            sat_upstream, has_upstream, et0,
        )
        runoff_total = kernels.total_runoff(
            balance["surface_runoff"], balance["infiltration_excess"],
        )
        # Where no upstream frame applies, the locally-modelled drainage
        # feeds the groundwater recursion instead of a column of zeros.
        drainage = np.where(
            has_upstream[:, None], drainage, balance["local_drainage"],
        )

        # Section 6: antecedent wetness
        ap_3 = kernels.antecedent_precipitation(
            arr["precip"], cfg.antecedent.short_window_days,
        )
        ap_7 = kernels.antecedent_precipitation(
            arr["precip"], cfg.antecedent.medium_window_days,
        )
        ap_30 = kernels.antecedent_precipitation(
            arr["precip"], cfg.antecedent.long_window_days,
        )
        sat_persist = kernels.wetness_persistence(
            balance["saturation"], window=cfg.antecedent.persistence_window_days,
        )
        awi = kernels.antecedent_wetness_index(
            ap_7, sat_persist,
            saturating_precip_mm=cfg.antecedent.saturating_precip_mm,
            w_precip=cfg.antecedent.w_precip,
            w_saturation=cfg.antecedent.w_saturation,
        )

        # Section 7: terrain routing. TWI, relief and susceptibility are
        # time-invariant, so they stay (n_cells, 1) and broadcast.
        #
        # A MEASURED TWI wins over one derived from ``flow_accumulation``.
        # ``sources.dem`` routes D8 flow over a depression-filled DEM and
        # computes ln(a/tan b) with a as specific catchment area - area per
        # unit contour width, in metres - which is the defined quantity. The
        # fallback feeds raw cell counts to the same formula, which is
        # dimensionally wrong though monotone in them, and in a mock run those
        # counts come from a proxy that is a function of elevation and slope
        # with a rank correlation of -0.007 against routed flow. So this is
        # not a choice between two calibrations; one of them is TWI.
        measured_twi = support["twi"][pos][:, None]
        derived_twi = kernels.topographic_wetness_index(
            flow_accum_col, slope_col, cfg.terrain.twi_epsilon,
        )
        twi = np.where(np.isfinite(measured_twi), measured_twi, derived_twi)
        relief = kernels.relief_position(
            support["elevation_m"][pos][:, None],
            support["reference_elevation_m"][pos][:, None],
            cfg.terrain.relief_half_range_m,
        )
        flow_conc = kernels.flow_concentration(runoff_total, flow_accum_col)
        ponding = kernels.ponding_proxy(
            flow_concentration_mm=flow_conc, slope_deg=slope_col, twi=twi,
        )
        groundwater = kernels.groundwater_series(
            balance["saturation"],
            drainage,
            np.broadcast_to(twi, (n_cells, n_days)),
            alpha=cfg.terrain.groundwater_alpha,
            initial=cfg.terrain.initial_groundwater,
        )

        # Section 8: storm burst. Thresholds are per-cell so a
        # depth-duration-frequency source can vary them across the domain.
        windowed = [
            kernels.rolling_water_input(water_input, w)
            for w in cfg.burst.window_days
        ]
        thresholds = [
            support[f"burst_threshold_{w}d_mm"][pos][:, None]
            for w in cfg.burst.window_days
        ]
        burst = kernels.burst_intensity(windowed, thresholds)
        peak = kernels.peak_water_input(water_input, cfg.burst.peak_window_days)

        # Section 9: static susceptibility
        susceptibility = kernels.inundation_susceptibility(
            twi, relief, slope_col,
            twi_reference=cfg.terrain.twi_reference,
            slope_reference_deg=cfg.terrain.slope_reference_deg,
            w_twi=cfg.susceptibility.w_twi,
            w_relief=cfg.susceptibility.w_relief,
            w_slope=cfg.susceptibility.w_slope,
        )

        # Section 10: favorability composite
        favorability = kernels.flood_favorability(
            burst, awi, susceptibility,
            w_burst=cfg.favorability.w_burst,
            w_antecedent=cfg.favorability.w_antecedent,
            w_susceptibility=cfg.favorability.w_susceptibility,
        )

        # Section 11: chronic functional
        chronic = kernels.chronic_flood_functional(
            favorability, kappa=cfg.chronic.kappa,
        )

        # Section 12: climatology + anomaly + percentile. Every cell in a
        # panel shares one date axis, so the month vector is shared too.
        months = block.dates.month.to_numpy().astype(np.int32)
        clim = kernels.monthly_climatology_panel(favorability, months)
        clim_mean_ts = kernels.monthly_climatology_series_panel(clim, months)
        anom = kernels.anomaly_panel(favorability, months, clim)
        pct = kernels.empirical_percentile_rank_panel(favorability)

        # Padded window series so the schema always has the 1/3/7d columns
        # regardless of how many burst windows the config declares.
        window_map = dict(zip(cfg.burst.window_days, windowed, strict=True))
        nan_series = np.full((n_cells, n_days), np.nan)

        def flat(a: np.ndarray) -> np.ndarray:
            """Flatten a panel (or a broadcastable slice) to cell-major rows."""
            return np.ascontiguousarray(
                np.broadcast_to(a, (n_cells, n_days)),
            ).ravel()

        def cell_col(values: np.ndarray) -> np.ndarray:
            return np.repeat(values[pos], n_days)

        date_strings = block.dates.strftime("%Y-%m-%d").to_numpy()
        return pd.DataFrame({
            "h3_index_res9": np.repeat(block.cells, n_days),
            "grid_cell_id": cell_col(support["grid_cell_id"]),
            "h3_res7": cell_col(support["h3_res7"]),
            "h3_res8": cell_col(support["h3_res8"]),
            "centroid_lat": cell_col(support["centroid_lat"]),
            "centroid_lon": cell_col(support["centroid_lon"]),
            "date": np.tile(date_strings, n_cells),
            "timestamp": np.tile(block.dates.to_numpy(), n_cells),
            "min_temperature": flat(np.round(arr["t_min"], 2)),
            "max_temperature": flat(np.round(arr["t_max"], 2)),
            "mean_temperature": flat(np.round(arr["t_mean"], 2)),
            "precipitation": flat(np.round(arr["precip"], 2)),
            "wet_bulb_temperature": flat(np.round(t_wet, 3)),
            "liquid_fraction": flat(np.round(f_liq, 4)),
            "liquid_precipitation_mm": flat(np.round(p_liq, 3)),
            "snowfall_swe_mm": flat(np.round(p_snow, 3)),
            "snowpack_swe_mm": flat(np.round(swe_start, 3)),
            "snowmelt_mm": flat(np.round(melt, 3)),
            "rain_on_snow_support": flat(np.round(ros, 4)),
            "water_input_mm": flat(np.round(water_input, 3)),
            "runoff_coefficient": flat(np.round(balance["runoff_coefficient"], 4)),
            "surface_runoff_mm": flat(np.round(balance["surface_runoff"], 3)),
            "infiltration_mm": flat(np.round(balance["infiltration"], 3)),
            "infiltration_excess_mm": flat(
                np.round(balance["infiltration_excess"], 3),
            ),
            "total_runoff_mm": flat(np.round(runoff_total, 3)),
            "antecedent_precipitation_3d": flat(np.round(ap_3, 3)),
            "antecedent_precipitation_7d": flat(np.round(ap_7, 3)),
            "antecedent_precipitation_30d": flat(np.round(ap_30, 3)),
            "saturation_persistence": flat(np.round(sat_persist, 4)),
            "antecedent_wetness_index": flat(np.round(awi, 4)),
            "water_input_1d": flat(np.round(window_map.get(1, nan_series), 3)),
            "water_input_3d": flat(np.round(window_map.get(3, nan_series), 3)),
            "water_input_7d": flat(np.round(window_map.get(7, nan_series), 3)),
            "peak_water_input_7d": flat(np.round(peak, 3)),
            "burst_intensity": flat(np.round(burst, 4)),
            "topographic_wetness_index": flat(np.round(twi, 4)),
            "relief_position": flat(np.round(relief, 4)),
            "flow_concentration_mm": flat(np.round(flow_conc, 3)),
            "ponding_proxy_mm": flat(np.round(ponding, 3)),
            "shallow_groundwater_proxy": flat(np.round(groundwater, 4)),
            "inundation_susceptibility": flat(np.round(susceptibility, 4)),
            "flood_favorability": flat(np.round(favorability, 4)),
            "chronic_flood_functional": flat(np.round(chronic, 4)),
            "flood_climatology_mean": flat(np.round(clim_mean_ts, 6)),
            "flood_anomaly": flat(np.round(anom, 6)),
            "flood_percentile": flat(np.round(pct, 2)),
            "coverage_flag": flat(coverage).astype(bool),
            "_cell_rank": np.repeat(
                met["_cell_rank"].to_numpy()[block.row_index[:, 0]], n_days,
            ),
        })

    def _apply_global_normalization(self, result: pd.DataFrame) -> pd.DataFrame:
        result["_runoff_n"] = kernels.min_max_normalize(
            result["total_runoff_mm"].values.astype(np.float64),
        )
        result["_ponding_n"] = kernels.min_max_normalize(
            result["ponding_proxy_mm"].values.astype(np.float64),
        )
        return result

    def _compute_hazard_index(self, result: pd.DataFrame) -> pd.DataFrame:
        hi = self.config.hazard_index
        clip = self.config.clipping
        amplification = kernels.rain_on_snow_amplification(
            result["rain_on_snow_support"].values.astype(np.float64),
            max_amplification=self.config.rain_on_snow.max_amplification,
        )
        idx = kernels.flood_hazard_index(
            result["_runoff_n"].values,
            result["burst_intensity"].values.astype(np.float64),
            result["antecedent_wetness_index"].values.astype(np.float64),
            result["inundation_susceptibility"].values.astype(np.float64),
            result["_ponding_n"].values,
            result["shallow_groundwater_proxy"].values.astype(np.float64),
            ros_amplification=amplification,
            w_runoff=hi.w_runoff,
            w_burst=hi.w_burst,
            w_antecedent=hi.w_antecedent,
            w_susceptibility=hi.w_susceptibility,
            w_ponding=hi.w_ponding,
            w_groundwater=hi.w_groundwater,
            scale=hi.sigmoid_scale, center=hi.sigmoid_center,
        )
        result["flood_hazard_index"] = np.round(
            np.clip(idx, clip.index_min, clip.index_max), 6,
        )
        return result.drop(columns=["_runoff_n", "_ponding_n"])
