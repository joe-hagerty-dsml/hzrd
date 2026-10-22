"""Wind loading hazard model pipeline.

Orchestrates the full computation from raw wind observations + support data
through all physics transformations to produce the final hazard output table.

After the foundation-first refactor (Phase 3a), the pipeline expects its
``support_df`` to be sourced from the joined Level 2 foundation tables
(documented per column in :meth:`WindHazardPipeline._build_support_lookup`).
The wind hazard no longer recomputes any env-physics primitives that
have a canonical implementation in the foundation layer; see
``hazards/wind/kernels.py`` for the delegate map.

Sub-daily input
---------------
The model is written for hourly wind and shipped reading daily gridMET.
Two things were needed to let it read the hourly ASOS observations in
:mod:`hazard_platform.sources.asos`, and both were latent traps rather
than missing features:

1. Every Section 8 operator windows by ROW COUNT, so ``window=7`` means a
   week only while the input is daily. The window is now stated in days
   and converted through :class:`~hazard_platform.hazards.wind.config.CadenceConfig`,
   and the declared cadence is checked against the panel's actual spacing
   because a 24x window error produces a perfectly plausible number.
2. The gust was SYNTHESIZED - ``clip(gust_factor, 1.1, 2.0) * V`` off a
   per-cell constant. A caller naming ``config.gust.measured_column``
   gets the observed gust used directly, with the ratio it implies
   reported rather than clipped.
3. Section 2's percentile outlier clip discarded a fixed FRACTION OF
   SAMPLES, so the finer the cadence the more real weather it destroyed -
   it ate a three-hour squall entirely. See ``_outlier_percentiles``.

A daily run is bitwise unchanged by all of this.
"""

from __future__ import annotations

import datetime
import logging
import uuid

import numpy as np
import pandas as pd
from hazard_platform.foundation.numerics import kernels as _numerics
from hazard_platform.foundation.temporal import panels as _panels
from hazard_platform.foundation.terrain import kernels as _terrain_kernels
from hazard_platform.foundation.uncertainty.confidence import default_hazard_confidence

from hazard_platform.hazards.wind.config import WindHazardModelConfig
from hazard_platform.hazards.wind import kernels

logger = logging.getLogger(__name__)

#: Physical ceiling for a MEASURED gust, above the 113 m/s world record and
#: above the sustained wind's 100 m/s - a gust properly exceeds the
#: sustained wind, so sharing one ceiling would reject real observations.
GUST_CEILING_MPS = 150.0


class WindHazardPipeline:
    """Orchestrates the wind loading hazard model computation.

    Executes the complete physics pipeline on per-cell time series:
    1. Data quality validation (Section 2)
    2. Terrain + roughness adjustment (Section 3)
    3. Coastal amplification (Section 4)
    4. Gust modeling (Section 5)
    5. Dynamic pressure (Section 6)
    6. Vector decomposition (Section 7)
    7. Temporal operators (Section 8)
    8. Extreme event detection (Section 9)
    9. Variability + persistence (Section 10)
    10. Spatial smoothing (Section 11)
    11. Climatology (Section 12)
    12. Anomaly (Section 13)
    13. Normalization (Section 14)
    14. Fatigue functional (Section 15)
    15. Hazard index (Section 16)

    Args:
        config: Wind hazard model configuration.
    """

    def __init__(self, config: WindHazardModelConfig | None = None) -> None:
        self.config = config or WindHazardModelConfig()
        self.run_id = str(uuid.uuid4())

    def run(
        self,
        wind_df: pd.DataFrame,
        support_df: pd.DataFrame,
        neighbor_weights: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """Execute the full wind hazard pipeline.

        Args:
            wind_df: Wind observation DataFrame with columns:
                h3_index_res9, timestamp, wind_speed_mps, wind_direction_deg,
                plus the column named by ``config.gust.measured_column`` if
                a MEASURED gust is being supplied in place of the
                synthesized one. Records must be evenly spaced at the
                cadence declared in ``config.cadence.samples_per_day``.
            support_df: Wind source-support DataFrame with columns:
                h3_index_res9, z0_m, slope_deg, distance_to_coast_km,
                marine_exposure, gust_factor.
            neighbor_weights: Optional neighbor weight table for spatial
                smoothing (h3_index, neighbor_index, weight).

        Returns:
            Complete hazard output DataFrame matching the grid_daily_wind schema.
        """
        logger.info("Starting wind hazard pipeline (run_id=%s)", self.run_id)
        cfg = self.config

        # Build cell-level support lookup
        if len(wind_df) == 0:
            logger.warning("No results produced")
            return pd.DataFrame()
        measured = cfg.gust.measured_column
        if measured is not None and measured not in wind_df.columns:
            raise ValueError(
                f"config.gust.measured_column names {measured!r} but the "
                f"wind frame has {sorted(wind_df.columns)}. Falling back to "
                "the synthesized gust here would answer a request for "
                "measured data with modelled data and report no difference."
            )
        support_lookup = self._build_support_lookup(support_df)
        # Wind is keyed on timestamp rather than date.
        wind = _panels.sort_for_panels(wind_df, date_col="timestamp")
        blocks = _panels.build_cell_panels(
            wind,
            date_col="timestamp",
            max_cells_per_panel=cfg.execution.max_cells_per_panel,
            keep_cells=support_lookup,
        )
        if not blocks:
            logger.warning("No results produced")
            return pd.DataFrame()
        logger.info(
            "Processing %d cells in %d panel(s)",
            sum(b.n_cells for b in blocks), len(blocks),
        )
        # Pre-flight only: the result is discarded and recomputed per
        # panel. The point is that a cadence mismatch raises HERE, before
        # the first panel is processed, rather than part-way through a long
        # run - and that it raises for every panel, not just the first,
        # since ragged coverage can put a differently-spaced block second.
        for block in blocks:
            self._resolve_cadence(block)

        all_results = [
            self._process_panel(block, wind, support_lookup) for block in blocks
        ]
        result = (
            all_results[0]
            if len(all_results) == 1
            else _panels.restore_panel_order(
                pd.concat(all_results, ignore_index=True),
            )
        )
        if len(all_results) == 1:
            result = result.drop(columns=["_panel_cell_rank"])

        # Section 11 — Spatial smoothing
        if neighbor_weights is not None and len(neighbor_weights) > 0:
            result = self._apply_smoothing(result, neighbor_weights)

        # Section 14 — Global normalization (across all cells/times)
        result = self._apply_global_normalization(result)

        # Section 16 — Hazard index
        result = self._compute_hazard_index(result)

        # Add metadata
        result["model_version"] = cfg.model_version
        result["config_version"] = "1.0"
        result["run_id"] = self.run_id
        result["processing_timestamp"] = pd.Timestamp.now()
        # Phase 4e: foundation-wired confidence score.
        coverage = (
            result["coverage_flag"].fillna(False).astype(bool).to_numpy()
            if "coverage_flag" in result.columns
            else __import__("numpy").ones(len(result), dtype=bool)
        )
        result["confidence_score"] = default_hazard_confidence(coverage)

        logger.info("Pipeline complete: %d output rows", len(result))
        return result

    def _window_rows(self, days: float, samples_per_day: float) -> int:
        """Rows spanning ``days`` at this panel's cadence, at least one.

        At one sample per day this is the row count the pipeline used to
        hard-code, so daily input is unchanged.
        """
        return max(1, round(days * samples_per_day))

    def _outlier_percentiles(self, samples_per_day: float) -> tuple[float, float]:
        """Section 2's clip bounds, rescaled to mean the same at any cadence.

        This is the subtlest part of reading sub-daily wind, and it was
        found by measurement rather than reasoning: fed an hourly series
        containing a three-hour squall, the pipeline returned a peak gust
        LOWER than the daily mean of the same weather. The clip was eating
        the squall.

        A fixed 99th percentile removes a fixed FRACTION OF SAMPLES, and the
        fraction of samples a fixed-duration event occupies shrinks as the
        cadence gets finer. A one-day storm in a 100-day daily record sits
        at the 99th percentile and survives; the same storm's three worst
        hours are 0.9 % of a fortnight of hourly records and are clipped
        away as outliers. The finer the input, the more real weather the
        quality filter destroys - which would have quietly removed the
        extremes that sub-daily observation exists to capture, and made
        hourly data look worthless in validation.

        So the bound is converted from a fraction of samples to a fraction
        of DAYS: clipping the top 1 % of a daily record becomes clipping
        the top ``1/24`` % of an hourly one, which is the same duration of
        weather either way. At one sample per day the arithmetic is a
        division by 1.0 and the bounds are unchanged.

        Note what this is NOT doing. Genuine instrument faults are caught by
        :func:`kernels.validate_wind_speed`'s physical ceiling, which is a
        speed no anemometer should report and is cadence-independent. The
        percentile clip was never the instrument check; treating it as one
        is what made it safe to apply to a fraction of samples.
        """
        cfg = self.config
        low = cfg.outlier_percentile_low / samples_per_day
        high = 100.0 - (100.0 - cfg.outlier_percentile_high) / samples_per_day
        return low, high

    @staticmethod
    def _measure_cadence(panel: _panels.CellPanel) -> float | None:
        """Records per day implied by the panel's own time axis.

        ``None`` when the axis is too short to have a spacing.

        The MEDIAN spacing is the statistic, not the mean: a station with a
        fortnight-long outage has a mean spacing no real cadence matches,
        while its median is still hourly.

        The spacing is taken through ``np.timedelta64`` rather than from
        ``asi8``, and that is not a style choice. ``asi8`` is in the index's
        own RESOLUTION, and a frame built from Python ``datetime`` objects
        lands on ``datetime64[us]`` while one from ``pd.date_range`` lands
        on ``datetime64[ns]``. Dividing ``asi8`` by 1e9 is therefore right
        for one and 1000x wrong for the other - which it was here, reporting
        a 6-hourly fixture as 22-second data.
        """
        if panel.n_days < 2:
            return None
        spacing_s = np.diff(panel.dates.to_numpy()) / np.timedelta64(1, "s")
        median_s = float(np.median(spacing_s))
        if median_s <= 0:
            raise ValueError(
                "wind input has a non-increasing time axis: median spacing "
                f"{median_s} s. Records must be sorted and de-duplicated "
                "per cell before the pipeline sees them."
            )
        return 86400.0 / median_s

    def _resolve_cadence(self, panel: _panels.CellPanel) -> float:
        """This panel's records-per-day: inferred, or declared and checked.

        A declared cadence that does not match the data is the failure this
        exists to prevent. Every Section 8 operator windows by row count, so
        hourly records under a daily declaration turn every ``_7d`` column
        into a 7-HOUR window and nothing downstream notices: the index stays
        in [0, 1] and the column keeps its name.
        """
        measured = self._measure_cadence(panel)
        declared = self.config.cadence.samples_per_day
        if declared is None:
            if measured is None:
                return 1.0
            return measured
        if (
            self.config.cadence.verify_against_data
            and measured is not None
            and abs(measured - declared) > self.config.cadence.tolerance * declared
        ):
            raise ValueError(
                f"wind input cadence is {measured:.4g} records/day but "
                f"config.cadence.samples_per_day declares {declared:.4g}. "
                "Every Section 8 window is a row count, so running on this "
                "would rescale all five temporal terms by "
                f"{measured / declared:.3g}x while keeping their '_"
                f"{self.config.temporal.index_window_days}d' names. Set "
                "samples_per_day to match the input (1 for daily gridMET, "
                "24 for hourly ASOS), leave it None to infer, or resample."
            )
        return declared

    def _build_support_lookup(
        self, support_df: pd.DataFrame,
    ) -> dict[str, dict[str, float]]:
        """Build a cell-keyed lookup from the support DataFrame.

        ``support_df`` should be the result of joining the Level 2
        foundation static tables for each cell, with these columns:

        =============================== ================================================
        Column                          Foundation source
        =============================== ================================================
        ``z0_m``                        ``foundation.grid_static_roughness_length.z0_m``
        ``slope_deg``                   ``foundation.grid_static_terrain_slope.slope_deg``
        ``distance_to_coast_km``        ``foundation.grid_static_coastal_exposure.distance_to_coast_km``
        ``coastal_exposure``            ``foundation.grid_static_coastal_exposure.coastal_exposure``  (preferred)
        ``marine_exposure`` *(legacy)*  Deprecated alias for ``coastal_exposure``; kept for backward compat.
        ``gust_factor``                 Wind feature support (asset-specific, not env physics).
        =============================== ================================================

        When ``coastal_exposure`` is provided, it is used directly and the
        wind kernel's ``marine_exposure`` is NOT invoked — preventing
        duplicate physics. When only ``distance_to_coast_km`` is provided,
        the wind kernel falls back to the foundation-delegated computation.
        """
        lookup: dict[str, dict[str, float]] = {}
        for _, row in support_df.iterrows():
            cell = row["h3_index_res9"]
            # Prefer foundation coastal_exposure; fall back to legacy marine_exposure
            # column; finally derive from distance_to_coast_km via the wind kernel
            # (which delegates to terrain.coastal_exposure).
            if "coastal_exposure" in row.index and pd.notna(row.get("coastal_exposure")):
                m_exposure = float(row["coastal_exposure"])
            elif "marine_exposure" in row.index and pd.notna(row.get("marine_exposure")):
                m_exposure = float(row["marine_exposure"])
            else:
                m_exposure = float(
                    kernels.marine_exposure(
                        np.array([float(row.get("distance_to_coast_km", 50.0) or 50.0)]),
                        lambda_decay=self.config.coastal.lambda_decay,
                    )[0]
                )
            lookup[cell] = {
                "z0_m": float(row.get("z0_m", 0.1) or 0.1),
                "slope_deg": float(row.get("slope_deg", 0.0) or 0.0),
                "distance_to_coast_km": float(row.get("distance_to_coast_km", 50.0) or 50.0),
                "marine_exposure": m_exposure,
                # NaN, not a default bearing. A default would silently
                # place the coast in a fixed direction and gate every
                # cell against it; NaN means "unknown" and is handled
                # explicitly and loudly in _process_panel.
                "coast_bearing_deg": self._coast_bearing(row),
                # NaN when absent, never 0.0: a zero TPI is a real and
                # specific statement ("uniform slope, no speed-up"), so
                # defaulting to it would silently cancel the slope term
                # everywhere instead of admitting the input is missing.
                "tpi_m": float(
                    row[self.config.terrain.tpi_column]
                ) if (
                    self.config.terrain.tpi_column in row.index
                    and pd.notna(row.get(self.config.terrain.tpi_column))
                ) else float("nan"),
                "gust_factor": float(row.get("gust_factor", 1.5) or 1.5),
                "grid_cell_id": row.get("grid_cell_id", ""),
                "h3_res7": row.get("h3_res7", ""),
                "h3_res8": row.get("h3_res8", ""),
                "centroid_lat": float(row.get("centroid_lat", 0.0) or 0.0),
                "centroid_lon": float(row.get("centroid_lon", 0.0) or 0.0),
            }
        return lookup

    @staticmethod
    def _coast_bearing(row: pd.Series) -> float:
        """Bearing from the cell TO the nearest coast, or NaN if unknown.

        Accepts either the canonical ``nearest_coast_bearing_deg`` or the
        shorter ``coast_bearing_deg`` the sensitivity harnesses use. A
        missing value is NaN rather than a number: a default bearing would
        put the coast in a fixed direction for every cell and gate the
        wind against it, which is a wrong answer wearing the clothes of a
        right one.
        """
        for name in ("nearest_coast_bearing_deg", "coast_bearing_deg"):
            if name in row.index and pd.notna(row.get(name)):
                return float(row[name])
        return float("nan")

    def _process_panel(
        self,
        panel: _panels.CellPanel,
        wind: pd.DataFrame,
        support_lookup: dict[str, dict[str, float]],
    ) -> pd.DataFrame:
        """Run every section for a whole ``(n_cells, n_days)`` panel.

        Each kernel below is the call the per-cell version made, handed a
        2-D panel instead of a 1-D series. Two need care:
        ``clip_outliers`` takes ``axis=-1`` so each cell clips against
        its own percentiles rather than the panel's, and
        ``directional_persistence`` stays a per-row loop because
        vectorizing its windowed mean over the time axis would perturb
        the result by ~1 ULP - see the kernel's docstring.
        """
        cfg = self.config
        n_cells, n_days = panel.n_cells, panel.n_days
        support = [support_lookup[c] for c in panel.cells]

        def per_cell(key: str, default: float = 0.0) -> np.ndarray:
            return np.array(
                [float(s.get(key, default)) for s in support], dtype=np.float64,
            )

        # Resolved up front: Section 2's outlier clip needs it as much as
        # Section 8's windows do. See _outlier_percentiles.
        per_day = self._resolve_cadence(panel)
        p_low, p_high = self._outlier_percentiles(per_day)

        # Extract arrays
        v_raw = panel.gather(wind["wind_speed_mps"].to_numpy(dtype=np.float64))
        theta_deg = panel.gather(
            wind["wind_direction_deg"].to_numpy(dtype=np.float64),
        )
        measured = cfg.gust.measured_column
        gust_raw = (
            panel.gather(wind[measured].to_numpy(dtype=np.float64))
            if measured is not None
            else None
        )

        # --- Section 2: Validation ---
        v_clean, coverage = kernels.validate_wind_speed(v_raw, v_max=100.0)
        theta_clean = kernels.validate_wind_direction(theta_deg)
        v_clipped = kernels.clip_outliers(v_clean, p_low, p_high, axis=-1)
        theta_rad = kernels.direction_to_radians(theta_clean)
        if gust_raw is not None:
            # A higher physical ceiling than the sustained wind's 100 m/s,
            # because a gust legitimately exceeds the sustained wind it is
            # measured against. 150 m/s is above the highest surface gust
            # ever recorded (113 m/s, Barrow Island 1996), so it rejects
            # instrument faults without rejecting weather.
            gust_clean, gust_coverage = kernels.validate_wind_speed(
                gust_raw, v_max=GUST_CEILING_MPS,
            )
            gust_clipped = kernels.clip_outliers(
                gust_clean, p_low, p_high, axis=-1,
            )
            # A cell-sample is covered only if BOTH speeds are usable, since
            # the gust is what the pressure term is now computed from.
            coverage = coverage & gust_coverage

        # --- Section 3: Terrain adjustment ---
        z0 = per_cell("z0_m")
        slope_rad = np.radians(per_cell("slope_deg"))

        f_r = kernels.roughness_factor(
            z0, cfg.terrain.z_ref_m, cfg.terrain.z0_reference_m,
            cfg.terrain.blending_height_m,
            cfg.terrain.z0_min, cfg.terrain.z0_max,
        )
        # Speed-up belongs at crests, not on any steep ground. Where the
        # topographic position is unknown the weight falls back to 1.0 -
        # every slope treated as a crest, the conservative reading - and
        # that fallback WARNS.
        tpi = per_cell("tpi_m", float("nan"))
        no_position = np.isnan(tpi)
        sloped = no_position & (slope_rad[:, 0] > 1e-6) if slope_rad.ndim > 1 \
            else no_position & (slope_rad > 1e-6)
        if sloped.any():
            logger.warning(
                "wind topographic speed-up: %d of %d sloped cell(s) have no "
                "%s, so every slope is treated as a CREST. Measured on real "
                "terrain about half of all cells sit in a hollow, where the "
                "flow is sheltered rather than accelerated. Supply %s in the "
                "support frame to gate it on position.",
                int(sloped.sum()), n_cells, cfg.terrain.tpi_column,
                cfg.terrain.tpi_column,
            )
        position = np.where(
            no_position, 1.0,
            kernels.topographic_position_weight(
                np.nan_to_num(tpi, nan=0.0), cfg.terrain.tpi_reference_m,
            ),
        )
        f_s = kernels.slope_factor(
            slope_rad, cfg.terrain.gamma, cfg.terrain.f_s_max,
            position, cfg.terrain.f_s_min,
        )
        f_e = kernels.exposure_factor(
            f_r, f_s, cfg.terrain.f_e_min, cfg.terrain.f_e_max,
        )
        v1 = kernels.terrain_adjusted_speed(v_clipped, f_e[:, None])

        # --- Section 4: Coastal amplification ---
        # The marine fetch bonus belongs only to air that arrived off the
        # water. Where the coast bearing is unknown the alignment falls
        # back to 1.0 - every wind treated as onshore, the conservative
        # reading - and that fallback WARNS, because assuming the worst
        # case silently is still assuming.
        m_exposure = per_cell("marine_exposure")
        coast_bearing = per_cell("coast_bearing_deg", float("nan"))
        unknown = np.isnan(coast_bearing)
        acting = unknown & (cfg.coastal.alpha * m_exposure > 1e-9)
        if acting.any():
            logger.warning(
                "wind coastal amplification: %d of %d cell(s) have no "
                "coast bearing but a marine exposure that amplifies (max "
                "%.3f). Every wind on those cells is treated as ONSHORE, "
                "which overstates the amplification for roughly half the "
                "wind rose. Supply nearest_coast_bearing_deg in the "
                "support frame to gate it on direction.",
                int(acting.sum()), n_cells, float(m_exposure[acting].max()),
            )
        alignment = _terrain_kernels.onshore_alignment(
            theta_clean, coast_bearing[:, None],
            exponent=cfg.coastal.onshore_exponent,
        )
        # Unknown bearing, or a direction we never observed, means we
        # cannot say the wind was offshore - so do not reduce it.
        blind = unknown[:, None] | np.isnan(theta_clean)
        alignment = np.where(blind, 1.0, alignment)
        # A NaN direction disables the gate just as completely as a missing
        # bearing does, and it would otherwise do so without saying
        # anything - the quiet half of the same fallback.
        acts = (cfg.coastal.alpha * m_exposure > 1e-9)[:, None]
        direction_blind = int(
            (np.isnan(theta_clean) & ~unknown[:, None] & acts).sum()
        )
        if direction_blind:
            logger.warning(
                "wind coastal amplification: %d row(s) have a coast bearing "
                "and a marine exposure but NO wind direction, so the "
                "onshore gate cannot act on them and they are amplified as "
                "if onshore. A gate that is silently inert looks exactly "
                "like a gate that passed.",
                direction_blind,
            )
        f_c = kernels.coastal_amplification(
            m_exposure[:, None], cfg.coastal.alpha,
            cfg.coastal.f_c_min, cfg.coastal.f_c_max, alignment,
        )
        v2 = kernels.coastal_adjusted_speed(v1, f_c)

        # --- Section 5: Gust ---
        # The synthesized path multiplies the sustained wind by a per-cell
        # constant. Where the gust was MEASURED, the same terrain and coastal
        # factors carry it from the observing site to the cell instead, so
        # the exposure correction is identical and only the gust RATIO
        # changes from assumed to observed.
        #
        # That ratio is deliberately NOT clipped to [g_min, g_max]. An
        # observed ratio of 1.0 means no gust was reported, and forcing it
        # up to g_min would invent one - the mirror of the reader's rule
        # that a blank gust is not a zero. The ratio is reported as
        # ``gust_factor`` so what was assumed and what was measured are
        # distinguishable in the output.
        g = per_cell("gust_factor")
        if gust_raw is None:
            v_g = kernels.gust_speed(
                v2, g[:, None], cfg.gust.g_min, cfg.gust.g_max,
            )
            g_out = np.clip(g, cfg.gust.g_min, cfg.gust.g_max)
        else:
            gust_terrain = kernels.terrain_adjusted_speed(
                gust_clipped, f_e[:, None],
            )
            # f_c is per cell AND per timestep now that it is gated on
            # wind direction, so it needs no broadcast axis here. Adding
            # one silently produced a 3-D array.
            v_g = kernels.coastal_adjusted_speed(gust_terrain, f_c)
            with np.errstate(divide="ignore", invalid="ignore"):
                g_out = np.where(v2 > 0.0, v_g / v2, np.nan)

        # --- Section 6: Dynamic pressure ---
        q = kernels.dynamic_pressure(v_g, cfg.pressure.rho_kg_m3)

        # --- Section 7: Vector decomposition ---
        u, v = kernels.vector_components(v_g, theta_rad)

        # --- Section 8: Temporal operators ---
        # Stated in days and converted at the configured cadence: on hourly
        # input this is 168 rows, not 7. The column names stay ``_7d``
        # because they still describe seven days.
        w7 = self._window_rows(cfg.temporal.index_window_days, per_day)
        # Accumulating terms are divided by the sample rate so they remain
        # per-DAY quantities at any cadence: an exceedance "count" becomes
        # day-equivalents above threshold rather than a sample tally that
        # reads 24x higher on hourly input. Dividing by 1.0 is exact, so a
        # daily run is bitwise unchanged.

        # Partial windows during spin-up: a plain trailing window is NaN
        # for its first k-1 days, the composite index reads that as zero,
        # and the index then STEPS on the day the window fills.
        q_mean_7 = kernels.rolling_mean_partial(q, w7)
        q_max_7 = kernels.rolling_max_partial(q, w7)
        q_std_7 = kernels.rolling_std_partial(q, w7)
        w_cum = kernels.cumulative_exposure(q) / per_day
        w_k7 = kernels.windowed_cumulative(q, w7) / per_day

        # --- Section 9: Extreme events ---
        i1 = kernels.extreme_indicator(v_g, cfg.extreme.t1_mps)
        i2 = kernels.extreme_indicator(v_g, cfg.extreme.t2_mps)
        e_k7 = kernels.rolling_exceedance_count_partial(i1, w7) / per_day

        # --- Section 10: Variability + persistence ---
        # Not rescaled, and not comparable across cadences either. A std
        # over 168 hourly pressures includes the DIURNAL cycle, which a std
        # over 7 daily means cannot see, so the hourly term measures a
        # strictly larger quantity rather than the same one more finely.
        # That is the intended behaviour - within-day variation is real
        # loading - but it means this term's value is not interpretable
        # against a daily run's, only its RANKING within a run.
        var_7 = q_std_7  # variability = rolling std
        persist_7 = kernels.directional_persistence_panel(theta_rad, w7)

        # --- Section 12/13: Climatology + anomaly ---
        # Every cell in a panel shares one time axis, so the month vector
        # is shared too.
        months = panel.dates.month.to_numpy().astype(np.int32)
        clim_mean = kernels.monthly_climatology_panel(q, months)
        clim_std = kernels.monthly_climatology_std_panel(q, months)
        pct_rank = kernels.empirical_percentile_rank_panel(q)
        anom = kernels.anomaly_panel(q, months, clim_mean)
        anom_norm = kernels.normalized_anomaly_panel(anom, months, clim_std)
        clim_mean_ts = kernels.monthly_climatology_series_panel(clim_mean, months)

        # --- Section 15: Fatigue ---
        fatigue = kernels.fatigue_damage(q, cfg.fatigue.kappa) / per_day

        flat = panel.flatten

        def cell_col(key: str, default: object) -> np.ndarray:
            return np.repeat(
                np.array([s.get(key, default) for s in support]), n_days,
            )

        return pd.DataFrame({
            "h3_index_res9": np.repeat(panel.cells, n_days),
            "grid_cell_id": cell_col("grid_cell_id", ""),
            "h3_res7": cell_col("h3_res7", ""),
            "h3_res8": cell_col("h3_res8", ""),
            "centroid_lat": cell_col("centroid_lat", 0.0),
            "centroid_lon": cell_col("centroid_lon", 0.0),
            "date": np.tile(panel.dates.strftime("%Y-%m-%d").to_numpy(), n_cells),
            "timestamp": np.tile(panel.dates.to_numpy(), n_cells),
            # Raw + adjusted + gust
            "wind_speed_raw_mps": np.round(flat(v_clipped), 4),
            "wind_direction_deg": np.round(flat(theta_clean), 2),
            "wind_speed_terrain_adj_mps": np.round(flat(v1), 4),
            "wind_speed_coastal_adj_mps": np.round(flat(v2), 4),
            "wind_speed_gust_mps": np.round(flat(v_g), 4),
            # Vector
            "wind_u_mps": np.round(flat(u), 4),
            "wind_v_mps": np.round(flat(v), 4),
            # Dynamic pressure
            "dynamic_pressure_pa": np.round(flat(q), 4),
            "dynamic_pressure_smoothed_pa": np.round(flat(q), 4),
            # Factors
            "exposure_factor": flat(f_e),
            "coastal_factor": flat(f_c),
            "gust_factor": flat(g_out),
            # Temporal
            "pressure_rolling_mean_7d": np.round(flat(q_mean_7), 4),
            "pressure_rolling_max_7d": np.round(flat(q_max_7), 4),
            "pressure_rolling_std_7d": np.round(flat(q_std_7), 4),
            # Cumulative
            "cumulative_exposure": np.round(flat(w_cum), 4),
            "windowed_cumulative_7d": np.round(flat(w_k7), 4),
            # Variability + persistence
            "variability_7d": np.round(flat(var_7), 4),
            "directional_persistence_7d": np.round(flat(persist_7), 4),
            # Extreme
            "extreme_t1_indicator": flat(i1),
            "extreme_t2_indicator": flat(i2),
            # 4 dp, not 1: in day-equivalents the hourly resolution is
            # 1/24 = 0.0417, and rounding to 0.1 merged a two-hour
            # exceedance with a three-hour one. Daily values are integers,
            # which round identically at either precision.
            "exceedance_count_7d": np.round(flat(e_k7), 4),
            # Climatology + anomaly
            "climatology_mean_pa": np.round(flat(clim_mean_ts), 4),
            "anomaly_pa": np.round(flat(anom), 4),
            "anomaly_normalized": np.round(flat(anom_norm), 4),
            "percentile_rank": np.round(flat(pct_rank), 2),
            # Fatigue
            "fatigue_damage": np.round(flat(fatigue), 4),
            # Coverage
            "coverage_flag": flat(coverage).astype(bool),
            "_panel_cell_rank": np.repeat(panel.cell_rank, n_days),
        })

    def _apply_smoothing(
        self,
        result: pd.DataFrame,
        neighbor_weights: pd.DataFrame,
    ) -> pd.DataFrame:
        """Apply spatial smoothing to dynamic pressure (Section 11).

        Args:
            result: Full result DataFrame.
            neighbor_weights: Neighbor weight table.

        Returns:
            DataFrame with smoothed pressure column updated.
        """
        logger.info("Applying spatial smoothing")
        from hazard_platform.spatial.smoothing import apply_spatial_smoothing

        # Group by date, smooth dynamic_pressure within each timestep
        dates = result["date"].unique()
        smoothed_frames = []

        for date in dates:
            day_df = result[result["date"] == date].copy()
            if len(day_df) < 2:
                smoothed_frames.append(day_df)
                continue

            smoothed = apply_spatial_smoothing(
                day_df,
                value_cols=["dynamic_pressure_pa"],
                kernel_weights=neighbor_weights,
                h3_col="h3_index_res9",
                self_weight=self.config.smoothing.self_weight,
            )
            day_df["dynamic_pressure_smoothed_pa"] = smoothed["dynamic_pressure_pa"].values
            smoothed_frames.append(day_df)

        return pd.concat(smoothed_frames, ignore_index=True)

    def _apply_global_normalization(self, result: pd.DataFrame) -> pd.DataFrame:
        """Apply min-max normalization across all cells/times (Section 14).

        Adds _norm columns used by the hazard index.

        Args:
            result: Full result DataFrame.

        Returns:
            DataFrame with normalization columns added internally.
        """
        # These columns will be used for hazard index calculation
        # FIXED REFERENCE, not this run's extremes. See
        # foundation.numerics.kernels.normalize_to_reference: min-max made
        # the index a statement about the run rather than the world, so a
        # sheltered county's modest winds normalised to the same value as
        # an exposed county's severe ones.
        result["_q_norm"] = _numerics.normalize_to_reference(
            result["dynamic_pressure_pa"].values.astype(np.float64),
            self.config.normalisation.pressure_reference_pa,
            label="wind dynamic_pressure_pa",
        )
        result["_e_norm"] = kernels.min_max_normalize(
            result["exceedance_count_7d"].values.astype(np.float64)
        )
        result["_var_norm"] = kernels.min_max_normalize(
            result["variability_7d"].values.astype(np.float64)
        )
        result["_w_norm"] = kernels.min_max_normalize(
            result["windowed_cumulative_7d"].values.astype(np.float64)
        )
        result["_d_norm"] = kernels.min_max_normalize(
            result["fatigue_damage"].values.astype(np.float64)
        )
        return result

    def _compute_hazard_index(self, result: pd.DataFrame) -> pd.DataFrame:
        """Compute composite hazard index (Section 16).

        Args:
            result: DataFrame with _norm columns.

        Returns:
            DataFrame with hazard_index column.
        """
        hi_cfg = self.config.hazard_index
        result["hazard_index"] = kernels.hazard_index(
            result["_q_norm"].values,
            result["_e_norm"].values,
            result["_var_norm"].values,
            result["_w_norm"].values,
            result["_d_norm"].values,
            a=hi_cfg.a_pressure,
            b=hi_cfg.b_exceedance,
            c=hi_cfg.c_variability,
            d=hi_cfg.d_cumulative,
            e=hi_cfg.e_fatigue,
        )

        # Drop internal normalization columns
        result = result.drop(
            columns=["_q_norm", "_e_norm", "_var_norm", "_w_norm", "_d_norm"],
        )

        result["hazard_index"] = np.round(result["hazard_index"], 6)
        return result

    def run_forecast(
        self,
        forecast_df: pd.DataFrame,
        support_df: pd.DataFrame,
        neighbor_weights: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """Apply the same pipeline to forecast wind data (Section 17).

        Short-term: q_f(x,t+h) = same pipeline applied to forecast wind.

        Args:
            forecast_df: Forecast DataFrame with h3_index_res9, timestamp,
                forecast_speed_mps (mapped to wind_speed_mps),
                forecast_direction_deg (mapped to wind_direction_deg).
            support_df: Support DataFrame.
            neighbor_weights: Optional neighbor weights.

        Returns:
            Hazard output DataFrame for forecast period.
        """
        # Map forecast columns to observation columns
        col_map = {}
        if "forecast_speed_mps" in forecast_df.columns:
            col_map["forecast_speed_mps"] = "wind_speed_mps"
        if "forecast_direction_deg" in forecast_df.columns:
            col_map["forecast_direction_deg"] = "wind_direction_deg"
        if "forecast_valid_time" in forecast_df.columns:
            col_map["forecast_valid_time"] = "timestamp"

        mapped = forecast_df.rename(columns=col_map)
        return self.run(mapped, support_df, neighbor_weights)
