"""Salt Spray / Marine Aerosol hazard model pipeline.

Foundation-consuming greenfield pipeline (Phase E), and a **support**
model: it takes the Wind hazard's gold output as an input alongside
meteorology, and it emits a chloride deposition field in the units
Atmospheric Corrosion already consumes.

Per-cell daily processing:

1.  Validation
2.  Wind speed / direction from the Wind hazard gold (or met fallback)
3.  Whitecap source function -> aerosol generation
4.  Onshore-alignment gate -> is the wind coming off the water at all
5.  Inland transport, stretched by wind speed and cut by terrain shelter
6.  Dry + wet deposition fluxes
7.  Washoff and the accumulated surface salt load
8.  ESDD + contamination flashover risk (foundation.moisture wetness)
9.  Favorability composite + chronic functional
10. Monthly climatology + anomaly + percentile
11. Composite salt-spray hazard index

Execution model
---------------

Cells are processed as **panels**: arrays of shape ``(n_cells, n_days)``
with time on the last axis, via :mod:`foundation.temporal.panels`. Only
one thing is sequential in time - the accumulated surface salt load - and
it does not couple one cell to another, so it advances every cell in the
panel together, one vectorized step per day.

Why the wind hazard rather than raw met
---------------------------------------

Generation scales as roughly ``U^3.4``, so the model is acutely sensitive
to *which* wind speed it is handed, in both directions. The Wind hazard
has already applied terrain roughness and coastal amplification, which is
the sustained speed actually experienced at the site; feeding raw 2 m met
wind into a 3.4-power law under-predicts coastal cells substantially.

Equally, the Wind hazard's *gust* column is deliberately not used. The
whitecap relation is calibrated on sustained 10 m wind, so a gust inflates
the source by roughly the gust factor cubed - about fivefold at a typical
1.7. Taking the gust because it is the largest available number would
produce whitecap fractions near unity in ordinary storms.

The pipeline falls back to met wind when no wind gold is supplied, and
says so in the log.
"""

from __future__ import annotations

import logging
import uuid

import numpy as np
import pandas as pd

from hazard_platform.foundation.temporal import panels as _panels
from hazard_platform.foundation.terrain import kernels as _terrain_kernels
from hazard_platform.foundation.uncertainty.confidence import default_hazard_confidence
from hazard_platform.hazards import met_columns as _met_columns
from hazard_platform.hazards.gold_cadence import assert_daily_gold
from hazard_platform.hazards.salt_spray import kernels
from hazard_platform.hazards.salt_spray.config import SaltSprayHazardModelConfig
from hazard_platform.hazards.salt_spray.schemas import HAZARD_DAILY_SALT_SPRAY

logger = logging.getLogger(__name__)

_STRING_SUPPORT_COLUMNS = {
    "grid_cell_id": "",
    "h3_res7": "",
    "h3_res8": "",
}

# Preference order for the wind speed taken from the Wind hazard gold.
#
# SUSTAINED speed, deliberately not the gust. The Monahan &
# O'Muircheartaigh whitecap relation is calibrated against sustained 10 m
# wind, and feeding a gust into a 3.4-power law overestimates the source
# by the gust factor cubed - a 1.7 gust factor inflates generation about
# fivefold. The site adjustments (terrain roughness, coastal
# amplification) are wanted; the gust multiplier is not.
_WIND_SPEED_COLUMNS = (
    "wind_speed_coastal_adj_mps",
    "wind_speed_terrain_adj_mps",
    "wind_speed_raw_mps",
)

#: The wind the WHITECAP LAW sees, which is a different wind.
#:
#: Monahan's relation describes breaking waves on the open sea. The columns
#: above are the wind AT THE RECEPTOR CELL, carrying that cell's terrain
#: roughness - and on the 180-cell NADP transect, whose median cell is 78 km
#: inland, that correction takes the median wind from 4.20 m/s to 3.27 m/s.
#: The whitecap threshold is 3.0 m/s and generation goes as U^3.41, so the
#: shipped chain produced a median ``whitecap_fraction`` of EXACTLY ZERO:
#: more than half of all cell-days generated no salt at all, and the
#: measured total flux sat at 0.028 of TDep's.
#:
#: Forest roughness has no bearing on whether waves break a hundred
#: kilometres offshore. This is the same error as feeding the source term
#: the within-cell water fraction: a source-region quantity measured at the
#: receptor. Generation reads the OPEN-EXPOSURE wind; deposition velocity
#: and transport still read the site wind, because those do act at the cell.
_GENERATION_WIND_COLUMNS = (
    "wind_speed_raw_mps",
    "wind_speed_terrain_adj_mps",
    "wind_speed_coastal_adj_mps",
)


class SaltSprayHazardPipeline:
    """Orchestrates the Salt Spray model on per-cell daily data."""

    def __init__(self, config: SaltSprayHazardModelConfig | None = None) -> None:
        self.config = config or SaltSprayHazardModelConfig()
        self.run_id = str(uuid.uuid4())

    # ------------------------------------------------------------------ run

    def run(
        self,
        met_df: pd.DataFrame,
        support_df: pd.DataFrame,
        wind_gold_df: pd.DataFrame | None = None,
        source_forcing: str = "historical",
    ) -> pd.DataFrame:
        """Execute the Salt Spray pipeline.

        Args:
            met_df: Daily meteorology with ``h3_index_res9``, ``date``,
                ``temperature_min_c``, ``temperature_max_c``,
                ``precipitation_mm`` and optionally
                ``relative_humidity_pct``, ``wind_speed_mps``,
                ``wind_direction_deg``, ``radiation_wm2``.
            support_df: Per-cell support with ``h3_index_res9``,
                ``grid_cell_id``, ``h3_res7``, ``h3_res8``,
                ``centroid_lat``, ``centroid_lon``, and optionally
                ``distance_to_coast_km``, ``coast_bearing_deg``,
                ``fetch_km``, ``open_water_fraction``, ``wind_exposure``,
                ``canopy_fraction``. Missing columns fall back to config
                defaults.
            wind_gold_df: Optional ``gold.grid_daily_wind`` output. When
                supplied, the site-adjusted *sustained* speed and wind
                direction are taken from it - which matters because
                generation goes as roughly ``U^3.4``. The gust column is
                deliberately not used; see ``_WIND_SPEED_COLUMNS``. When
                absent the model falls back to the raw met wind and logs
                that it did.
            source_forcing: Provenance label.

        Returns:
            DataFrame matching ``gold.grid_daily_salt_spray``.
        """
        logger.info("Starting salt spray pipeline (run_id=%s)", self.run_id)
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
        wind = self._align_wind(met, wind_gold_df)

        results = [
            self._process_panel(block, met, support_lookup, wind)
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

        # Emit columns in registered-schema order so the frame can be
        # handed to Spark against gold.grid_daily_salt_spray without a
        # reorder.
        result = result[[f.name for f in HAZARD_DAILY_SALT_SPRAY.fields]]

        logger.info("Salt spray pipeline complete: %d rows", len(result))
        return result

    # ------------------------------------------------------- input assembly

    def _build_support_lookup(self, support_df: pd.DataFrame) -> dict[str, dict]:
        """Per-cell support as a dict keyed by cell id."""
        cfg = self.config
        numeric_defaults = {
            "centroid_lat": 0.0,
            "centroid_lon": 0.0,
            "distance_to_coast_km": cfg.transport.default_distance_to_coast_km,
            "coast_bearing_deg": cfg.transport.default_coast_bearing_deg,
            "fetch_km": cfg.generation.default_fetch_km,
            "open_water_fraction": cfg.generation.default_open_water_fraction,
            "wind_exposure": cfg.transport.default_wind_exposure,
            "canopy_fraction": cfg.surface.default_canopy_fraction,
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

    def _align_wind(
        self, met: pd.DataFrame, wind_gold_df: pd.DataFrame | None,
    ) -> dict | None:
        """Join the wind hazard gold onto the panel-sorted met frame.

        Returns ``None`` when nothing usable was supplied, in which case
        the caller falls back to met wind. Otherwise the dict carries flat
        ``speed`` / ``direction`` arrays aligned to ``met`` plus the set of
        cells actually covered, so a run can mix cells that have wind gold
        with cells that do not.
        """
        if wind_gold_df is None or len(wind_gold_df) == 0:
            logger.info(
                "No wind hazard gold supplied; falling back to met wind. "
                "Generation scales as ~U^3.4, so site-adjusted gust speed "
                "gives materially different results.",
            )
            return None
        speed_col = next(
            (c for c in _WIND_SPEED_COLUMNS if c in wind_gold_df.columns), None,
        )
        gen_col = next(
            (c for c in _GENERATION_WIND_COLUMNS if c in wind_gold_df.columns),
            None,
        )
        if speed_col is None:
            logger.warning(
                "Wind gold has none of %s; falling back to met wind",
                list(_WIND_SPEED_COLUMNS),
            )
            return None
        logger.info(
            "Using wind hazard gold column %r at the cell, %r for generation",
            speed_col, gen_col,
        )

        # The wind hazard can now be run at sub-daily cadence, and the
        # join below keeps one row per cell-day - whichever sorts first.
        # See hazards/gold_cadence for why this refuses rather than
        # aggregating on the caller's behalf.
        assert_daily_gold(wind_gold_df, source="wind hazard gold")

        wind = wind_gold_df.copy()
        wind["date"] = pd.to_datetime(wind["date"])
        keys = ["h3_index_res9", "date"]
        joined = met[keys].merge(
            wind.drop_duplicates(subset=keys), on=keys, how="left",
        )
        n = len(met)
        speed = np.nan_to_num(
            joined[speed_col].to_numpy(dtype=np.float64), nan=0.0,
        )
        direction = (
            np.nan_to_num(
                joined["wind_direction_deg"].to_numpy(dtype=np.float64), nan=0.0,
            )
            if "wind_direction_deg" in joined.columns
            else np.zeros(n, dtype=np.float64)
        )
        generation = (
            np.nan_to_num(
                joined[gen_col].to_numpy(dtype=np.float64), nan=0.0,
            )
            if gen_col is not None
            else speed
        )
        return {
            "speed": speed,
            "generation_speed": generation,
            "direction": direction,
            "cells": set(wind["h3_index_res9"].unique()),
        }

    # --------------------------------------------------------- panel physics

    def _process_panel(
        self,
        panel: _panels.CellPanel,
        met: pd.DataFrame,
        support_lookup: dict[str, dict],
        wind: dict | None,
    ) -> pd.DataFrame:
        """Run every section for a whole ``(n_cells, n_days)`` panel."""
        cfg = self.config
        n_cells, n_days = panel.n_cells, panel.n_days
        shape = (n_cells, n_days)
        support = [support_lookup[c] for c in panel.cells]

        def _met(
            name: str | tuple[str, ...], default: float,
        ) -> np.ndarray:
            """Fetch a met column, accepting a canonical-first alias tuple.

            The fallback to ``default`` is silent by design - not every caller
            supplies every optional input - which is precisely why the NAME
            must be resolved through :mod:`hazards.met_columns` rather than
            hard-coded here. See that module for the humidity defect this
            resolution fixes.
            """
            resolved = _met_columns.first_present(name, met.columns)
            if resolved is not None:
                return panel.gather(met[resolved].to_numpy(dtype=np.float64))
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
        precip = kernels.validate_precipitation(
            _met("precipitation_mm", 0.0), v.precip_max_mm,
        )
        rh = np.clip(
            np.nan_to_num(_met(_met_columns.RELATIVE_HUMIDITY, 75.0), nan=75.0), 0.0, 100.0,
        )
        radiation = np.clip(
            np.nan_to_num(_met("radiation_wm2", 180.0), nan=180.0),
            0.0, v.radiation_max_wm2,
        )
        coverage = ~np.isnan(t_min)
        t_mean = kernels.mean_temperature(t_min, t_max)

        # --- Section 2: Wind, preferring the wind hazard gold ---------
        met_speed = np.clip(
            np.nan_to_num(_met("wind_speed_mps", 4.0), nan=4.0), 0.0, v.wind_max_mps,
        )
        met_direction = np.nan_to_num(_met("wind_direction_deg", 180.0), nan=180.0)
        if wind is None:
            wind_speed, wind_direction = met_speed, met_direction
            generation_wind = met_speed
        else:
            has_gold = np.array(
                [c in wind["cells"] for c in panel.cells], dtype=bool,
            )[:, None]
            wind_speed = np.clip(
                np.where(has_gold, panel.gather(wind["speed"]), met_speed),
                0.0, v.wind_max_mps,
            )
            wind_direction = np.where(
                has_gold, panel.gather(wind["direction"]), met_direction,
            )
            # The OPEN-EXPOSURE wind, for the whitecap law only. See
            # ``_GENERATION_WIND_COLUMNS``: the receptor's terrain
            # roughness does not decide whether waves break offshore, and
            # applying it drove the median whitecap fraction to zero.
            generation_wind = np.clip(
                np.where(
                    has_gold,
                    panel.gather(wind["generation_speed"]),
                    met_speed,
                ),
                0.0, v.wind_max_mps,
            )

        # --- Section 3: Generation ------------------------------------
        gen = cfg.generation
        whitecap = kernels.whitecap_fraction(
            generation_wind * gen.marine_wind_ratio,
            coefficient=gen.whitecap_coefficient,
            exponent=gen.whitecap_exponent,
            threshold_mps=gen.whitecap_threshold_mps,
        )
        alignment = kernels.onshore_alignment(
            wind_direction,
            np.broadcast_to(per_cell("coast_bearing_deg"), shape),
            exponent=gen.onshore_exponent,
        )
        # THE WATER UPWIND, not the water inside the hexagon. The support
        # frame's ``open_water_fraction`` is the NLCD class-11 share of the
        # cell itself, and feeding that to a NECESSARY factor zeroed the
        # whole chain - concentration, all three fluxes, surface load,
        # ESDD, every chloride, flashover risk - on any cell without a pond
        # in it. Measured on 60 real Rhode Island cells: 44 of them, at
        # ocean distances of 0.53 to 1.42 km. The measured ocean distance
        # is the right evidence and it is already read below for transport.
        upwind_water = _terrain_kernels.upwind_open_water_fraction(
            per_cell("distance_to_coast_km")[:, 0],
            per_cell("open_water_fraction")[:, 0],
        )
        source = kernels.source_strength(
            whitecap,
            alignment,
            np.broadcast_to(upwind_water[:, None], shape),
            fetch_km=np.broadcast_to(per_cell("fetch_km"), shape),
            fetch_reference_km=gen.fetch_reference_km,
            whitecap_reference=float(
                kernels.whitecap_fraction(
                    np.array([gen.whitecap_reference_mps]),
                    coefficient=gen.whitecap_coefficient,
                    exponent=gen.whitecap_exponent,
                    threshold_mps=gen.whitecap_threshold_mps,
                )[0],
            ),
        )

        # --- Section 4: Transport ------------------------------------
        tr = cfg.transport
        # THE PATH'S WIND, not the receptor's. The decay length describes
        # how far aerosol is carried from the coast to this cell, so it is
        # a property of the journey; the receptor's own canopy roughness
        # did not slow the air down over the eighty kilometres before it.
        # Using the site wind made a sheltered cell have a SHORTER decay
        # length, which is backwards - shelter already reduces what
        # arrives, through the shelter factor below, so charging it twice
        # steepened the gradient. Measured: modelled decay 62.0 km against
        # an observed 103.5, with the open wind 65.9. The open-exposure
        # wind is the same one generation reads, before the marine ratio,
        # because this transport happens over land.
        decay_length = kernels.transport_decay_length_km(
            generation_wind,
            base_length_km=tr.base_length_km,
            wind_reference_mps=tr.wind_reference_mps,
        )
        shelter = kernels.wind_shelter(per_cell("wind_exposure")[:, 0])
        distance = per_cell("distance_to_coast_km")
        concentration = kernels.airborne_concentration(
            source,
            np.broadcast_to(distance, shape),
            decay_length,
            np.broadcast_to(shelter[:, None], shape),
            shelter_weight=tr.shelter_weight,
        )
        coastal = kernels.coastal_exposure(
            distance[:, 0], tr.coastal_lambda_per_km,
        )

        # --- Section 5: Deposition ------------------------------------
        dep = cfg.deposition
        dry_flux = kernels.dry_deposition(
            concentration, wind_speed,
            max_flux_mg_m2_day=dep.max_dry_flux_mg_m2_day,
            wind_reference_mps=dep.dry_wind_reference_mps,
        )
        wet_flux = kernels.wet_deposition(
            concentration, precip,
            max_flux_mg_m2_day=dep.max_wet_flux_mg_m2_day,
            scavenging_reference_mm=dep.scavenging_reference_mm,
        )
        total_flux = dry_flux + wet_flux
        washoff = kernels.washoff_efficiency(
            precip,
            threshold_mm=dep.washoff_threshold_mm,
            reference_mm=dep.washoff_reference_mm,
            max_efficiency=dep.washoff_max_efficiency,
        )

        # --- Section 6: The surface-load recursion --------------------
        load = self._accumulate_load(
            n_cells=n_cells,
            n_days=n_days,
            deposition=total_flux,
            washoff=washoff,
        )
        esdd = kernels.equivalent_salt_deposit_density(
            load, chloride_to_nacl=cfg.chemistry.chloride_to_nacl,
        )

        # --- Section 7: Surface state + flashover --------------------
        sc = cfg.surface
        wetness = kernels.wetness_indicator(
            rh, precip,
            rh_wet_threshold_pct=sc.rh_wet_threshold_pct,
            precip_wet_threshold_mm=sc.precip_wet_threshold_mm,
        )
        tow = kernels.time_of_wetness(wetness, sc.time_of_wetness_window_days)
        retention = kernels.surface_retention(
            wetness=wetness,
            rh_pct=rh,
            wind_mps=wind_speed,
            sw_in_w_m2=radiation,
            canopy_fraction=np.broadcast_to(per_cell("canopy_fraction"), shape),
            canopy_weight=sc.canopy_weight,
        )
        flashover = kernels.flashover_risk(
            esdd, retention,
            esdd_reference_mg_cm2=cfg.chemistry.esdd_reference_mg_cm2,
            wetness_exponent=cfg.chemistry.flashover_wetness_exponent,
        )

        # --- Section 8: Events, favorability, chronic ----------------
        ev = cfg.event
        event_count = kernels.rolling_exceedance_count_partial(
            alignment * (whitecap > 0.0), ev.event_window_days,
            ev.event_alignment_threshold,
        )
        load_norm = kernels.min_max_normalize(load, axis=-1)
        favorability = kernels.salt_spray_favorability(
            concentration, np.nan_to_num(load_norm, nan=0.0), tow,
            w_airborne=cfg.favorability.w_airborne,
            w_load=cfg.favorability.w_load,
            w_wetness=cfg.favorability.w_wetness,
        )
        chronic = kernels.chronic_salt_functional(
            favorability, cfg.chronic.kappa,
        )

        # --- Section 9: Climatology ----------------------------------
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

        # --- Emit -----------------------------------------------------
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
            "precipitation": np.round(flat(precip), 2),
            "relative_humidity_pct": np.round(flat(rh), 1),
            "wind_speed_mps": np.round(flat(wind_speed), 3),
            # PUBLISHED because its absence is what hid the defect: the
            # whitecap law was reading the site wind and nothing in the
            # output said which wind it had used.
            "generation_wind_mps": np.round(
                flat(generation_wind * gen.marine_wind_ratio), 3,
            ),
            "wind_direction_deg": np.round(flat(wind_direction), 1),
            "whitecap_fraction": np.round(flat(whitecap), 6),
            "onshore_alignment": np.round(flat(alignment), 4),
            "source_strength": np.round(flat(source), 6),
            "onshore_event_count_30d": np.round(flat(event_count), 1),
            "transport_decay_length_km": np.round(flat(decay_length), 3),
            "airborne_salt_concentration": np.round(flat(concentration), 6),
            "coastal_exposure": np.round(flat(coastal[:, None]), 4),
            "wind_shelter": np.round(flat(shelter[:, None]), 4),
            "dry_deposition_mg_m2_day": np.round(flat(dry_flux), 4),
            "wet_deposition_mg_m2_day": np.round(flat(wet_flux), 4),
            "total_deposition_mg_m2_day": np.round(flat(total_flux), 4),
            "washoff_efficiency": np.round(flat(washoff), 4),
            "surface_salt_load_mg_m2": np.round(flat(load), 3),
            "esdd_mg_cm2": np.round(flat(esdd), 6),
            # Chemistry handoff, in the units hazards.corrosion consumes.
            "chloride_dry_mg_m2_day": np.round(flat(dry_flux), 4),
            "chloride_wet_mg_m2_day": np.round(flat(wet_flux), 4),
            "chloride_total_mg_m2_day": np.round(flat(total_flux), 4),
            "chloride_concentration_mg_l": np.round(
                flat(
                    cfg.chemistry.concentration_reference_mg_l
                    * np.clip(concentration, 0.0, 1.0),
                ),
                4,
            ),
            "surface_wetness": np.round(flat(wetness), 4),
            "time_of_wetness": np.round(flat(tow), 4),
            "surface_retention": np.round(flat(retention), 4),
            "flashover_risk": np.round(flat(flashover), 6),
            "salt_spray_favorability": np.round(flat(favorability), 6),
            "chronic_salt_functional": np.round(flat(chronic), 4),
            "salt_spray_climatology_mean": np.round(flat(clim_mean_ts), 6),
            "salt_spray_anomaly": np.round(flat(anomaly), 6),
            "salt_spray_anomaly_normalized": np.round(flat(anomaly_norm), 4),
            "salt_spray_percentile": np.round(flat(percentile), 2),
            "distance_to_coast_km": np.round(flat(distance), 3),
            "coast_bearing_deg": np.round(
                flat(np.broadcast_to(per_cell("coast_bearing_deg"), shape)), 1,
            ),
            "fetch_km": np.round(
                flat(np.broadcast_to(per_cell("fetch_km"), shape)), 2,
            ),
            "coverage_flag": flat(coverage).astype(bool),
            "_panel_cell_rank": np.repeat(panel.cell_rank, n_days),
        })

    def _accumulate_load(
        self,
        *,
        n_cells: int,
        n_days: int,
        deposition: np.ndarray,
        washoff: np.ndarray,
    ) -> np.ndarray:
        """Advance the surface salt load one day at a time.

        The only sequential state in the model. Cells never interact, so
        each day is one vectorized step across the whole panel and every
        operation inside the loop is elementwise.
        """
        dep = self.config.deposition
        out = np.zeros((n_cells, n_days), dtype=np.float64)
        load = np.zeros(n_cells, dtype=np.float64)
        for i in range(n_days):
            load = kernels.surface_salt_load_step(
                load,
                deposition_mg_m2=deposition[:, i],
                washoff_fraction=washoff[:, i],
                decay_fraction=dep.background_decay_fraction,
                max_load_mg_m2=dep.max_surface_load_mg_m2,
            )
            out[:, i] = load
        return out

    # ------------------------------------------------------- domain scoring

    def _apply_global_normalization(self, result: pd.DataFrame) -> pd.DataFrame:
        """Min-max across the whole result frame (deliberately domain-wide)."""
        result["_load_n"] = kernels.min_max_normalize(
            result["surface_salt_load_mg_m2"].to_numpy(dtype=np.float64),
        )
        result["_dep_n"] = kernels.min_max_normalize(
            result["total_deposition_mg_m2_day"].to_numpy(dtype=np.float64),
        )
        result["_chronic_n"] = kernels.min_max_normalize(
            result["chronic_salt_functional"].to_numpy(dtype=np.float64),
        )
        result["_anom_n"] = kernels.min_max_normalize(
            result["salt_spray_anomaly"].to_numpy(dtype=np.float64),
        )
        return result

    def _compute_hazard_index(self, result: pd.DataFrame) -> pd.DataFrame:
        hi = self.config.hazard_index
        clip = self.config.clipping
        index = kernels.salt_spray_index(
            result["_load_n"].to_numpy(),
            result["salt_spray_favorability"].to_numpy(dtype=np.float64),
            result["flashover_risk"].to_numpy(dtype=np.float64),
            result["_dep_n"].to_numpy(),
            result["_chronic_n"].to_numpy(),
            result["_anom_n"].to_numpy(),
            c1=hi.c1_load, c2=hi.c2_favorability, c3=hi.c3_flashover,
            c4=hi.c4_deposition, c5=hi.c5_chronic, c6=hi.c6_anomaly,
            scale=hi.sigmoid_scale, center=hi.sigmoid_center,
        )
        result = result.drop(
            columns=["_load_n", "_dep_n", "_chronic_n", "_anom_n"],
        )
        result["salt_spray_hazard_index"] = np.round(
            np.clip(index, clip.index_min, clip.index_max), 6,
        )
        return result
