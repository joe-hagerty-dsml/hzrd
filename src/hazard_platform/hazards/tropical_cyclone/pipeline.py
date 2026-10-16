"""Tropical Cyclone hazard pipeline.

Structurally unlike every other hazard here, and the reason is worth stating
up front: the forcing is an EVENT CATALOG, not a continuous met field. Wind,
drought, flood and the rest read a value for every cell on every day. A
cyclone affects a given cell on perhaps three days a decade and is absent the
rest of the time.

Three consequences shape the code:

- The ``met`` frame is used only for its cell-by-day skeleton, so the output
  lines up with every other hazard's gold. None of its weather columns enter
  the index; see ``config.HazardIndexConfig`` for why precipitation in
  particular is excluded rather than overlooked.
- The expensive loop is over FIXES, not days. There are a few thousand fixes
  in a decade and millions of cell-days, so the wind field is evaluated per
  fix across all cells at once and then reduced onto days.
- Almost every output is zero. That makes the usual min-max normalisation
  degenerate, and makes the hard quiet-day gate in ``kernels.hazard_index``
  load-bearing rather than cosmetic.
"""

from __future__ import annotations

import logging
import uuid
from datetime import UTC, datetime

import numpy as np
import pandas as pd

from hazard_platform.hazards.tropical_cyclone import kernels
from hazard_platform.hazards.tropical_cyclone.config import (
    TropicalCycloneHazardModelConfig,
)
from hazard_platform.hazards.tropical_cyclone.schemas import (
    HAZARD_DAILY_TROPICAL_CYCLONE,
)
from hazard_platform.sources import hurdat2

logger = logging.getLogger(__name__)

#: Support columns the hazard reads, with the default used when a column is
#: missing entirely. A cell with no measured elevation is treated as high
#: ground and a cell with no coast distance as far inland, so an unmeasured
#: cell reports LESS surge exposure rather than more - the direction that
#: cannot invent a hazard.
_SUPPORT_DEFAULTS = {
    "elevation_m": 50.0,
    "distance_to_coast_km": 500.0,
    "coast_bearing_deg": 0.0,
}


class TropicalCycloneHazardPipeline:
    """Score tropical cyclone exposure per cell per day from best tracks."""

    def __init__(
        self, config: TropicalCycloneHazardModelConfig | None = None,
    ) -> None:
        self.config = config or TropicalCycloneHazardModelConfig()

    # ------------------------------------------------------------------
    def run(
        self,
        met_df: pd.DataFrame,
        support_df: pd.DataFrame,
        tracks_df: pd.DataFrame | None = None,
        *,
        source_forcing: str = "historical",
        run_id: str | None = None,
    ) -> pd.DataFrame:
        """One row per cell per day over the span ``met_df`` covers.

        Args:
            met_df: Supplies the cell-by-day skeleton. Needs
                ``h3_index_res9`` and ``date``; its weather columns are not
                read.
            support_df: Static per-cell attributes - elevation, distance to
                coast and coast bearing.
            tracks_df: Best-track fixes as :func:`hurdat2.fetch_tracks`
                returns them. ``None`` means no catalog was reachable, and
                the hazard reports zero everywhere with ``coverage_flag``
                false rather than failing the run.
            source_forcing: Provenance label.
            run_id: Provenance id; generated when absent.

        Returns:
            A frame matching :data:`HAZARD_DAILY_TROPICAL_CYCLONE`.
        """
        skeleton = self._skeleton(met_df, support_df)
        cells = skeleton["cells"]
        n_cells, n_days = len(cells), len(skeleton["dates"])

        covered = tracks_df is not None and not tracks_df.empty
        if not covered:
            logger.warning(
                "no tropical cyclone tracks supplied; the hazard reports zero "
                "everywhere and coverage_flag is false. That is NOT the same "
                "as a quiet season and must not be read as one.",
            )
            fields = self._zero_fields(n_cells, n_days)
        else:
            fields = self._evaluate(skeleton, tracks_df)

        return self._assemble(
            skeleton, fields, covered=covered,
            source_forcing=source_forcing, run_id=run_id,
        )

    # ------------------------------------------------------------------
    def _skeleton(
        self, met_df: pd.DataFrame, support_df: pd.DataFrame,
    ) -> dict:
        """The cell x day grid, with the static support attached per cell."""
        if met_df.empty:
            raise ValueError("met frame is empty; nothing to score")
        met = met_df.copy()
        met["date"] = pd.to_datetime(met["date"])
        dates = np.sort(met["date"].unique())

        keys = [
            "h3_index_res9", "grid_cell_id", "h3_res7", "h3_res8",
            "centroid_lat", "centroid_lon",
        ]
        available = [k for k in keys if k in support_df.columns]
        cells = support_df.drop_duplicates("h3_index_res9")[available].copy()
        cells = cells.reset_index(drop=True)
        for name, default in _SUPPORT_DEFAULTS.items():
            if name in support_df.columns:
                mapped = (
                    support_df.drop_duplicates("h3_index_res9")
                    .set_index("h3_index_res9")[name]
                )
                cells[name] = (
                    cells["h3_index_res9"].map(mapped).astype(float)
                    .fillna(default)
                )
            else:
                cells[name] = default
        return {"cells": cells, "dates": pd.DatetimeIndex(dates)}

    # ------------------------------------------------------------------
    def _evaluate(self, skeleton: dict, tracks: pd.DataFrame) -> dict:
        """Wind field, accumulation and surge over every (cell, day)."""
        cfg = self.config
        cells, dates = skeleton["cells"], skeleton["dates"]
        n_cells, n_days = len(cells), len(dates)
        lats = cells["centroid_lat"].to_numpy(dtype=float)
        lons = cells["centroid_lon"].to_numpy(dtype=float)

        usable = tracks[
            (tracks["timestamp"] >= dates.min())
            & (tracks["timestamp"] <= dates.max() + pd.Timedelta(days=1))
            & tracks["latitude"].notna()
            & tracks["longitude"].notna()
        ]
        # Seasons before the quadrant radii exist cannot produce a field, and
        # silently returning zeros for them would read as calm weather.
        too_old = usable[
            usable["timestamp"].dt.year < cfg.track.first_usable_season
        ]
        if not too_old.empty:
            logger.warning(
                "%d fixes fall before %d, when HURDAT2 begins reporting the "
                "quadrant wind radii this field is built from; they carry no "
                "wind extent and are skipped rather than scored as calm",
                len(too_old), cfg.track.first_usable_season,
            )
            usable = usable[
                usable["timestamp"].dt.year >= cfg.track.first_usable_season
            ]
        logger.info(
            "tropical cyclone: %d fixes over %d storms against %d cells x "
            "%d days", len(usable), usable["storm_id"].nunique()
            if not usable.empty else 0, n_cells, n_days,
        )

        day_index = {day.normalize(): i for i, day in enumerate(dates)}
        peak = np.zeros((n_cells, n_days))
        energy = np.zeros((n_cells, n_days))
        ts_hours = np.zeros((n_cells, n_days))
        hu_hours = np.zeros((n_cells, n_days))
        nearest = np.full((n_cells, n_days), np.inf)
        wind_bearing = np.zeros((n_cells, n_days))
        storm_of = np.empty((n_cells, n_days), dtype=object)
        name_of = np.empty((n_cells, n_days), dtype=object)
        status_of = np.empty((n_cells, n_days), dtype=object)

        interval = cfg.track.fix_interval_hours
        hurricane_mps = 64.0 * hurdat2.KNOTS_TO_MPS
        for _, fix in usable.iterrows():
            day = fix["timestamp"].normalize()
            column = day_index.get(day)
            if column is None:
                continue
            distance = hurdat2._great_circle_km(
                float(fix["latitude"]), float(fix["longitude"]), lats, lons,
            )
            if distance.min() > cfg.track.max_influence_km:
                continue
            wind = hurdat2.wind_at_points(fix, lats, lons)
            touched = wind >= cfg.track.min_wind_mps
            if not touched.any():
                continue

            energy[touched, column] += wind[touched] ** 2 * interval
            ts_hours[touched, column] += (
                wind[touched] >= cfg.wind.duration_threshold_mps
            ) * interval
            hu_hours[touched, column] += (
                wind[touched] >= hurricane_mps
            ) * interval
            # The storm attributed to a cell-day is the one whose CENTRE came
            # closest, not the one that produced the strongest wind. Those
            # differ when a weak near miss overlaps a distant major, and
            # "which storm was here" is the question a reader is asking.
            closer = touched & (distance < nearest[:, column])
            peak[touched, column] = np.maximum(
                peak[touched, column], wind[touched],
            )
            nearest[closer, column] = distance[closer]
            bearing = hurdat2._bearing_deg(lats, lons, float(fix["latitude"]),
                                           float(fix["longitude"]))
            # Cyclonic inflow: in the northern hemisphere the wind blows
            # anticlockwise about the centre, so at a cell the wind comes
            # from roughly 90 degrees clockwise of the direction to the
            # centre. Approximate and declared as such.
            wind_bearing[closer, column] = (bearing[closer] + 90.0) % 360.0
            for row in np.flatnonzero(closer):
                storm_of[row, column] = fix["storm_id"]
                name_of[row, column] = fix["name"]
                status_of[row, column] = fix["status"]

        onshore = kernels.onshore_component(
            wind_bearing,
            np.broadcast_to(
                cells["coast_bearing_deg"].to_numpy(dtype=float)[:, None],
                (n_cells, n_days),
            ),
        )
        surge = kernels.surge_exposure(
            np.broadcast_to(
                cells["elevation_m"].to_numpy(dtype=float)[:, None],
                (n_cells, n_days),
            ),
            np.broadcast_to(
                cells["distance_to_coast_km"].to_numpy(dtype=float)[:, None],
                (n_cells, n_days),
            ),
            onshore,
            elevation_scale_m=cfg.surge.elevation_scale_m,
            reach_km=cfg.surge.reach_km,
            use_onshore_gate=cfg.surge.use_onshore_gate,
        )
        # Surge exposure is a susceptibility. Without a storm it is not a
        # hazard, so it is gated on the wind rather than standing alone -
        # otherwise every low coastal cell would carry a permanent surge
        # score on calm days.
        surge = np.where(peak > 0.0, surge, 0.0)

        return {
            "peak_wind_mps": peak,
            "integrated_wind_energy": energy,
            "tropical_storm_hours": ts_hours,
            "hurricane_hours": hu_hours,
            "distance_to_centre_km": np.where(
                np.isfinite(nearest), nearest, np.nan,
            ),
            "onshore_component": np.where(peak > 0.0, onshore, 0.0),
            "surge_exposure": surge,
            "storm_id": storm_of,
            "storm_name": name_of,
            "storm_status": status_of,
        }

    # ------------------------------------------------------------------
    @staticmethod
    def _zero_fields(n_cells: int, n_days: int) -> dict:
        zeros = np.zeros((n_cells, n_days))
        empty = np.empty((n_cells, n_days), dtype=object)
        return {
            "peak_wind_mps": zeros.copy(),
            "integrated_wind_energy": zeros.copy(),
            "tropical_storm_hours": zeros.copy(),
            "hurricane_hours": zeros.copy(),
            "distance_to_centre_km": np.full((n_cells, n_days), np.nan),
            "onshore_component": zeros.copy(),
            "surge_exposure": zeros.copy(),
            "storm_id": empty, "storm_name": empty.copy(),
            "storm_status": empty.copy(),
        }

    # ------------------------------------------------------------------
    def _assemble(
        self, skeleton: dict, fields: dict, *, covered: bool,
        source_forcing: str, run_id: str | None,
    ) -> pd.DataFrame:
        cfg = self.config
        cells, dates = skeleton["cells"], skeleton["dates"]
        n_cells, n_days = len(cells), len(dates)

        def flat(array: np.ndarray) -> np.ndarray:
            return np.asarray(array).reshape(-1)

        peak = fields["peak_wind_mps"]
        damage = kernels.damage_potential(
            peak, reference_mps=cfg.wind.damage_reference_mps,
            exponent=cfg.wind.damage_exponent,
        )
        hazard_cfg = cfg.hazard_index
        favorability = kernels.tropical_cyclone_favorability(
            kernels.min_max_normalize(damage),
            kernels.min_max_normalize(fields["tropical_storm_hours"]),
            kernels.min_max_normalize(fields["integrated_wind_energy"]),
            fields["surge_exposure"],
            w_damage=hazard_cfg.w_damage,
            w_duration=hazard_cfg.w_duration,
            w_energy=hazard_cfg.w_energy,
            w_surge=hazard_cfg.w_surge,
        )
        # A cell the storm never touched must score zero, and the min-max
        # above maps the global minimum to 0 only if some cell-day really is
        # at the minimum. Gating on the wind is what guarantees it.
        favorability = np.where(peak > 0.0, favorability, 0.0)
        index = kernels.hazard_index(
            favorability, scale=hazard_cfg.sigmoid_scale,
            center=hazard_cfg.sigmoid_center,
            quiet_day_floor=hazard_cfg.quiet_day_floor,
        )

        stamp = datetime.now(UTC)
        date_grid = np.tile(dates.to_numpy(), n_cells)
        out = pd.DataFrame({
            "h3_index_res9": np.repeat(
                cells["h3_index_res9"].to_numpy(), n_days,
            ),
            "grid_cell_id": np.repeat(
                cells.get(
                    "grid_cell_id", pd.Series(cells["h3_index_res9"]),
                ).to_numpy(), n_days,
            ),
            "h3_res7": np.repeat(
                cells.get("h3_res7", pd.Series([""] * n_cells)).to_numpy(),
                n_days,
            ),
            "h3_res8": np.repeat(
                cells.get("h3_res8", pd.Series([""] * n_cells)).to_numpy(),
                n_days,
            ),
            "centroid_lat": np.repeat(
                cells["centroid_lat"].to_numpy(), n_days,
            ),
            "centroid_lon": np.repeat(
                cells["centroid_lon"].to_numpy(), n_days,
            ),
            "date": pd.to_datetime(date_grid).strftime("%Y-%m-%d"),
            "timestamp": pd.to_datetime(date_grid),
            "forecast_issue_time": pd.NaT,
            "forecast_valid_time": pd.NaT,
            "forecast_horizon_hours": np.nan,
            "storm_id": flat(fields["storm_id"]),
            "storm_name": flat(fields["storm_name"]),
            "storm_status": flat(fields["storm_status"]),
            "distance_to_centre_km": flat(fields["distance_to_centre_km"]),
            "peak_wind_mps": flat(peak),
            "peak_wind_kt": flat(peak) / hurdat2.KNOTS_TO_MPS,
            "saffir_simpson_category": kernels.saffir_simpson_category(
                flat(peak),
            ),
            "dynamic_pressure_pa": kernels.dynamic_pressure_pa(
                flat(peak), air_density=cfg.wind.air_density_kg_m3,
            ),
            "wind_damage_potential": flat(damage),
            "tropical_storm_hours": flat(fields["tropical_storm_hours"]),
            "hurricane_hours": flat(fields["hurricane_hours"]),
            "integrated_wind_energy": flat(
                fields["integrated_wind_energy"],
            ),
            "onshore_component": flat(fields["onshore_component"]),
            "surge_exposure": flat(fields["surge_exposure"]),
            "tropical_cyclone_favorability": flat(favorability),
            "tropical_cyclone_hazard_index": np.clip(
                flat(index), cfg.clipping.index_min, cfg.clipping.index_max,
            ),
            "elevation_m": np.repeat(
                cells["elevation_m"].to_numpy(), n_days,
            ),
            "distance_to_coast_km": np.repeat(
                cells["distance_to_coast_km"].to_numpy(), n_days,
            ),
            "source_forcing": source_forcing,
            "model_version": cfg.model_version,
            "config_version": cfg.config_version,
            "run_id": run_id or str(uuid.uuid4()),
            "processing_timestamp": stamp,
            "coverage_flag": covered,
            "confidence_score": 1.0 if covered else 0.0,
        })
        expected = [f.name for f in HAZARD_DAILY_TROPICAL_CYCLONE.fields]
        logger.info(
            "Tropical cyclone pipeline complete: %d rows, %d with a storm",
            len(out), int((out["peak_wind_mps"] > 0).sum()),
        )
        return out[expected]
