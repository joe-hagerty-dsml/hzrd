"""Top-level snow shedding support pipeline.

Orchestrates the complete precursor / derived data flow for the Snow
Shedding Support Model. Produces every table listed in Section O of the
spec, keyed by short logical names so the caller can write to the
configured Unity Catalog namespaces.

This pipeline DOES NOT compute the final Snow Shedding Support Model
output — only the precursor and derived support layers that feed it.
"""

from __future__ import annotations

import datetime
import logging

import numpy as np
import pandas as pd

from hazard_platform.config.models import DomainConfig
from hazard_platform.foundation import accretion as _accretion
from hazard_platform.features.snow_shedding_support.config import (
    SheddingSupportConfig,
)
from hazard_platform.features.snow_shedding_support.load_instability_builder import (
    compute_load_instability_support,
)
from hazard_platform.features.snow_shedding_support.radiation_release_builder import (
    compute_radiation_trigger_support, compute_solar_release_support,
    compute_surface_warming_support,
)
from hazard_platform.features.snow_shedding_support.retention_loss_builder import (
    compute_retention_loss_support, compute_snow_wetness_retention,
)
from hazard_platform.features.snow_shedding_support.shedding_baseline_builder import (
    compute_shedding_favorability_baseline,
)
from hazard_platform.features.snow_shedding_support.shedding_climatology_builder import (
    SheddingClimatologyBuilder,
)
from hazard_platform.features.snow_shedding_support.shedding_forecast_interface import (
    SheddingForecastScaffold,
)
from hazard_platform.features.snow_shedding_support.shedding_mock_generator import (
    generate_mock_antecedent_snow, generate_mock_humidity,
    generate_mock_radial_snow_baseline, generate_mock_radiation,
    generate_mock_snow_density, generate_mock_temperature,
    generate_mock_wind,
)
from hazard_platform.features.snow_shedding_support.temperature_transition_builder import (
    compute_above_freezing_transition, compute_freezing_exit,
    compute_temperature_transition, compute_temperature_trigger_support,
)
from hazard_platform.features.snow_shedding_support.wind_release_builder import (
    compute_shedding_wind_support, compute_wind_trigger_support,
)

logger = logging.getLogger(__name__)

# Spec → logical table name map (used by downstream publishers). Kept as a
# module-level constant so Delta writers can consume it directly.
TABLE_NAME_MAP: dict[str, str] = {
    # Antecedent
    "radial_snow_baseline_support":   "climatic.ri_radial_snow_baseline_support",
    "snow_density_support":           "climatic.ri_snow_density_support",
    "antecedent_snow_load_support":   "climatic.ri_antecedent_snow_load_support",
    # Harmonized forcings
    "min_temperature_harmonized":     "climatic.ri_min_temperature_harmonized",
    "max_temperature_harmonized":     "climatic.ri_max_temperature_harmonized",
    "mean_temperature_harmonized":    "climatic.ri_mean_temperature_harmonized",
    "radiation_harmonized":           "climatic.ri_radiation_harmonized",
    "wind_speed_harmonized":          "climatic.ri_wind_speed_harmonized",
    "wind_direction_harmonized":      "climatic.ri_wind_direction_harmonized",
    "gust_factor_support":            "climatic.ri_gust_factor_support",
    "humidity_support":               "climatic.ri_humidity_support",
    # Transition
    "temperature_transition_support":     "climatic.ri_temperature_transition_support",
    "above_freezing_transition_support":  "climatic.ri_above_freezing_transition_support",
    "freezing_exit_support":              "climatic.ri_freezing_exit_support",
    # Radiation-driven
    "surface_warming_support":  "climatic.ri_surface_warming_support",
    "solar_release_support":    "climatic.ri_solar_release_support",
    # Wind
    "shedding_wind_support":    "climatic.ri_shedding_wind_support",
    # Humidity / retention
    "snow_wetness_retention_support":  "climatic.ri_snow_wetness_retention_support",
    # Derived triggers
    "shedding_temperature_trigger_support": "climatic.ri_shedding_temperature_trigger_support",
    "shedding_radiation_trigger_support":   "climatic.ri_shedding_radiation_trigger_support",
    "shedding_wind_trigger_support":        "climatic.ri_shedding_wind_trigger_support",
    "load_instability_support":             "climatic.ri_load_instability_support",
    "retention_loss_support":               "climatic.ri_retention_loss_support",
    "shedding_favorability_baseline_support": "climatic.ri_shedding_favorability_baseline_support",
    # Temporal baselines
    "shedding_climatology":              "climatic.ri_shedding_climatology",
    "shedding_percentiles":              "climatic.ri_shedding_percentiles",
    "shedding_threshold_support":        "climatic.ri_shedding_threshold_support",
    "transition_event_baseline_support": "climatic.ri_transition_event_baseline_support",
    # Forecast
    "forecast_temperature":  "forecast.ri_temperature",
    "forecast_radiation":    "forecast.ri_radiation",
    "forecast_humidity":     "forecast.ri_humidity",
    "forecast_wind":         "forecast.ri_wind",
}

_H3 = "h3_index_res9"
_DATE = "date"


def harmonized_from_met(met: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Build this builder's harmonized forcing tables from a met frame.

    The builder generated every forcing from
    :mod:`shedding_mock_generator` - temperature, radiation, wind,
    humidity - which is why snow shedding and line slap were the two
    hazards no weather scenario could reach: their runners passed a grid
    and a date range, and the weather was invented downstream. Both were
    recorded as NOT TESTABLE AS WIRED in ``validation.tiers`` for exactly
    that reason.

    Column names are already shared with the met frame, so this is a
    projection rather than a translation. ``relative_humidity_min_pct`` is
    mirrored about the mean when only the mean and max exist.

    ``gust_factor_support`` IS DELIBERATELY NOT BUILT HERE, and finding
    out why cost an afternoon. It is not a daily forcing at all: it is
    keyed on ``h3_index_res9`` and ``roughness_class`` with NO date
    column - a static per-cell terrain classification. Giving it a date
    made every downstream merge on ``[cell, date]`` return nothing, and
    the symptom was an EMPTY shedding probability table rather than an
    error, which then surfaced three steps later as a KeyError on a
    climatology that had no rows to carry a column. A per-cell lookup
    handed a date is a join that matches nothing and says nothing.

    Raises:
        ValueError: If a required column is absent, rather than quietly
            falling back to the mock and reporting a weather scenario that
            never reached the model.
    """
    needed = {
        "h3_index_res9", "temperature_min_c", "temperature_max_c",
        "temperature_mean_c", "radiation_wm2", "wind_speed_mps",
        "wind_direction_deg",
    }
    frame = met.copy()
    if "date" not in frame.columns and "timestamp" in frame.columns:
        frame["date"] = pd.to_datetime(frame["timestamp"]).dt.date
    missing = (needed | {"date"}) - set(frame.columns)
    if missing:
        raise ValueError(
            f"harmonized_from_met needs {sorted(needed | {'date'})}; "
            f"missing {sorted(missing)}. Falling back to the mock here "
            "would report a weather scenario the model never saw."
        )
    frame["date"] = pd.to_datetime(frame["date"]).dt.date

    def table(*columns: str) -> pd.DataFrame:
        return frame[[_H3, _DATE, *columns]].copy()

    if "relative_humidity_mean_pct" not in frame.columns:
        frame["relative_humidity_mean_pct"] = 75.0
    if "relative_humidity_max_pct" not in frame.columns:
        frame["relative_humidity_max_pct"] = frame[
            "relative_humidity_mean_pct"
        ].clip(upper=100.0)
    if "relative_humidity_min_pct" not in frame.columns:
        frame["relative_humidity_min_pct"] = (
            2.0 * frame["relative_humidity_mean_pct"]
            - frame["relative_humidity_max_pct"]
        ).clip(lower=0.0)
    return {
        "min_temperature_harmonized": table("temperature_min_c"),
        "max_temperature_harmonized": table("temperature_max_c"),
        "mean_temperature_harmonized": table("temperature_mean_c"),
        "radiation_harmonized": table("radiation_wm2"),
        "wind_speed_harmonized": table("wind_speed_mps"),
        "wind_direction_harmonized": table("wind_direction_deg"),
        "humidity_support": table(
            "relative_humidity_mean_pct", "relative_humidity_min_pct",
            "relative_humidity_max_pct",
        ),
    }


def _antecedent_snow_from_hazard(
    wet_snow_hazard: pd.DataFrame | None,
    cfg: SheddingSupportConfig,
) -> pd.DataFrame | None:
    """Standing conductor sleeve from the Snow hazard, or ``None``.

    ``A(t) = SWE(t) * eta_stick(t)`` then
    :func:`foundation.accretion.snow_sleeve_load_kg_m2`.

    Both factors are taken from the Snow hazard rather than re-derived:
    ``snow_water_equivalent_mm`` is the mass that fell (mm of water
    equivalent, numerically kg/m^2) and ``sticking_efficiency`` is its
    wet-snow band times an RH score times a wind bell. Recomputing either
    here would be a second place for the phase partition to disagree with
    itself - the defect class that gave four hazards a constant 75 %
    humidity.

    Returns ``None`` when no snow hazard was supplied, or when the frame
    is a PARTIAL one that cannot support the derivation - the
    ``snow_baseline`` branch below is reached with a two-column frame on
    purpose, so a partial frame is a legitimate input shape here rather
    than an error.

    It warns loudly in that case instead of defaulting quietly, because
    the failure mode to avoid is a silently absent
    ``sticking_efficiency`` making every sleeve zero, which would read as
    "it never snowed" rather than "the load was never derived".
    """
    if wet_snow_hazard is None or len(wet_snow_hazard) == 0:
        return None
    needed = ("snow_water_equivalent_mm", "sticking_efficiency",
              "mean_temperature")
    missing = [c for c in needed if c not in wet_snow_hazard.columns]
    if missing:
        logger.warning(
            "snow hazard frame has no %s, so the antecedent sleeve cannot "
            "be derived from it and the MOCK load is used instead - no "
            "weather scenario will reach it. Pass a full snow gold frame "
            "to drive the load from the met.", missing,
        )
        return None
    frame = wet_snow_hazard[[_H3, _DATE, *needed]].copy()
    # NORMALISE THE JOIN KEY. The snow hazard emits ``date`` as a STRING
    # while every table in this builder uses ``datetime.date``; the
    # ``snow_baseline`` branch below was matching zero rows for exactly
    # this reason, silently, until 6df9b58.
    frame[_DATE] = pd.to_datetime(frame[_DATE]).dt.date
    frame = frame.sort_values([_H3, _DATE]).reset_index(drop=True)

    acc = cfg.sleeve
    loads, days = [], []
    # Per cell, because the recursion is sequential in time and a panel
    # would otherwise carry one cell's sleeve into the next.
    for _, group in frame.groupby(_H3, sort=False):
        # SWE times a COLLECTION efficiency, not the sticking efficiency
        # directly: the latter contains the wet-snow band, which is 0.0012
        # at -5 C, so using it here said a -8 C storm loads nothing. See
        # ``sleeve_collection_efficiency``.
        gain = (
            group["snow_water_equivalent_mm"].to_numpy(dtype=np.float64)
            * _accretion.sleeve_collection_efficiency(
                group["sticking_efficiency"].to_numpy(dtype=np.float64),
                dry_floor=acc.dry_collection_floor,
            )
        )
        standing = _accretion.snow_sleeve_load_kg_m2(
            gain,
            group["mean_temperature"].to_numpy(dtype=np.float64),
            melt_kg_m2_per_degree_day=acc.melt_kg_m2_per_degree_day,
            melt_threshold_c=acc.melt_threshold_c,
            max_load_kg_m2=acc.max_load_kg_m2,
        )
        loads.append(standing)
        days.append(
            _accretion.sleeve_persistence_days(
                standing,
                present_load_kg_m2=acc.present_load_kg_m2,
                max_days=acc.max_persistence_days,
            )
        )
    return pd.DataFrame({
        _H3: frame[_H3].to_numpy(),
        _DATE: frame[_DATE].to_numpy(),
        "antecedent_snow_load_kg_m2": np.round(np.concatenate(loads), 2),
        "antecedent_persistence_days": np.concatenate(days).astype(int),
    })


class SheddingSupportPipeline:
    """Orchestrates the full shedding support precursor pipeline.

    Args:
        domain_config: Active spatial domain config (Rhode Island-first).
        support_config: Shedding-specific support config.

    Example:
        >>> pipeline = SheddingSupportPipeline(domain_cfg, SheddingSupportConfig())
        >>> tables = pipeline.run(grid, start_date, end_date)
    """

    def __init__(
        self,
        domain_config: DomainConfig,
        support_config: SheddingSupportConfig,
    ) -> None:
        self.domain = domain_config
        self.support = support_config

    # ── Main entrypoint ────────────────────────────────────────────────────
    def run(
        self,
        grid: pd.DataFrame,
        start_date: datetime.date = datetime.date(2020, 1, 1),
        end_date: datetime.date = datetime.date(2023, 12, 31),
        wet_snow_hazard: pd.DataFrame | None = None,
        met: pd.DataFrame | None = None,
    ) -> dict[str, pd.DataFrame]:
        """Run the full pipeline and return a dict of logical table names.

        Args:
            grid: Canonical H3 grid.
            start_date: Inclusive start date.
            end_date: Inclusive end date.
            wet_snow_hazard: Optional pre-computed wet snow hazard output;
                when provided, its ``snow_baseline`` / cell-day rows are used
                as the antecedent radial snow baseline instead of the mock
                generator. Must contain columns ``h3_index_res9, date,
                snow_baseline`` at minimum.
            met: Optional real meteorology. When provided the harmonized
                forcing tables are projected from it by
                :func:`harmonized_from_met` instead of generated by
                ``shedding_mock_generator`` - which is what lets a weather
                scenario reach this hazard, and line slap through it, at
                all.

        Returns:
            Dict from logical table name to DataFrame. The keys match the
            short names used in :data:`TABLE_NAME_MAP` and the tests.
        """
        logger.info("Starting shedding support pipeline for %d cells", len(grid))
        cfg = self.support
        clip = cfg.clipping
        tables: dict[str, pd.DataFrame] = {}

        # ── 1. Harmonized forcings ─────────────────────────────────────────
        # REAL MET WHEN GIVEN ONE, mock otherwise. Everything downstream -
        # the temperature transitions, the release triggers, and every
        # table ``DynamicReleaseSupportPipeline`` reads back out of these
        # precursors for line slap - follows from here, so this one branch
        # is what connects both hazards to a weather scenario.
        if met is not None and len(met):
            tables.update(harmonized_from_met(met))
            # Still from the generator: this one is a STATIC per-cell
            # roughness classification keyed on (cell, roughness_class)
            # with no date, so it is not a weather field and the met frame
            # has nothing to say about it.
            tables["gust_factor_support"] = generate_mock_wind(
                grid, self.domain, cfg.mock, start_date, end_date,
            )["gust_factor"]
            logger.info(
                "shedding support: harmonized forcings from the MET frame "
                "(%d rows), not the mock generator", len(met),
            )
        else:
            temps = generate_mock_temperature(grid, self.domain, cfg.mock,
                                              start_date, end_date)
            tables["min_temperature_harmonized"] = temps["min"]
            tables["max_temperature_harmonized"] = temps["max"]
            tables["mean_temperature_harmonized"] = temps["mean"]

            tables["radiation_harmonized"] = generate_mock_radiation(
                grid, self.domain, cfg.mock, start_date, end_date)

            wind = generate_mock_wind(grid, self.domain, cfg.mock,
                                      start_date, end_date)
            tables["wind_speed_harmonized"] = wind["speed"]
            tables["wind_direction_harmonized"] = wind["direction"]
            tables["gust_factor_support"] = wind["gust_factor"]

            tables["humidity_support"] = generate_mock_humidity(
                grid, self.domain, cfg.mock, start_date, end_date)

        # ── 2. Antecedent snow state ──────────────────────────────────────
        # FROM THE SNOW HAZARD WHEN WE HAVE ONE. This call used to be
        # UNCONDITIONAL - outside the met branch above - so the antecedent
        # load was a day-of-year Gaussian times a correlated random field
        # whatever the weather did. 6df9b58 wired temperature, radiation,
        # wind and humidity to the met frame and left the one input a
        # shedding hazard is actually ABOUT.
        #
        # What that cost: the conformance regime carrying
        # ``precipitation_mm = 0.0`` at 2-11 C ended up with the HIGHEST
        # load of three - 2.40 against 2.04 kg/m2 mean, loaded on 14.2 % of
        # days against 12.1 % - so the claim "a warm snow-free spell must
        # not outrank a thaw after a loading storm" could not be posed at
        # all, and was reported as a physics failure for two commits.
        snow_load = _antecedent_snow_from_hazard(wet_snow_hazard, cfg)
        if snow_load is not None:
            tables["antecedent_snow_load_support"] = snow_load
            logger.info(
                "shedding support: antecedent snow load from the SNOW "
                "HAZARD (%d rows), not the mock generator", len(snow_load),
            )
        else:
            tables["antecedent_snow_load_support"] = (
                generate_mock_antecedent_snow(
                    grid, self.domain, cfg.mock, start_date, end_date)
            )

        if wet_snow_hazard is not None and len(wet_snow_hazard) > 0:
            # Consume upstream wet snow hazard baseline
            baseline = wet_snow_hazard[[_H3, _DATE, "snow_baseline"]].rename(
                columns={"snow_baseline": "radial_snow_baseline"})
            # NORMALISE THE JOIN KEY. The snow hazard emits ``date`` as a
            # STRING while every table in this builder uses
            # ``datetime.date``, so merging the two matched zero rows -
            # and a zero-row merge is silent. The symptom appeared three
            # steps downstream as an empty favorability baseline, then an
            # empty climatology, then a KeyError on a frame that had no
            # columns because it had no rows. This branch had never run:
            # ``wet_snow_hazard`` was accepted from the day it was written
            # and every caller left it as None, so the mismatch sat here
            # unexercised.
            baseline[_DATE] = pd.to_datetime(baseline[_DATE]).dt.date
            baseline = baseline.merge(
                tables["antecedent_snow_load_support"][[
                    _H3, _DATE, "antecedent_persistence_days"]],
                on=[_H3, _DATE], how="left",
            )
            baseline["antecedent_persistence_days"] = baseline[
                "antecedent_persistence_days"].fillna(0).astype(int)
            tables["radial_snow_baseline_support"] = baseline
        else:
            tables["radial_snow_baseline_support"] = generate_mock_radial_snow_baseline(
                tables["antecedent_snow_load_support"],
                load_max_kg_m2=cfg.antecedent.load_max_kg_m2,
            )

        tables["snow_density_support"] = generate_mock_snow_density(
            tables["mean_temperature_harmonized"], tables["humidity_support"])

        # ── 3. Temperature transition supports ────────────────────────────
        tables["temperature_transition_support"] = compute_temperature_transition(
            tables["mean_temperature_harmonized"],
            cfg.temperature_transition, clip,
        )
        tables["above_freezing_transition_support"] = compute_above_freezing_transition(
            tables["mean_temperature_harmonized"], cfg.temperature_transition,
        )
        tables["freezing_exit_support"] = compute_freezing_exit(
            tables["mean_temperature_harmonized"], cfg.temperature_transition, clip,
        )

        # ── 4. Radiation supports ─────────────────────────────────────────
        tables["surface_warming_support"] = compute_surface_warming_support(
            tables["radiation_harmonized"], tables["mean_temperature_harmonized"],
            cfg.radiation, clip,
        )
        tables["solar_release_support"] = compute_solar_release_support(
            tables["surface_warming_support"],
            tables["above_freezing_transition_support"], clip,
        )

        # ── 5. Wind supports ──────────────────────────────────────────────
        tables["shedding_wind_support"] = compute_shedding_wind_support(
            tables["wind_speed_harmonized"], tables["gust_factor_support"],
            cfg.wind, clip,
        )

        # ── 6. Humidity-derived retention ─────────────────────────────────
        tables["snow_wetness_retention_support"] = compute_snow_wetness_retention(
            tables["humidity_support"], tables["mean_temperature_harmonized"],
            cfg.retention, clip,
        )

        # ── 7. Trigger supports ───────────────────────────────────────────
        tables["shedding_temperature_trigger_support"] = compute_temperature_trigger_support(
            tables["temperature_transition_support"],
            tables["above_freezing_transition_support"],
            tables["freezing_exit_support"],
            cfg.temperature_transition, clip,
        )
        tables["shedding_radiation_trigger_support"] = compute_radiation_trigger_support(
            tables["surface_warming_support"], tables["solar_release_support"], clip,
        )
        tables["shedding_wind_trigger_support"] = compute_wind_trigger_support(
            tables["shedding_wind_support"], clip,
        )

        # ── 8. Integrations: load instability + retention loss ────────────
        tables["load_instability_support"] = compute_load_instability_support(
            tables["radial_snow_baseline_support"],
            tables["antecedent_snow_load_support"],
            cfg.load_instability, clip,
            # The bond state, without which "instability" is only a
            # measure of how much snow is up there.
            max_temperature=tables["max_temperature_harmonized"],
        )
        tables["retention_loss_support"] = compute_retention_loss_support(
            tables["shedding_temperature_trigger_support"],
            tables["shedding_radiation_trigger_support"],
            tables["humidity_support"],
            cfg.retention, clip,
        )

        # ── 9. Shedding favorability baseline ─────────────────────────────
        tables["shedding_favorability_baseline_support"] = compute_shedding_favorability_baseline(
            tables["shedding_temperature_trigger_support"],
            tables["shedding_radiation_trigger_support"],
            tables["shedding_wind_trigger_support"],
            tables["load_instability_support"],
            tables["retention_loss_support"],
            cfg.baseline, clip,
        )

        # ── 10. Climatology, percentiles, thresholds, event baseline ──────
        clim = SheddingClimatologyBuilder(cfg.climatology)
        tables["shedding_climatology"] = clim.build_shedding_climatology(
            tables["shedding_favorability_baseline_support"],
            tables["shedding_temperature_trigger_support"],
            tables["shedding_radiation_trigger_support"],
            tables["shedding_wind_trigger_support"],
            tables["load_instability_support"],
            tables["retention_loss_support"],
        )
        tables["shedding_percentiles"] = clim.build_shedding_percentiles(
            tables["shedding_favorability_baseline_support"],
        )
        tables["shedding_threshold_support"] = clim.build_shedding_threshold_support()
        tables["transition_event_baseline_support"] = clim.build_transition_event_baseline(
            tables["temperature_transition_support"],
            tables["above_freezing_transition_support"],
            tables["freezing_exit_support"],
        )

        # ── 11. Forecast interfaces ───────────────────────────────────────
        fc = SheddingForecastScaffold(cfg.forecast)
        # Join min/max/mean for the temperature forecast input
        temp_full = (
            tables["mean_temperature_harmonized"]
            .merge(tables["min_temperature_harmonized"], on=[_H3, _DATE])
            .merge(tables["max_temperature_harmonized"], on=[_H3, _DATE])
        )
        tables["forecast_temperature"] = fc.generate_temperature_forecast(temp_full)
        tables["forecast_radiation"] = fc.generate_radiation_forecast(
            tables["radiation_harmonized"])
        tables["forecast_humidity"] = fc.generate_humidity_forecast(
            tables["humidity_support"])
        wind_full = tables["wind_speed_harmonized"].merge(
            tables["wind_direction_harmonized"], on=[_H3, _DATE])
        tables["forecast_wind"] = fc.generate_wind_forecast(wind_full)

        logger.info("Shedding support pipeline complete: %d tables", len(tables))
        return tables
