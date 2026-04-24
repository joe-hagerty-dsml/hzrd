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

import pandas as pd

from hazard_platform.config.models import DomainConfig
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

        Returns:
            Dict from logical table name to DataFrame. The keys match the
            short names used in :data:`TABLE_NAME_MAP` and the tests.
        """
        logger.info("Starting shedding support pipeline for %d cells", len(grid))
        cfg = self.support
        clip = cfg.clipping
        tables: dict[str, pd.DataFrame] = {}

        # ── 1. Harmonized forcings (mocked for now) ────────────────────────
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
        tables["antecedent_snow_load_support"] = generate_mock_antecedent_snow(
            grid, self.domain, cfg.mock, start_date, end_date)

        if wet_snow_hazard is not None and len(wet_snow_hazard) > 0:
            # Consume upstream wet snow hazard baseline
            baseline = wet_snow_hazard[[_H3, _DATE, "snow_baseline"]].rename(
                columns={"snow_baseline": "radial_snow_baseline"})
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
