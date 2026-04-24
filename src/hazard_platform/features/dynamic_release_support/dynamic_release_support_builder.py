"""Top-level orchestrator for the dynamic-release / line-slap precursor pipeline.

Consumes Section 5E precursor tables plus (optionally) the ice, snow, and
shedding hazard outputs and produces every table listed in Section 5G's
Output Contract (Section M).
"""

from __future__ import annotations

import datetime
import logging

import pandas as pd

from hazard_platform.config.models import DomainConfig
from hazard_platform.features.dynamic_release_support.asymmetric_loading_builder import (
    compute_asymmetric_loading_support,
)
from hazard_platform.features.dynamic_release_support.config import (
    DynamicReleaseSupportConfig,
)
from hazard_platform.features.dynamic_release_support.dynamic_excitation_builder import (
    compute_dynamic_excitation_support,
)
from hazard_platform.features.dynamic_release_support.dynamic_release_climatology_builder import (  # noqa: E501
    DynamicReleaseClimatologyBuilder,
)
from hazard_platform.features.dynamic_release_support.dynamic_release_forecast_interface import (  # noqa: E501
    DynamicReleaseForecastScaffold,
)
from hazard_platform.features.dynamic_release_support.dynamic_release_mock_generator import (  # noqa: E501
    generate_mock_ice_state, generate_mock_shedding_state,
    generate_mock_snow_state,
)
from hazard_platform.features.dynamic_release_support.line_slap_baseline_builder import (
    compute_line_slap_favorability_baseline,
)
from hazard_platform.features.dynamic_release_support.rebound_opportunity_builder import (
    compute_rebound_opportunity_support,
)
from hazard_platform.features.dynamic_release_support.recent_release_builder import (
    compute_recent_release_support,
)
from hazard_platform.features.dynamic_release_support.release_transition_builder import (
    compute_dynamic_release_temperature_support,
    compute_release_transition_support,
)
from hazard_platform.features.dynamic_release_support.wind_variability_builder import (
    compute_crosswind_proxy, compute_wind_direction_variability,
    compute_wind_excitation_support,
)

# 5E precursor builders are re-used to produce the shared temperature /
# wind / humidity / radiation tables.
from hazard_platform.features.snow_shedding_support.config import (
    SheddingSupportConfig,
)
from hazard_platform.features.snow_shedding_support.shedding_support_builder import (
    SheddingSupportPipeline,
)

logger = logging.getLogger(__name__)

# Spec logical → UC mapping (Delta publishing plan)
TABLE_NAME_MAP: dict[str, str] = {
    # Antecedent state (input, stored reference)
    "ice_hazard":           "hazards.grid_daily_ice",
    "snow_hazard":          "hazards.grid_daily_wet_snow",
    "shedding_support":     "hazards.grid_daily_snow_shedding_support",
    # Wind / directional support
    "wind_direction_variability_support": "climatic.ri_wind_direction_variability_support",
    "wind_excitation_support":            "climatic.ri_wind_excitation_support",
    "crosswind_support_proxy":            "climatic.ri_crosswind_support_proxy",
    # Temperature / release transition
    "dynamic_release_temperature_support": "climatic.ri_dynamic_release_temperature_support",
    "temperature_transition_support":      "climatic.ri_temperature_transition_support",
    "above_freezing_transition_support":   "climatic.ri_above_freezing_transition_support",
    "freezing_exit_support":               "climatic.ri_freezing_exit_support",
    # Derived dynamic release supports
    "recent_release_support":                "climatic.ri_recent_release_support",
    "release_transition_support":            "climatic.ri_release_transition_support",
    "asymmetric_loading_support":            "climatic.ri_asymmetric_loading_support",
    "dynamic_excitation_support":            "climatic.ri_dynamic_excitation_support",
    "rebound_opportunity_support":           "climatic.ri_rebound_opportunity_support",
    "line_slap_favorability_baseline_support": "climatic.ri_line_slap_favorability_baseline_support",
    # Temporal baselines
    "dynamic_release_climatology":       "climatic.ri_dynamic_release_climatology",
    "dynamic_release_percentiles":       "climatic.ri_dynamic_release_percentiles",
    "line_slap_threshold_support":       "climatic.ri_line_slap_threshold_support",
    "release_transition_baseline_support": "climatic.ri_release_transition_baseline_support",
    # Forecast (shared with 5E)
    "forecast_temperature":  "forecast.ri_temperature",
    "forecast_radiation":    "forecast.ri_radiation",
    "forecast_humidity":     "forecast.ri_humidity",
    "forecast_wind":         "forecast.ri_wind",
}

_H3 = "h3_index_res9"
_DATE = "date"


class DynamicReleaseSupportPipeline:
    """Orchestrates the dynamic-release / line-slap precursor pipeline.

    Args:
        domain_config: Active spatial domain config.
        support_config: Dynamic-release specific config.
    """

    def __init__(
        self,
        domain_config: DomainConfig,
        support_config: DynamicReleaseSupportConfig,
    ) -> None:
        self.domain = domain_config
        self.support = support_config

    def run(
        self,
        grid: pd.DataFrame,
        start_date: datetime.date = datetime.date(2020, 1, 1),
        end_date: datetime.date = datetime.date(2023, 12, 31),
        ice_hazard: pd.DataFrame | None = None,
        snow_hazard: pd.DataFrame | None = None,
        shedding_support: pd.DataFrame | None = None,
        shedding_precursors: dict[str, pd.DataFrame] | None = None,
    ) -> dict[str, pd.DataFrame]:
        """Run the full precursor pipeline.

        Args:
            grid: Canonical H3 grid.
            start_date: Inclusive start date.
            end_date: Inclusive end date.
            ice_hazard: Optional ``gold.grid_daily_ice`` frame. If ``None``
                the mock generator is used.
            snow_hazard: Optional ``gold.grid_daily_snow`` frame.
            shedding_support: Optional
                ``gold.grid_daily_snow_shedding_support`` frame.
            shedding_precursors: Optional 5E output dict. Re-used for the
                temperature transition / wind / humidity / radiation tables.
                Built automatically when ``None``.

        Returns:
            Dict from logical table name → DataFrame. Keys align with
            :data:`TABLE_NAME_MAP` (except for in-memory pass-through
            antecedent state frames).
        """
        logger.info("Starting dynamic-release support pipeline for %d cells",
                    len(grid))
        cfg = self.support
        clip = cfg.clipping
        tables: dict[str, pd.DataFrame] = {}

        # ── 1. Section 5E precursors (temperature, wind, humidity, radiation) ──
        if shedding_precursors is None:
            shedding_precursors = SheddingSupportPipeline(
                self.domain, SheddingSupportConfig(),
            ).run(grid, start_date, end_date)

        temp_transition = shedding_precursors["temperature_transition_support"]
        above_freezing = shedding_precursors["above_freezing_transition_support"]
        freezing_exit = shedding_precursors["freezing_exit_support"]
        wind_speed = shedding_precursors["wind_speed_harmonized"]
        wind_direction = shedding_precursors["wind_direction_harmonized"]
        gust_factor = shedding_precursors["gust_factor_support"]
        humidity = shedding_precursors["humidity_support"]
        radiation = shedding_precursors["radiation_harmonized"]

        # Re-expose 5E temperature transition tables into the 5G output map
        tables["temperature_transition_support"] = temp_transition
        tables["above_freezing_transition_support"] = above_freezing
        tables["freezing_exit_support"] = freezing_exit

        # ── 2. Antecedent hazard state ─────────────────────────────────────
        tables["ice_hazard"] = (
            ice_hazard if ice_hazard is not None
            else generate_mock_ice_state(grid, self.domain, cfg.mock,
                                         start_date, end_date)
        )
        tables["snow_hazard"] = (
            snow_hazard if snow_hazard is not None
            else generate_mock_snow_state(grid, self.domain, cfg.mock,
                                          start_date, end_date)
        )
        tables["shedding_support"] = (
            shedding_support if shedding_support is not None
            else generate_mock_shedding_state(grid, self.domain, cfg.mock,
                                              start_date, end_date)
        )

        # ── 3. Wind directional variability + excitation + crosswind proxy ──
        tables["wind_direction_variability_support"] = compute_wind_direction_variability(
            wind_direction, cfg.wind_excitation, clip,
        )
        tables["wind_excitation_support"] = compute_wind_excitation_support(
            wind_speed, gust_factor,
            tables["wind_direction_variability_support"],
            cfg.wind_excitation, clip,
        )
        tables["crosswind_support_proxy"] = compute_crosswind_proxy(
            wind_speed, tables["wind_direction_variability_support"],
            cfg.crosswind, clip,
        )

        # ── 4. Dynamic release temperature support ─────────────────────────
        tables["dynamic_release_temperature_support"] = compute_dynamic_release_temperature_support(
            temp_transition, above_freezing, freezing_exit,
            cfg.dynamic_release_temperature, clip,
        )

        # ── 5. Recent release support ──────────────────────────────────────
        tables["recent_release_support"] = compute_recent_release_support(
            tables["shedding_support"], tables["ice_hazard"],
            tables["snow_hazard"], cfg.recent_release, clip,
        )

        # ── 6. Release transition ──────────────────────────────────────────
        tables["release_transition_support"] = compute_release_transition_support(
            temp_transition, freezing_exit, tables["shedding_support"],
            cfg.release_transition, clip,
        )

        # ── 7. Asymmetric loading ──────────────────────────────────────────
        tables["asymmetric_loading_support"] = compute_asymmetric_loading_support(
            tables["ice_hazard"], tables["snow_hazard"],
            tables["release_transition_support"],
            cfg.asymmetric_loading, clip,
        )

        # ── 8. Dynamic excitation ──────────────────────────────────────────
        tables["dynamic_excitation_support"] = compute_dynamic_excitation_support(
            wind_speed, gust_factor,
            tables["wind_direction_variability_support"],
            cfg.dynamic_excitation, clip,
        )

        # ── 9. Rebound opportunity ─────────────────────────────────────────
        tables["rebound_opportunity_support"] = compute_rebound_opportunity_support(
            tables["recent_release_support"],
            tables["dynamic_excitation_support"],
            tables["asymmetric_loading_support"],
            cfg.rebound, clip,
        )

        # ── 10. Line slap favorability baseline ────────────────────────────
        tables["line_slap_favorability_baseline_support"] = compute_line_slap_favorability_baseline(
            tables["recent_release_support"],
            tables["release_transition_support"],
            tables["asymmetric_loading_support"],
            tables["dynamic_excitation_support"],
            tables["rebound_opportunity_support"],
            cfg.line_slap, clip,
        )

        # ── 11. Climatology / percentiles / thresholds / event baselines ───
        clim = DynamicReleaseClimatologyBuilder(cfg.climatology)
        tables["dynamic_release_climatology"] = clim.build_climatology(
            tables["line_slap_favorability_baseline_support"].rename(
                columns={"line_slap_favorability_baseline":
                         "line_slap_favorability_baseline"}),
            tables["recent_release_support"],
            tables["release_transition_support"],
            tables["asymmetric_loading_support"],
            tables["dynamic_excitation_support"],
            tables["rebound_opportunity_support"],
        )
        tables["dynamic_release_percentiles"] = clim.build_percentiles(
            tables["line_slap_favorability_baseline_support"],
        )
        tables["line_slap_threshold_support"] = clim.build_thresholds()
        tables["release_transition_baseline_support"] = clim.build_transition_event_baseline(
            tables["release_transition_support"],
            tables["recent_release_support"],
            tables["dynamic_excitation_support"],
        )

        # ── 12. Forecast interfaces (persistence-based) ────────────────────
        fc = DynamicReleaseForecastScaffold(cfg.forecast)
        temp_full = (
            shedding_precursors["mean_temperature_harmonized"]
            .merge(shedding_precursors["min_temperature_harmonized"],
                   on=[_H3, _DATE])
            .merge(shedding_precursors["max_temperature_harmonized"],
                   on=[_H3, _DATE])
        )
        tables["forecast_temperature"] = fc.generate_temperature_forecast(temp_full)
        tables["forecast_radiation"] = fc.generate_radiation_forecast(radiation)
        tables["forecast_humidity"] = fc.generate_humidity_forecast(humidity)
        wind_full = wind_speed.merge(wind_direction, on=[_H3, _DATE])
        tables["forecast_wind"] = fc.generate_wind_forecast(wind_full)

        logger.info("Dynamic-release support pipeline complete: %d tables",
                    len(tables))
        return tables
