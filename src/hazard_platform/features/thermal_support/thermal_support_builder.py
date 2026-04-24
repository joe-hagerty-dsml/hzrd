"""Top-level thermal support pipeline builder.

Orchestrates mock generation, temperature derivation, thermal cycle
computation, degree-day support, climatology, forecast scaffolding,
and validation.
"""

from __future__ import annotations

import datetime
import logging

import pandas as pd

from hazard_platform.config.models import DomainConfig
from hazard_platform.features.thermal_support.config import ThermalSupportConfig
from hazard_platform.features.thermal_support.degree_day_builder import (
    compute_cooling_degree_days,
    compute_heating_degree_days,
)
from hazard_platform.features.thermal_support.temperature_support_builder import (
    derive_mean_temperature,
    validate_tmin_tmax,
)
from hazard_platform.features.thermal_support.thermal_baseline_builder import (
    compute_solar_thermal_loading,
    compute_thermal_favorability_baseline,
)
from hazard_platform.features.thermal_support.thermal_climatology_builder import (
    ThermalClimatologyBuilder,
)
from hazard_platform.features.thermal_support.thermal_cycle_builder import (
    compute_diurnal_range,
    compute_freeze_flags,
    compute_freeze_thaw_cycle,
    compute_hot_day_flags,
)
from hazard_platform.features.thermal_support.thermal_mock_generator import (
    generate_mock_humidity,
    generate_mock_radiation,
    generate_mock_temperature,
    generate_mock_vpd,
)

logger = logging.getLogger(__name__)


class ThermalSupportPipeline:
    """Orchestrates the full thermal stress precursor data pipeline.

    Args:
        domain_config: Domain configuration.
        support_config: Thermal support configuration.
    """

    def __init__(
        self,
        domain_config: DomainConfig,
        support_config: ThermalSupportConfig,
    ) -> None:
        self.domain = domain_config
        self.support = support_config

    def run(
        self,
        grid: pd.DataFrame,
        start_date: datetime.date = datetime.date(2020, 1, 1),
        end_date: datetime.date = datetime.date(2023, 12, 31),
    ) -> dict[str, pd.DataFrame]:
        """Execute the full thermal precursor data pipeline.

        Args:
            grid: Domain grid with h3_index_res9, centroid_lat, centroid_lon.
            start_date: Start of time series generation.
            end_date: End of time series generation.

        Returns:
            Dict mapping table name to DataFrame for all precursor tables.
        """
        logger.info("Starting thermal support pipeline for %d cells", len(grid))
        mock_cfg = self.support.mock
        thresh = self.support.thresholds
        clip_cfg = self.support.clipping
        cycle_cfg = self.support.cycle
        tables: dict[str, pd.DataFrame] = {}

        # ── Temperature forcing ─────────────────────────────────────
        logger.info("Generating temperature forcing...")
        temps = generate_mock_temperature(grid, self.domain, mock_cfg, start_date, end_date)
        tables["min_temperature"] = temps["min"]
        tables["max_temperature"] = temps["max"]
        tables["mean_temperature"] = temps["mean"]

        # ── Radiation ───────────────────────────────────────────────
        logger.info("Generating radiation...")
        tables["radiation"] = generate_mock_radiation(grid, self.domain, mock_cfg, start_date, end_date)

        # ── Humidity ────────────────────────────────────────────────
        logger.info("Generating humidity support...")
        hum = generate_mock_humidity(grid, self.domain, mock_cfg, start_date, end_date)
        tables["humidity_support"] = hum["support"]
        tables["min_humidity"] = hum["min"]
        tables["max_humidity"] = hum["max"]

        # ── VPD ─────────────────────────────────────────────────────
        logger.info("Generating VPD...")
        tables["vpd"] = generate_mock_vpd(grid, self.domain, mock_cfg, start_date, end_date)

        # ── Derived thermal support ─────────────────────────────────
        logger.info("Computing derived thermal support...")

        # Merge temp tables
        temp_merged = temps["min"].merge(
            temps["max"], on=["h3_index_res9", "date"],
        ).merge(
            temps["mean"], on=["h3_index_res9", "date"],
        )

        # Validate and clean
        t_min_clean, t_max_clean = validate_tmin_tmax(
            temp_merged["temperature_min_c"],
            temp_merged["temperature_max_c"],
            clip_cfg,
        )
        t_mean = derive_mean_temperature(t_min_clean, t_max_clean)

        # Diurnal range
        diurnal = compute_diurnal_range(t_min_clean, t_max_clean, cycle_cfg)
        tables["diurnal_temperature_range"] = pd.DataFrame({
            "h3_index_res9": temp_merged["h3_index_res9"],
            "date": temp_merged["date"],
            "diurnal_range_c": diurnal.values,
        })

        # Hot day flags
        hot_flags = compute_hot_day_flags(t_max_clean, thresh)
        tables["hot_day_threshold"] = pd.DataFrame({
            "h3_index_res9": temp_merged["h3_index_res9"],
            "date": temp_merged["date"],
            "is_hot_day": hot_flags["is_hot_day"].values,
            "is_extreme_hot_day": hot_flags["is_extreme_hot_day"].values,
        })

        # Freeze flags
        freeze_flags = compute_freeze_flags(t_min_clean, thresh)
        tables["freeze_threshold"] = pd.DataFrame({
            "h3_index_res9": temp_merged["h3_index_res9"],
            "date": temp_merged["date"],
            "is_freeze_day": freeze_flags["is_freeze_day"].values,
            "is_hard_freeze_day": freeze_flags["is_hard_freeze_day"].values,
        })

        # Thermal cycle (freeze-thaw)
        ft_cycle = compute_freeze_thaw_cycle(t_min_clean, t_max_clean, cycle_cfg)
        tables["thermal_cycle"] = pd.DataFrame({
            "h3_index_res9": temp_merged["h3_index_res9"],
            "date": temp_merged["date"],
            "freeze_thaw_cycle": ft_cycle.values,
            "diurnal_range_c": diurnal.values,
        })

        # Degree days
        hdd = compute_heating_degree_days(t_mean, thresh, clip_cfg)
        tables["heating_degree"] = pd.DataFrame({
            "h3_index_res9": temp_merged["h3_index_res9"],
            "date": temp_merged["date"],
            "hdd": hdd.values,
        })

        cdd = compute_cooling_degree_days(t_mean, thresh, clip_cfg)
        tables["cooling_degree"] = pd.DataFrame({
            "h3_index_res9": temp_merged["h3_index_res9"],
            "date": temp_merged["date"],
            "cdd": cdd.values,
        })

        # Solar thermal loading
        temp_rad_vpd = temp_merged.merge(
            tables["radiation"], on=["h3_index_res9", "date"],
        ).merge(
            tables["vpd"], on=["h3_index_res9", "date"],
        )
        solar_loading = compute_solar_thermal_loading(
            temp_rad_vpd["radiation_wm2"],
            t_mean,
            temp_rad_vpd["vpd_kpa"],
            clip_cfg,
        )
        tables["solar_thermal_loading"] = pd.DataFrame({
            "h3_index_res9": temp_rad_vpd["h3_index_res9"],
            "date": temp_rad_vpd["date"],
            "solar_thermal_loading_index": solar_loading.values,
        })

        # Thermal favorability baseline
        temp_rad = temp_merged.merge(
            tables["radiation"], on=["h3_index_res9", "date"],
        )
        thermal_fav = compute_thermal_favorability_baseline(
            t_mean, diurnal,
            temp_rad["radiation_wm2"],
            clip_cfg,
        )
        tables["thermal_favorability_baseline"] = pd.DataFrame({
            "h3_index_res9": temp_merged["h3_index_res9"],
            "date": temp_merged["date"],
            "thermal_favorability_index": thermal_fav.values,
        })

        # ── Climatology ─────────────────────────────────────────────
        logger.info("Building climatology...")
        clim_builder = ThermalClimatologyBuilder(self.support.climatology)

        # Temperature climatology needs all temp columns + diurnal
        clim_input = temp_merged.copy()
        clim_input["temperature_min_c"] = t_min_clean.values
        clim_input["temperature_max_c"] = t_max_clean.values
        clim_input["temperature_mean_c"] = t_mean.values
        clim_input["diurnal_range_c"] = diurnal.values

        tables["temperature_climatology"] = clim_builder.build_temperature_climatology(clim_input)
        tables["temperature_percentiles"] = clim_builder.build_temperature_percentiles(clim_input)

        tables["heat_threshold_baseline"] = clim_builder.build_heat_threshold_baseline(
            tables["hot_day_threshold"],
            tables["cooling_degree"],
        )
        tables["cold_threshold_baseline"] = clim_builder.build_cold_threshold_baseline(
            tables["freeze_threshold"],
            tables["heating_degree"],
        )
        tables["thermal_cycle_climatology"] = clim_builder.build_thermal_cycle_climatology(
            tables["thermal_cycle"],
        )

        logger.info("Thermal support pipeline complete: %d tables", len(tables))
        return tables
