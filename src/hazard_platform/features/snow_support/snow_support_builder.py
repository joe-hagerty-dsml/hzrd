"""Top-level snow support pipeline builder."""

from __future__ import annotations

import datetime
import logging

import pandas as pd

from hazard_platform.config.models import DomainConfig
from hazard_platform.features.snow_support.config import SnowSupportConfig
from hazard_platform.features.snow_support.snow_climatology_builder import SnowClimatologyBuilder
from hazard_platform.features.snow_support.snow_derived_builder import (
    compute_precip_phase, compute_radial_snow_baseline, compute_snow_density,
    compute_sticking_efficiency, compute_wet_snow_precip, compute_wet_snow_temp_band,
    compute_wetness_retention,
)
from hazard_platform.features.snow_support.snow_mock_generator import (
    generate_mock_humidity, generate_mock_precipitation, generate_mock_radiation,
    generate_mock_temperature, generate_mock_wind,
)

logger = logging.getLogger(__name__)


class SnowSupportPipeline:
    """Orchestrates the full wet snow precursor data pipeline."""

    def __init__(self, domain_config: DomainConfig, support_config: SnowSupportConfig) -> None:
        self.domain = domain_config
        self.support = support_config

    def run(
        self, grid: pd.DataFrame,
        start_date: datetime.date = datetime.date(2020, 1, 1),
        end_date: datetime.date = datetime.date(2023, 12, 31),
    ) -> dict[str, pd.DataFrame]:
        logger.info("Starting snow support pipeline for %d cells", len(grid))
        mcfg = self.support.mock; clip = self.support.clipping
        tables: dict[str, pd.DataFrame] = {}

        # Source forcing
        temps = generate_mock_temperature(grid, self.domain, mcfg, start_date, end_date)
        tables["min_temperature"] = temps["min"]
        tables["max_temperature"] = temps["max"]
        tables["mean_temperature"] = temps["mean"]
        tables["precipitation"] = generate_mock_precipitation(grid, self.domain, mcfg, start_date, end_date)
        hum = generate_mock_humidity(grid, self.domain, mcfg, start_date, end_date)
        tables["humidity_support"] = hum["support"]
        tables["specific_humidity"] = hum["specific"]
        wind = generate_mock_wind(grid, self.domain, mcfg, start_date, end_date)
        tables["wind_speed"] = wind["speed"]
        tables["wind_direction"] = wind["direction"]
        tables["radiation"] = generate_mock_radiation(grid, self.domain, mcfg, start_date, end_date)

        # Derived
        logger.info("Computing derived snow support...")
        tm = temps["mean"]; h3d = "h3_index_res9"

        # Wet snow temp band
        wet_band = compute_wet_snow_temp_band(tm["temperature_mean_c"], self.support.wet_temp, clip)
        tables["wet_snow_temperature_support"] = pd.DataFrame({
            h3d: tm[h3d], "date": tm["date"], "wet_snow_temp_band": wet_band.values})

        # Precip phase
        phase = compute_precip_phase(tm["temperature_mean_c"], self.support.precip_phase)
        tables["precip_phase_support"] = pd.DataFrame({
            h3d: tm[h3d], "date": tm["date"],
            "snow_fraction": phase["snow_fraction"].values,
            "rain_fraction": phase["rain_fraction"].values})

        # Wet snow precip
        precip_m = tables["precipitation"].merge(tables["precip_phase_support"], on=[h3d, "date"])
        precip_m2 = precip_m.merge(tables["wet_snow_temperature_support"], on=[h3d, "date"])
        ws_precip = compute_wet_snow_precip(precip_m2["precipitation_mm"], precip_m2["snow_fraction"], precip_m2["wet_snow_temp_band"])
        tables["wet_snow_precip_support"] = pd.DataFrame({
            h3d: precip_m2[h3d], "date": precip_m2["date"], "wet_snow_precip_mm": ws_precip.values})

        # Sticking efficiency
        full = tables["wet_snow_temperature_support"].merge(hum["support"], on=[h3d, "date"]).merge(wind["speed"], on=[h3d, "date"])
        eta = compute_sticking_efficiency(full["wet_snow_temp_band"], full["relative_humidity_mean_pct"],
                                           full["wind_speed_mps"], self.support.sticking, clip)
        tables["snow_sticking_efficiency_support"] = pd.DataFrame({
            h3d: full[h3d], "date": full["date"], "sticking_efficiency": eta.values})

        # Wetness retention
        hum_wb = hum["support"].merge(tables["wet_snow_temperature_support"], on=[h3d, "date"])
        wret = compute_wetness_retention(hum_wb["relative_humidity_mean_pct"], hum_wb["wet_snow_temp_band"], clip)
        tables["snow_wetness_retention_support"] = pd.DataFrame({
            h3d: hum_wb[h3d], "date": hum_wb["date"], "wetness_retention": wret.values})

        # Radial baseline
        bl_m = tables["wet_snow_precip_support"].merge(
            tables["snow_sticking_efficiency_support"], on=[h3d, "date"]).merge(
            tables["snow_wetness_retention_support"], on=[h3d, "date"])
        baseline = compute_radial_snow_baseline(bl_m["wet_snow_precip_mm"], bl_m["sticking_efficiency"], bl_m["wetness_retention"], clip)
        tables["radial_snow_baseline_support"] = pd.DataFrame({
            h3d: bl_m[h3d], "date": bl_m["date"], "radial_snow_baseline": baseline.values})

        # Snow density
        dens_m = tm.merge(hum["support"], on=[h3d, "date"])
        density = compute_snow_density(dens_m["temperature_mean_c"], dens_m["relative_humidity_mean_pct"], self.support.density)
        tables["snow_density_support"] = pd.DataFrame({
            h3d: dens_m[h3d], "date": dens_m["date"], "snow_density_kg_m3": density.values})

        # Climatology
        logger.info("Building climatology...")
        clim = SnowClimatologyBuilder(self.support.climatology)
        tables["snow_climatology"] = clim.build_snow_climatology(
            tables["radial_snow_baseline_support"], tables["wet_snow_precip_support"])
        tables["snow_percentiles"] = clim.build_snow_percentiles(tables["radial_snow_baseline_support"])

        # Threshold support (static)
        tables["snow_threshold_support"] = pd.DataFrame([
            {"exposure_regime": r, "sticking_threshold": st, "baseline_threshold": bt}
            for r, st, bt in [("low", 0.1, 0.1), ("moderate", 0.3, 0.25),
                               ("high", 0.5, 0.45), ("severe", 0.7, 0.65)]
        ])

        logger.info("Snow support pipeline complete: %d tables", len(tables))
        return tables
