"""Top-level ice accretion support pipeline builder."""

from __future__ import annotations

import datetime
import logging

import pandas as pd

from hazard_platform.config.models import DomainConfig
from hazard_platform.features.ice_support.config import IcingSupportConfig
from hazard_platform.features.ice_support.freezing_support_builder import (
    compute_freezing_opportunity,
    compute_near_freezing_flag,
    compute_near_freezing_precipitation,
)
from hazard_platform.features.ice_support.icing_baseline_builder import compute_icing_baseline
from hazard_platform.features.ice_support.icing_climatology_builder import IcingClimatologyBuilder
from hazard_platform.features.ice_support.icing_efficiency_builder import compute_icing_efficiency
from hazard_platform.features.ice_support.ice_mock_generator import (
    generate_mock_humidity,
    generate_mock_precipitation,
    generate_mock_temperature,
    generate_mock_wind,
)
from hazard_platform.features.ice_support.liquid_equivalent_builder import (
    compute_liquid_equivalent,
    compute_precipitation_phase,
)
from hazard_platform.features.ice_support.wetness_support_builder import compute_wetness_retention

logger = logging.getLogger(__name__)


class IceSupportPipeline:
    """Orchestrates the full ice accretion precursor data pipeline."""

    def __init__(self, domain_config: DomainConfig, support_config: IcingSupportConfig) -> None:
        self.domain = domain_config
        self.support = support_config

    def run(
        self, grid: pd.DataFrame,
        start_date: datetime.date = datetime.date(2020, 1, 1),
        end_date: datetime.date = datetime.date(2023, 12, 31),
    ) -> dict[str, pd.DataFrame]:
        logger.info("Starting ice support pipeline for %d cells", len(grid))
        mock_cfg = self.support.mock
        freeze_cfg = self.support.freezing
        phase_cfg = self.support.precip_phase
        eff_cfg = self.support.efficiency
        clip_cfg = self.support.clipping
        tables: dict[str, pd.DataFrame] = {}

        # ── Temperature forcing ─────────────────────────────────────
        logger.info("Generating temperature forcing...")
        temps = generate_mock_temperature(grid, self.domain, mock_cfg, start_date, end_date)
        tables["min_temperature"] = temps["min"]
        tables["max_temperature"] = temps["max"]
        tables["mean_temperature"] = temps["mean"]

        # ── Precipitation ───────────────────────────────────────────
        logger.info("Generating precipitation...")
        tables["precipitation"] = generate_mock_precipitation(grid, self.domain, mock_cfg, start_date, end_date)

        # ── Humidity ────────────────────────────────────────────────
        logger.info("Generating humidity...")
        hum = generate_mock_humidity(grid, self.domain, mock_cfg, start_date, end_date)
        tables["humidity_support"] = hum["support"]
        tables["min_humidity"] = hum["min"]
        tables["max_humidity"] = hum["max"]
        tables["specific_humidity"] = hum["specific"]

        # ── Wind ────────────────────────────────────────────────────
        logger.info("Generating wind...")
        wind = generate_mock_wind(grid, self.domain, mock_cfg, start_date, end_date)
        tables["wind_speed"] = wind["speed"]
        tables["wind_direction"] = wind["direction"]
        tables["gust_factor"] = wind["gust"]

        # ── Derived icing support ───────────────────────────────────
        logger.info("Computing derived icing support...")

        # Merge temperature tables
        temp_merged = temps["min"].merge(temps["max"], on=["h3_index_res9", "date"]).merge(
            temps["mean"], on=["h3_index_res9", "date"])

        # Freezing opportunity
        f_opp = compute_freezing_opportunity(
            temp_merged["temperature_mean_c"], temp_merged["temperature_min_c"],
            temp_merged["temperature_max_c"], freeze_cfg, clip_cfg)
        nf_flag = compute_near_freezing_flag(temp_merged["temperature_mean_c"], freeze_cfg)
        tables["freezing_opportunity"] = pd.DataFrame({
            "h3_index_res9": temp_merged["h3_index_res9"],
            "date": temp_merged["date"],
            "freezing_opportunity": f_opp.values,
            "near_freezing_flag": nf_flag.values,
        })

        # Near-freezing precipitation
        precip_merged = temp_merged.merge(tables["precipitation"], on=["h3_index_res9", "date"])
        nf_precip = compute_near_freezing_precipitation(
            precip_merged["precipitation_mm"], f_opp, clip_cfg)
        tables["near_freezing_precipitation"] = pd.DataFrame({
            "h3_index_res9": precip_merged["h3_index_res9"],
            "date": precip_merged["date"],
            "near_freezing_precip_mm": nf_precip.values,
        })

        # Wetness retention
        hum_temp = hum["support"].merge(temps["mean"], on=["h3_index_res9", "date"])
        w_ret = compute_wetness_retention(
            hum_temp["relative_humidity_mean_pct"], hum_temp["temperature_mean_c"], clip_cfg)
        tables["wetness_retention"] = pd.DataFrame({
            "h3_index_res9": hum_temp["h3_index_res9"],
            "date": hum_temp["date"],
            "wetness_retention_index": w_ret.values,
        })

        # Icing efficiency
        full_merged = hum_temp.merge(wind["speed"], on=["h3_index_res9", "date"])
        eta = compute_icing_efficiency(
            full_merged["temperature_mean_c"], full_merged["relative_humidity_mean_pct"],
            full_merged["wind_speed_mps"], eff_cfg, clip_cfg)
        tables["icing_efficiency"] = pd.DataFrame({
            "h3_index_res9": full_merged["h3_index_res9"],
            "date": full_merged["date"],
            "icing_efficiency": eta.values,
        })

        # Liquid equivalent precipitation
        phase = compute_precipitation_phase(
            precip_merged["precipitation_mm"], precip_merged["temperature_mean_c"], phase_cfg)
        liq_eq = compute_liquid_equivalent(
            precip_merged["precipitation_mm"], phase["rain_fraction"], clip_cfg)
        tables["precip_liquid_equivalent"] = pd.DataFrame({
            "h3_index_res9": precip_merged["h3_index_res9"],
            "date": precip_merged["date"],
            "liquid_equivalent_mm": liq_eq.values,
            "rain_fraction": phase["rain_fraction"].values,
            "snow_fraction": phase["snow_fraction"].values,
            "freezing_rain_fraction": phase["freezing_rain_fraction"].values,
        })

        # Icing baseline
        baseline_merged = tables["near_freezing_precipitation"].merge(
            tables["icing_efficiency"], on=["h3_index_res9", "date"]).merge(
            tables["wetness_retention"], on=["h3_index_res9", "date"])
        i_base = compute_icing_baseline(
            baseline_merged["near_freezing_precip_mm"],
            baseline_merged["icing_efficiency"],
            baseline_merged["wetness_retention_index"], clip_cfg)
        tables["icing_favorability_baseline"] = pd.DataFrame({
            "h3_index_res9": baseline_merged["h3_index_res9"],
            "date": baseline_merged["date"],
            "icing_baseline_index": i_base.values,
        })

        # ── Climatology ─────────────────────────────────────────────
        logger.info("Building climatology...")
        clim = IcingClimatologyBuilder(self.support.climatology)
        tables["icing_climatology"] = clim.build_icing_climatology(
            tables["icing_favorability_baseline"], tables["freezing_opportunity"],
            tables["near_freezing_precipitation"])
        tables["icing_percentiles"] = clim.build_icing_percentiles(tables["icing_favorability_baseline"])
        tables["freezing_baseline"] = clim.build_freezing_baseline(
            tables["freezing_opportunity"], tables["near_freezing_precipitation"])

        # Phase threshold support (static)
        tables["precipitation_phase_threshold"] = pd.DataFrame({
            "rain_threshold_c": [phase_cfg.rain_threshold_c],
            "snow_threshold_c": [phase_cfg.snow_threshold_c],
            "mixed_band_width_c": [phase_cfg.mixed_band_width_c],
        })

        # Icing threshold support (static per regime)
        threshold_records = []
        for regime, vals in [
            ("low", (0.1, 0.15, 0.1)), ("moderate", (0.3, 0.35, 0.25)),
            ("high", (0.5, 0.55, 0.45)), ("severe", (0.7, 0.75, 0.65)),
        ]:
            threshold_records.append({
                "exposure_regime": regime,
                "icing_efficiency_threshold": vals[0],
                "freezing_opportunity_threshold": vals[1],
                "icing_baseline_threshold": vals[2],
            })
        tables["icing_threshold"] = pd.DataFrame(threshold_records)

        logger.info("Ice support pipeline complete: %d tables", len(tables))
        return tables
