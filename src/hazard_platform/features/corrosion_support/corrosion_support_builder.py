"""Top-level corrosion support pipeline builder.

Orchestrates mock generation, chemistry support, wetness support,
coastal/marine support, derived corrosion support, climatology,
forecast scaffolding, and validation.
"""

from __future__ import annotations

import datetime
import logging

import pandas as pd

from hazard_platform.config.models import DomainConfig
from hazard_platform.features.corrosion_support.chemistry_support_builder import (
    classify_chloride_exposure,
    classify_sulfur_exposure,
    compute_chloride_loading_index,
    compute_sulfur_loading_index,
)
from hazard_platform.features.corrosion_support.config import (
    ChemistryMappingsConfig,
    CorrosionSupportConfig,
)
from hazard_platform.features.corrosion_support.corrosion_climatology_builder import (
    CorrosionClimatologyBuilder,
)
from hazard_platform.features.corrosion_support.corrosion_mock_generator import (
    generate_mock_chloride_deposition,
    generate_mock_coastal_layers,
    generate_mock_humidity,
    generate_mock_precipitation,
    generate_mock_radiation,
    generate_mock_sulfur_deposition,
    generate_mock_temperature,
)
from hazard_platform.features.corrosion_support.marine_support_builder import (
    classify_corrosivity,
    compute_corrosion_potential_baseline,
    compute_marine_chloride,
    compute_marine_exposure,
    compute_open_water_adjacency,
    compute_salt_spray,
)
from hazard_platform.features.corrosion_support.wet_dry_cycle_builder import (
    compute_wet_dry_cycles,
)
from hazard_platform.features.corrosion_support.wetness_support_builder import (
    classify_tow,
    compute_time_of_wetness,
    compute_wet_state,
)

logger = logging.getLogger(__name__)


class CorrosionSupportPipeline:
    """Orchestrates the full atmospheric corrosion precursor data pipeline.

    Args:
        domain_config: Domain configuration.
        support_config: Corrosion support configuration.
        mappings_config: Chemistry categorical mappings.
    """

    def __init__(
        self,
        domain_config: DomainConfig,
        support_config: CorrosionSupportConfig,
        mappings_config: ChemistryMappingsConfig,
    ) -> None:
        self.domain = domain_config
        self.support = support_config
        self.mappings = mappings_config

    def run(
        self,
        grid: pd.DataFrame,
        start_date: datetime.date = datetime.date(2020, 1, 1),
        end_date: datetime.date = datetime.date(2023, 12, 31),
    ) -> dict[str, pd.DataFrame]:
        """Execute the full corrosion precursor data pipeline.

        Args:
            grid: Domain grid with h3_index_res9, centroid_lat, centroid_lon.
            start_date: Start of time series generation.
            end_date: End of time series generation.

        Returns:
            Dict mapping table name to DataFrame for all precursor tables.
        """
        logger.info("Starting corrosion support pipeline for %d cells", len(grid))
        mock_cfg = self.support.mock
        clip_cfg = self.support.clipping
        tables: dict[str, pd.DataFrame] = {}

        # ── Chemistry / deposition support ──────────────────────────
        logger.info("Generating chloride deposition...")
        cl_deps = generate_mock_chloride_deposition(
            grid, self.domain, mock_cfg, start_date, end_date,
        )
        tables["chloride_dry_deposition"] = cl_deps["dry"]
        tables["chloride_wet_deposition"] = cl_deps["wet"]
        tables["chloride_total_deposition"] = cl_deps["total"]
        tables["chloride_concentration"] = cl_deps["concentration"]

        logger.info("Generating sulfur deposition...")
        s_deps = generate_mock_sulfur_deposition(
            grid, self.domain, mock_cfg, start_date, end_date,
        )
        tables["sulfur_dioxide_dry_deposition"] = s_deps["dry"]
        tables["sulfur_nitrogen_wet_deposition"] = s_deps["wet"]

        # ── Meteorological wetness support ──────────────────────────
        logger.info("Generating humidity support...")
        hum = generate_mock_humidity(
            grid, self.domain, mock_cfg, start_date, end_date,
        )
        tables["humidity_support"] = hum["support"]
        tables["min_humidity"] = hum["min"]
        tables["max_humidity"] = hum["max"]
        tables["specific_humidity"] = hum["specific"]

        logger.info("Generating precipitation...")
        tables["precipitation"] = generate_mock_precipitation(
            grid, self.domain, mock_cfg, start_date, end_date,
        )

        logger.info("Generating temperature...")
        tables["temperature"] = generate_mock_temperature(
            grid, self.domain, mock_cfg, start_date, end_date,
        )

        logger.info("Generating radiation...")
        tables["radiation"] = generate_mock_radiation(
            grid, self.domain, mock_cfg, start_date, end_date,
        )

        # ── Coastal / marine support ────────────────────────────────
        logger.info("Generating coastal layers...")
        coastal = generate_mock_coastal_layers(grid, self.domain, mock_cfg)
        tables["distance_to_coast"] = coastal["distance_to_coast"]
        tables["marine_exposure_raw"] = coastal["marine_exposure"]
        tables["salt_spray_raw"] = coastal["salt_spray"]
        tables["open_water_adjacency_raw"] = coastal["open_water_adjacency"]

        # Recompute from distance with config-driven parameters
        dist_km = coastal["distance_to_coast"]["distance_to_coast_km"]
        tables["marine_exposure_support"] = pd.DataFrame({
            "h3_index_res9": grid["h3_index_res9"],
            "marine_exposure_index": compute_marine_exposure(
                dist_km, self.support.marine, clip_cfg,
            ).values,
        })
        tables["salt_spray_support"] = pd.DataFrame({
            "h3_index_res9": grid["h3_index_res9"],
            "salt_spray_index": compute_salt_spray(
                dist_km, self.support.marine, clip_cfg,
            ).values,
        })
        tables["open_water_adjacency"] = pd.DataFrame({
            "h3_index_res9": grid["h3_index_res9"],
            "open_water_adjacency_index": compute_open_water_adjacency(
                dist_km, self.support.marine,
            ).values,
        })

        # ── Derived corrosion support ───────────────────────────────
        logger.info("Computing derived corrosion support...")

        # Chloride loading index (join on h3 + date)
        cl_merged = cl_deps["dry"].merge(
            cl_deps["wet"], on=["h3_index_res9", "date"],
        ).merge(
            cl_deps["concentration"], on=["h3_index_res9", "date"],
        )
        cl_loading = compute_chloride_loading_index(
            cl_merged["chloride_dry_mg_m2_day"],
            cl_merged["chloride_wet_mg_m2_day"],
            cl_merged["chloride_concentration_mg_l"],
            self.support.chemistry_weights,
            clip_cfg,
        )
        cl_regime = classify_chloride_exposure(cl_loading, self.mappings)
        tables["chloride_loading_index"] = pd.DataFrame({
            "h3_index_res9": cl_merged["h3_index_res9"],
            "date": cl_merged["date"],
            "chloride_loading_index": cl_loading.values,
            "chloride_exposure_regime": cl_regime.values,
        })

        # Sulfur loading index
        s_merged = s_deps["dry"].merge(
            s_deps["wet"], on=["h3_index_res9", "date"],
        )
        s_loading = compute_sulfur_loading_index(
            s_merged["sulfur_dry_mg_m2_day"],
            s_merged["sulfur_nitrogen_wet_mg_m2_day"],
            self.support.chemistry_weights,
            clip_cfg,
        )
        s_regime = classify_sulfur_exposure(s_loading, self.mappings)
        tables["sulfur_loading_index"] = pd.DataFrame({
            "h3_index_res9": s_merged["h3_index_res9"],
            "date": s_merged["date"],
            "sulfur_loading_index": s_loading.values,
            "sulfur_exposure_regime": s_regime.values,
        })

        # Time of wetness
        met_merged = hum["support"].merge(
            tables["precipitation"], on=["h3_index_res9", "date"],
        ).merge(
            tables["temperature"], on=["h3_index_res9", "date"],
        )
        tow = compute_time_of_wetness(
            met_merged["relative_humidity_mean_pct"],
            met_merged["relative_humidity_max_pct"],
            met_merged["precipitation_mm"],
            met_merged["temperature_mean_c"],
            self.support.wetness,
            clip_cfg,
        )
        tow_class = classify_tow(tow, self.mappings)
        tables["time_of_wetness_support"] = pd.DataFrame({
            "h3_index_res9": met_merged["h3_index_res9"],
            "date": met_merged["date"],
            "tow_fraction": tow.values,
            "tow_class": tow_class.values,
        })

        # Wet state and wet-dry cycles
        wet_state = compute_wet_state(
            met_merged["relative_humidity_mean_pct"],
            met_merged["precipitation_mm"],
            self.support.wetness,
        )
        wet_dry_cycles = compute_wet_dry_cycles(
            wet_state,
            met_merged["h3_index_res9"],
            met_merged["date"],
            window_days=30,
            clipping=clip_cfg,
        )
        tables["wet_dry_cycle_support"] = pd.DataFrame({
            "h3_index_res9": met_merged["h3_index_res9"],
            "date": met_merged["date"],
            "wet_dry_cycle_count_30d": wet_dry_cycles.values,
            "wet_state": wet_state.values,
        })

        # Marine chloride
        # Expand marine exposure to match time series length
        cl_with_marine = tables["chloride_loading_index"].merge(
            tables["marine_exposure_support"], on="h3_index_res9",
        )
        marine_cl = compute_marine_chloride(
            cl_with_marine["chloride_loading_index"],
            cl_with_marine["marine_exposure_index"],
            self.support.marine,
            clip_cfg,
        )
        tables["marine_chloride_support"] = pd.DataFrame({
            "h3_index_res9": cl_with_marine["h3_index_res9"],
            "date": cl_with_marine["date"],
            "marine_chloride_index": marine_cl.values,
        })

        # Corrosion potential baseline
        baseline_merged = tables["time_of_wetness_support"].merge(
            tables["chloride_loading_index"][["h3_index_res9", "date", "chloride_loading_index"]],
            on=["h3_index_res9", "date"],
        ).merge(
            tables["sulfur_loading_index"][["h3_index_res9", "date", "sulfur_loading_index"]],
            on=["h3_index_res9", "date"],
        ).merge(
            tables["temperature"][["h3_index_res9", "date", "temperature_mean_c"]],
            on=["h3_index_res9", "date"],
        )
        corr_baseline = compute_corrosion_potential_baseline(
            baseline_merged["tow_fraction"],
            baseline_merged["chloride_loading_index"],
            baseline_merged["sulfur_loading_index"],
            baseline_merged["temperature_mean_c"],
            clip_cfg,
        )
        corr_category = classify_corrosivity(
            corr_baseline, self.mappings.corrosivity_category,
        )
        tables["corrosion_potential_baseline"] = pd.DataFrame({
            "h3_index_res9": baseline_merged["h3_index_res9"],
            "date": baseline_merged["date"],
            "corrosion_baseline_index": corr_baseline.values,
            "corrosivity_category": corr_category.values,
        })

        # ── Climatology ─────────────────────────────────────────────
        logger.info("Building climatology...")
        clim_builder = CorrosionClimatologyBuilder(self.support.climatology)

        tables["chloride_climatology"] = clim_builder.build_chloride_climatology(
            tables["chloride_loading_index"],
        )
        tables["sulfur_climatology"] = clim_builder.build_sulfur_climatology(
            tables["sulfur_loading_index"],
        )

        # Wetness climatology needs both TOW and cycles
        wetness_for_clim = tables["time_of_wetness_support"].merge(
            tables["wet_dry_cycle_support"][["h3_index_res9", "date", "wet_dry_cycle_count_30d"]],
            on=["h3_index_res9", "date"],
        )
        tables["wetness_climatology"] = clim_builder.build_wetness_climatology(
            wetness_for_clim,
        )

        tables["corrosion_percentiles"] = clim_builder.build_corrosion_percentiles(
            tables["corrosion_potential_baseline"],
        )

        # Corrosion threshold support (static per exposure regime)
        threshold_records = []
        for regime in ["low", "moderate", "high", "severe"]:
            threshold_records.append({
                "exposure_regime": regime,
                "tow_threshold": {"low": 0.3, "moderate": 0.45, "high": 0.6, "severe": 0.75}[regime],
                "chloride_threshold": {"low": 10.0, "moderate": 30.0, "high": 60.0, "severe": 100.0}[regime],
                "sulfur_threshold": {"low": 5.0, "moderate": 15.0, "high": 30.0, "severe": 50.0}[regime],
                "corrosion_baseline_threshold": {"low": 0.2, "moderate": 0.4, "high": 0.6, "severe": 0.8}[regime],
            })
        tables["corrosion_threshold_support"] = pd.DataFrame(threshold_records)

        logger.info(
            "Corrosion support pipeline complete: %d tables", len(tables),
        )
        return tables
