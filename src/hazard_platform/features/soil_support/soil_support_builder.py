"""Top-level soil support pipeline builder.

Orchestrates mock generation, soil property derivation, hydrologic support
computation, climatology, forecast scaffolding, and validation.
"""

from __future__ import annotations

import datetime
import logging

import pandas as pd

from hazard_platform.config.models import DomainConfig
from hazard_platform.features.soil_support.config import (
    SoilClippingConfig,
    SoilMappingsConfig,
    SoilSupportConfig,
)
from hazard_platform.features.soil_support.hydrologic_support_builder import (
    compute_drainage_factor,
    compute_infiltration_capacity,
    compute_lateral_redistribution,
    compute_runoff_coefficient,
    compute_saturation_thresholds,
    compute_storage_capacity,
    compute_surface_wetness_index,
    compute_twi,
)
from hazard_platform.features.soil_support.soil_climatology_builder import (
    PrecipitationClimatologyBuilder,
)
from hazard_platform.features.soil_support.soil_mock_generator import (
    generate_mock_met_scalars,
    generate_mock_precipitation,
    generate_mock_soil_properties,
    generate_mock_temperature,
    generate_mock_terrain_hydrology,
)

logger = logging.getLogger(__name__)


class SoilSupportPipeline:
    """Orchestrates the full soil saturation precursor data pipeline.

    Args:
        domain_config: Domain configuration.
        support_config: Soil support configuration.
        mappings_config: Soil categorical mappings.
    """

    def __init__(
        self,
        domain_config: DomainConfig,
        support_config: SoilSupportConfig,
        mappings_config: SoilMappingsConfig,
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
        """Execute the full precursor data pipeline.

        Args:
            grid: Domain grid with h3_index_res9, centroid_lat, centroid_lon.
            start_date: Start of time series generation.
            end_date: End of time series generation.

        Returns:
            Dict mapping table name to DataFrame for all precursor tables.
        """
        logger.info("Starting soil support pipeline for %d cells", len(grid))
        mock_cfg = self.support.mock
        clip_cfg = self.support.clipping
        tables: dict[str, pd.DataFrame] = {}

        # ── Meteorological forcing ──────────────────────────────────
        logger.info("Generating meteorological forcing...")
        tables["precipitation"] = generate_mock_precipitation(
            grid, self.domain, mock_cfg, start_date, end_date,
        )
        tables["temperature"] = generate_mock_temperature(
            grid, self.domain, mock_cfg, start_date, end_date,
        )
        met_scalars = generate_mock_met_scalars(
            grid, self.domain, mock_cfg, start_date, end_date,
        )
        tables["vpd"] = met_scalars["vpd"]
        tables["radiation"] = met_scalars["radiation"]
        tables["humidity"] = met_scalars["humidity"]

        # ── Soil properties ─────────────────────────────────────────
        logger.info("Generating soil properties...")
        soil_props = generate_mock_soil_properties(grid, self.domain, mock_cfg)
        for key, df in soil_props.items():
            tables[f"soil_{key}"] = df

        # ── Terrain hydrology ───────────────────────────────────────
        logger.info("Generating terrain hydrology...")
        terrain_hydro = generate_mock_terrain_hydrology(grid, self.domain, mock_cfg)
        for key, df in terrain_hydro.items():
            tables[key] = df

        # ── Derived hydrologic support ──────────────────────────────
        logger.info("Computing derived hydrologic support...")
        sp = soil_props

        # Infiltration capacity
        tables["infiltration_capacity"] = pd.DataFrame({
            "h3_index_res9": grid["h3_index_res9"],
            "infiltration_capacity_mm_hr": compute_infiltration_capacity(
                sp["hydrologic_group"]["hydrologic_group"],
                sp["texture"]["texture_class"],
                sp["drainage_class"]["drainage_class"],
                self.mappings, clip_cfg,
            ),
        })

        # Storage capacity (use AWC * effective depth)
        soil_depth = pd.Series(
            mock_cfg.soil_depth_range_cm[0]
            + (mock_cfg.soil_depth_range_cm[1] - mock_cfg.soil_depth_range_cm[0])
            * 0.5,
            index=sp["awc"].index,
        )  # simplified uniform depth for precursor
        tables["storage_capacity"] = pd.DataFrame({
            "h3_index_res9": grid["h3_index_res9"],
            "storage_capacity_mm": compute_storage_capacity(
                sp["awc"]["awc_cm_cm"], soil_depth,
                sp["restrictive_depth"]["restrictive_depth_cm"],
                sp["texture"]["texture_class"],
                self.mappings, clip_cfg,
            ),
        })

        # Runoff coefficient
        slope_rad = pd.Series(0.05, index=grid.index)  # placeholder slope
        tables["runoff_coefficient"] = pd.DataFrame({
            "h3_index_res9": grid["h3_index_res9"],
            "runoff_coefficient": compute_runoff_coefficient(
                sp["hydrologic_group"]["hydrologic_group"],
                slope_rad, sp["drainage_class"]["drainage_class"],
                self.mappings, clip_cfg,
            ),
        })

        # Drainage factor
        tables["drainage_factor"] = pd.DataFrame({
            "h3_index_res9": grid["h3_index_res9"],
            "drainage_factor": compute_drainage_factor(
                sp["drainage_class"]["drainage_class"],
                sp["permeability"]["permeability_um_s"],
                sp["restrictive_depth"]["restrictive_depth_cm"],
                self.mappings, clip_cfg,
            ),
        })

        # TWI (from mocked terrain hydrology)
        th = terrain_hydro
        tables["twi_derived"] = pd.DataFrame({
            "h3_index_res9": grid["h3_index_res9"],
            "twi": th["twi"]["twi"],
        })

        # Surface wetness
        tables["surface_wetness"] = pd.DataFrame({
            "h3_index_res9": grid["h3_index_res9"],
            "surface_wetness_index": compute_surface_wetness_index(
                th["twi"]["twi"],
                tables["drainage_factor"]["drainage_factor"],
                tables["storage_capacity"]["storage_capacity_mm"],
            ),
        })

        # Lateral redistribution
        tables["lateral_redistribution"] = pd.DataFrame({
            "h3_index_res9": grid["h3_index_res9"],
            "lateral_redistribution_factor": compute_lateral_redistribution(
                th["flow_accumulation"]["flow_accumulation_cells"],
                th["relief_position"]["relief_position"],
                slope_rad,
            ),
        })

        # Saturation thresholds
        th_cfg = self.support.thresholds
        sat_thresh = compute_saturation_thresholds(
            tables["storage_capacity"]["storage_capacity_mm"],
            saturation_fraction=th_cfg.saturation_fraction,
            field_capacity_fraction=th_cfg.field_capacity_fraction,
            wilting_point_fraction=th_cfg.wilting_point_fraction,
        )
        tables["saturation_threshold"] = pd.DataFrame({
            "h3_index_res9": grid["h3_index_res9"],
            **sat_thresh,
        })

        # ── Climatology ─────────────────────────────────────────────
        logger.info("Building climatology...")
        clim_builder = PrecipitationClimatologyBuilder(self.support.climatology)
        tables["precipitation_climatology"] = clim_builder.build(tables["precipitation"])

        logger.info("Soil support pipeline complete: %d tables", len(tables))
        return tables
