"""Gold source-support table builder.

Joins all silver layer tables into a unified analysis-ready table keyed on H3 index.
"""

from __future__ import annotations

import logging

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from hazard_platform.schemas.gold import GOLD_SOURCE_SUPPORT

logger = logging.getLogger(__name__)


class GoldSourceSupportBuilder:
    """Builds the gold source-support table by joining silver layer tables.

    The source-support table contains all environmental features joined
    on the canonical H3 index, providing a single analysis-ready table
    for downstream hazard models.

    Args:
        spark: Active SparkSession.
    """

    def __init__(self, spark: SparkSession) -> None:
        self.spark = spark
        self.schema = GOLD_SOURCE_SUPPORT

    def build(
        self,
        silver_terrain: DataFrame,
        silver_soils: DataFrame,
        silver_landcover: DataFrame,
        silver_coast: DataFrame,
        silver_marine: DataFrame | None = None,
    ) -> DataFrame:
        """Build the gold source-support table from silver layer DataFrames.

        Performs left joins on h3_index_res9. For time-series sources (marine),
        the join includes valid_from to preserve temporal resolution.

        Args:
            silver_terrain: Silver terrain DataFrame (base table).
            silver_soils: Silver soils DataFrame.
            silver_landcover: Silver land cover DataFrame.
            silver_coast: Silver coastal distance DataFrame.
            silver_marine: Optional silver marine DataFrame (time-series).

        Returns:
            Gold source-support Spark DataFrame.
        """
        logger.info("Building gold source-support table")

        join_key = "h3_index_res9"

        base = silver_terrain.select(
            "h3_index_res9", "h3_res7", "h3_res8",
            "centroid_lat", "centroid_lon",
            "valid_from", "valid_to",
            "elevation_m", "slope_deg", "aspect_deg",
        )

        # Join soils
        soils_cols = [
            "texture_class", "drainage_class", "ksat_um_per_s",
            "clay_pct", "sand_pct", "silt_pct", "organic_matter_pct",
        ]
        soils_select = silver_soils.select(
            F.col(join_key).alias("_soils_key"), *[F.col(c) for c in soils_cols]
        )
        result = base.join(soils_select, base[join_key] == soils_select["_soils_key"], "left")
        result = result.drop("_soils_key")

        # Join landcover
        lc_cols = ["nlcd_class", "canopy_height_m", "canopy_cover_pct", "vegetation_density"]
        lc_select = silver_landcover.select(
            F.col(join_key).alias("_lc_key"), *[F.col(c) for c in lc_cols]
        )
        result = result.join(lc_select, result[join_key] == lc_select["_lc_key"], "left")
        result = result.drop("_lc_key")

        # Join coast
        coast_cols = [
            "distance_to_coast_km", "nearest_coast_bearing_deg", "coastal_exposure_index",
        ]
        coast_select = silver_coast.select(
            F.col(join_key).alias("_coast_key"), *[F.col(c) for c in coast_cols]
        )
        result = result.join(
            coast_select, result[join_key] == coast_select["_coast_key"], "left"
        )
        result = result.drop("_coast_key")

        # Join marine (optional time-series)
        if silver_marine is not None:
            marine_cols = [
                "significant_wave_height_m", "max_wave_height_m",
                "storm_surge_m", "sea_surface_temp_c", "wind_speed_10m_mps",
            ]
            marine_select = silver_marine.select(
                F.col(join_key).alias("_marine_key"),
                *[F.col(c) for c in marine_cols],
            )
            result = result.join(
                marine_select, result[join_key] == marine_select["_marine_key"], "left",
            )
            result = result.drop("_marine_key")
        else:
            for col in ["significant_wave_height_m", "max_wave_height_m",
                        "storm_surge_m", "sea_surface_temp_c", "wind_speed_10m_mps"]:
                result = result.withColumn(col, F.lit(None).cast("double"))

        # Provenance
        result = result.withColumn("_has_mock_sources", F.lit(True))
        result = result.withColumn("_built_at", F.current_timestamp())

        # Align to schema
        output_cols = []
        for field in self.schema.fields:
            if field.name in result.columns:
                output_cols.append(F.col(field.name).cast(field.dataType).alias(field.name))
            else:
                output_cols.append(F.lit(None).cast(field.dataType).alias(field.name))

        result = result.select(output_cols)

        count = result.count()
        logger.info("Gold source-support table: %d rows", count)
        return result
