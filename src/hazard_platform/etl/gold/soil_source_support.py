"""Gold soil source-support table builder."""
from __future__ import annotations
import logging
import pandas as pd

logger = logging.getLogger(__name__)

class GoldSoilSourceSupportBuilder:
    """Builds the gold soil source-support table."""

    def build(
        self,
        terrain_df: pd.DataFrame,
        soil_properties_df: pd.DataFrame,
        hydrology_df: pd.DataFrame | None = None,
        h3_col: str = "h3_index_res9",
    ) -> pd.DataFrame:
        logger.info("Building gold soil source-support table")
        base_cols = [h3_col] + [
            c for c in terrain_df.columns
            if c.startswith("h3_res") or c.startswith("centroid_") or c.startswith("valid_")
            or c in ("elevation_m", "slope_deg")
        ]
        base = terrain_df[[c for c in base_cols if c in terrain_df.columns]].copy()
        base = base.drop_duplicates(subset=[h3_col])

        # Join soil properties
        soil_cols = [h3_col] + [c for c in soil_properties_df.columns
                     if c not in base.columns or c == h3_col]
        soil = soil_properties_df[[c for c in soil_cols if c in soil_properties_df.columns]].drop_duplicates(subset=[h3_col])
        result = base.merge(soil, on=h3_col, how="left")

        # Join hydrology
        if hydrology_df is not None and len(hydrology_df) > 0:
            hydro_cols = [h3_col] + [c for c in hydrology_df.columns
                          if c.endswith("_factor") or c.endswith("_index") or c.endswith("_coefficient")
                          or c in ("infiltration_capacity_mm_hr", "storage_capacity_mm",
                                   "topographic_wetness_index", "lateral_redistribution_factor")]
            hydro = hydrology_df[[c for c in hydro_cols if c in hydrology_df.columns]].drop_duplicates(subset=[h3_col])
            result = result.merge(hydro, on=h3_col, how="left")

        result["_has_mock_sources"] = True
        result["_built_at"] = pd.Timestamp.now()
        logger.info("Gold soil source-support: %d rows", len(result))
        return result
