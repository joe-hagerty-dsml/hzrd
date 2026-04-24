"""Gold corrosion source-support table builder.

Joins chemistry, marine, wetness, and coastal layers into a single
analysis-ready table for the corrosion hazard model.
"""
from __future__ import annotations
import logging
import pandas as pd

logger = logging.getLogger(__name__)

class GoldCorrosionSourceSupportBuilder:
    """Builds the gold corrosion source-support table."""

    def build(
        self,
        terrain_df: pd.DataFrame,
        coastal_df: pd.DataFrame,
        marine_exposure_df: pd.DataFrame,
        chemistry_df: pd.DataFrame | None = None,
        wetness_df: pd.DataFrame | None = None,
        h3_col: str = "h3_index_res9",
    ) -> pd.DataFrame:
        logger.info("Building gold corrosion source-support table")
        # Start with terrain as base (same pattern as wind)
        base_cols = [h3_col] + [
            c for c in terrain_df.columns
            if c.startswith("h3_res") or c.startswith("centroid_") or c.startswith("valid_")
            or c in ("elevation_m", "slope_deg")
        ]
        base = terrain_df[[c for c in base_cols if c in terrain_df.columns]].copy()
        base = base.drop_duplicates(subset=[h3_col])

        # Join coastal
        coast_cols = [h3_col, "distance_to_coast_km", "coastal_exposure_index"]
        coast = coastal_df[[c for c in coast_cols if c in coastal_df.columns]].drop_duplicates(subset=[h3_col])
        result = base.merge(coast, on=h3_col, how="left")

        # Join marine exposure
        marine_cols = [h3_col, "marine_exposure", "salt_spray_index"]
        marine = marine_exposure_df[[c for c in marine_cols if c in marine_exposure_df.columns]].drop_duplicates(subset=[h3_col])
        result = result.merge(marine, on=h3_col, how="left")

        # Join chemistry (optional, may not exist for all cells)
        if chemistry_df is not None and len(chemistry_df) > 0:
            chem_cols = [h3_col] + [c for c in chemistry_df.columns
                         if c.endswith("_index") or c.endswith("_regime") or c == "chloride_loading_index" or c == "sulfur_loading_index"]
            chem = chemistry_df[[c for c in chem_cols if c in chemistry_df.columns]].drop_duplicates(subset=[h3_col])
            result = result.merge(chem, on=h3_col, how="left")

        # Join wetness (optional)
        if wetness_df is not None and len(wetness_df) > 0:
            wet_cols = [h3_col, "tow_fraction", "tow_class"]
            wet = wetness_df[[c for c in wet_cols if c in wetness_df.columns]].drop_duplicates(subset=[h3_col])
            result = result.merge(wet, on=h3_col, how="left")

        result["_has_mock_sources"] = True
        result["_built_at"] = pd.Timestamp.now()
        logger.info("Gold corrosion source-support: %d rows", len(result))
        return result
