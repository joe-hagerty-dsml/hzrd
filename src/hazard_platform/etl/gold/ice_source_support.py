"""Gold ice source-support table builder."""
from __future__ import annotations
import logging
import pandas as pd

logger = logging.getLogger(__name__)

class GoldIceSourceSupportBuilder:
    """Builds the gold ice source-support table."""

    def build(
        self,
        terrain_df: pd.DataFrame,
        coastal_df: pd.DataFrame,
        landcover_df: pd.DataFrame | None = None,
        climatology_df: pd.DataFrame | None = None,
        h3_col: str = "h3_index_res9",
    ) -> pd.DataFrame:
        logger.info("Building gold ice source-support table")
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

        # Join landcover
        if landcover_df is not None and len(landcover_df) > 0:
            lc_cols = [h3_col, "nlcd_class", "canopy_height_m", "canopy_cover_pct"]
            lc = landcover_df[[c for c in lc_cols if c in landcover_df.columns]].drop_duplicates(subset=[h3_col])
            result = result.merge(lc, on=h3_col, how="left")

        # Join icing climatology (annual means)
        if climatology_df is not None and len(climatology_df) > 0:
            clim_cols = [c for c in climatology_df.columns
                         if c.startswith("mean_") or c.startswith("p")]
            if clim_cols:
                clim_group = climatology_df.groupby(h3_col)[clim_cols].mean().reset_index()
                result = result.merge(clim_group, on=h3_col, how="left")

        result["_has_mock_sources"] = True
        result["_built_at"] = pd.Timestamp.now()
        logger.info("Gold ice source-support: %d rows", len(result))
        return result
