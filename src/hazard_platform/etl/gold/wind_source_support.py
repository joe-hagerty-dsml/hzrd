"""Gold wind source-support table builder.

Joins terrain, roughness, coastal exposure, gust factor, and wind
climatology into a single analysis-ready table for the wind hazard model.
"""

from __future__ import annotations

import logging

import pandas as pd

logger = logging.getLogger(__name__)


class GoldWindSourceSupportBuilder:
    """Builds the gold wind source-support table by joining silver derivations.

    The wind source-support table contains all wind-relevant environmental
    features joined on the canonical H3 index, providing a single
    analysis-ready table for the wind hazard model.
    """

    def build(
        self,
        terrain_df: pd.DataFrame,
        roughness_df: pd.DataFrame,
        coastal_exposure_df: pd.DataFrame,
        gust_factor_df: pd.DataFrame,
        climatology_df: pd.DataFrame | None = None,
        h3_col: str = "h3_index_res9",
    ) -> pd.DataFrame:
        """Build the wind source-support table.

        Args:
            terrain_df: Silver terrain DataFrame (base).
            roughness_df: Silver roughness DataFrame.
            coastal_exposure_df: Silver coastal exposure DataFrame.
            gust_factor_df: Silver gust factor DataFrame.
            climatology_df: Optional wind climatology (annual means only).
            h3_col: Join key column name.

        Returns:
            Joined wind source-support DataFrame.
        """
        logger.info("Building gold wind source-support table")

        # Start with terrain as base
        base_cols = [h3_col] + [
            c for c in terrain_df.columns
            if c.startswith("h3_res") or c.startswith("centroid_") or c.startswith("valid_")
            or c in ("elevation_m", "slope_deg")
        ]
        base = terrain_df[[c for c in base_cols if c in terrain_df.columns]].copy()
        base = base.drop_duplicates(subset=[h3_col])

        # Join roughness
        rough_cols = [h3_col, "z0_m", "roughness_class", "nlcd_class"]
        rough = roughness_df[[c for c in rough_cols if c in roughness_df.columns]].drop_duplicates(subset=[h3_col])
        result = base.merge(rough, on=h3_col, how="left")

        # Join coastal exposure
        coast_cols = [h3_col, "distance_to_coast_km", "marine_exposure"]
        coast = coastal_exposure_df[[c for c in coast_cols if c in coastal_exposure_df.columns]].drop_duplicates(subset=[h3_col])
        result = result.merge(coast, on=h3_col, how="left")

        # Join gust factor
        gust_cols = [h3_col, "gust_factor"]
        gust = gust_factor_df[[c for c in gust_cols if c in gust_factor_df.columns]].drop_duplicates(subset=[h3_col])
        result = result.merge(gust, on=h3_col, how="left")

        # Join climatology (seasonal means collapsed to annual-like summary)
        if climatology_df is not None and len(climatology_df) > 0:
            # Take mean across all periods for each cell
            clim_cols = [c for c in climatology_df.columns if c.endswith("_mps") or c.endswith("_deg")]
            clim_group = climatology_df.groupby(h3_col)[clim_cols].mean().reset_index()
            clim_group.columns = [h3_col] + [c for c in clim_group.columns if c != h3_col]
            result = result.merge(clim_group, on=h3_col, how="left")

        # Add provenance
        result["_has_mock_sources"] = True
        result["_built_at"] = pd.Timestamp.now()

        logger.info("Gold wind source-support: %d rows", len(result))
        return result
