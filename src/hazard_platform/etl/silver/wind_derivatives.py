"""Silver-to-silver derivation pipelines for wind hazard support layers.

These derivers consume existing silver tables and produce new wind-specific
silver tables. They are NOT bronze-to-silver harmonizers — they transform
already-harmonized data.
"""

from __future__ import annotations

import logging
import math

import numpy as np
import pandas as pd

from hazard_platform.config.models import (
    CoastalExposureConfig,
    GustFactorsConfig,
    RoughnessConfig,
    TemporalClimatologyConfig,
)

logger = logging.getLogger(__name__)


class RoughnessDeriver:
    """Derives surface roughness (z0) from land cover data.

    Maps NLCD land cover classes to aerodynamic roughness length (z0)
    and assigns roughness class labels.

    Args:
        config: Roughness configuration with NLCD-to-z0 mapping.
    """

    def __init__(self, config: RoughnessConfig) -> None:
        self.config = config
        self._z0_map = config.nlcd_z0_mapping
        self._class_ranges = [
            (rc.name, rc.z0_min, rc.z0_max) for rc in config.roughness_classes
        ]

    def _classify(self, z0: float) -> str:
        """Classify a z0 value into a roughness class.

        Args:
            z0: Aerodynamic roughness length in meters.

        Returns:
            Roughness class name.
        """
        for name, z0_min, z0_max in self._class_ranges:
            if z0_min <= z0 < z0_max:
                return name
        # Default to last class if above all ranges
        return self._class_ranges[-1][0] if self._class_ranges else "unknown"

    def derive(self, landcover_df: pd.DataFrame) -> pd.DataFrame:
        """Derive roughness from land cover data.

        Args:
            landcover_df: Silver land cover DataFrame with nlcd_class column
                and H3 spatial keys.

        Returns:
            DataFrame with z0_m, roughness_class, nlcd_class columns
            plus spatial keys.
        """
        logger.info("Deriving roughness from land cover (%d rows)", len(landcover_df))

        result = landcover_df.copy()
        default_z0 = 0.1  # fallback for unmapped classes

        result["z0_m"] = result["nlcd_class"].apply(
            lambda c: self._z0_map.get(int(c), default_z0) if pd.notna(c) else default_z0
        )
        result["roughness_class"] = result["z0_m"].apply(self._classify)

        # Keep only relevant columns
        spatial_cols = [c for c in result.columns if c.startswith("h3_") or c.startswith("centroid_")]
        temporal_cols = [c for c in result.columns if c.startswith("valid_")]
        prov_cols = [c for c in result.columns if c.startswith("_")]

        keep_cols = spatial_cols + temporal_cols + ["z0_m", "roughness_class", "nlcd_class"] + prov_cols
        return result[[c for c in keep_cols if c in result.columns]].copy()


class CoastalExposureDeriver:
    """Derives marine exposure from distance-to-coast data.

    Computes exponential decay: marine_exposure = exp(-lambda * distance_km).

    Args:
        config: Coastal exposure configuration with lambda_decay parameter.
    """

    def __init__(self, config: CoastalExposureConfig) -> None:
        self.lambda_decay = config.lambda_decay

    def derive(self, coast_df: pd.DataFrame) -> pd.DataFrame:
        """Derive marine exposure from coast distance data.

        Args:
            coast_df: Silver coast DataFrame with distance_to_coast_km column.

        Returns:
            DataFrame with distance_to_coast_km and marine_exposure columns.
        """
        logger.info("Deriving coastal exposure (%d rows)", len(coast_df))

        result = coast_df.copy()
        result["marine_exposure"] = np.exp(
            -self.lambda_decay * result["distance_to_coast_km"].fillna(50.0)
        )
        result["marine_exposure"] = result["marine_exposure"].round(6)

        spatial_cols = [c for c in result.columns if c.startswith("h3_") or c.startswith("centroid_")]
        temporal_cols = [c for c in result.columns if c.startswith("valid_")]
        prov_cols = [c for c in result.columns if c.startswith("_")]

        keep_cols = spatial_cols + temporal_cols + ["distance_to_coast_km", "marine_exposure"] + prov_cols
        return result[[c for c in keep_cols if c in result.columns]].copy()


class GustFactorDeriver:
    """Derives gust factors from roughness class data.

    Maps roughness_class to gust_factor using config-driven mapping.

    Args:
        config: Gust factor configuration.
    """

    def __init__(self, config: GustFactorsConfig) -> None:
        self.config = config

    def derive(self, roughness_df: pd.DataFrame) -> pd.DataFrame:
        """Derive gust factors from roughness classification.

        Args:
            roughness_df: DataFrame with roughness_class column.

        Returns:
            DataFrame with roughness_class and gust_factor columns.
        """
        logger.info("Deriving gust factors (%d rows)", len(roughness_df))

        result = roughness_df.copy()
        result["gust_factor"] = result["roughness_class"].apply(
            lambda rc: self.config.get_factor(rc) if pd.notna(rc) else self.config.open
        )

        spatial_cols = [c for c in result.columns if c.startswith("h3_") or c.startswith("centroid_")]
        temporal_cols = [c for c in result.columns if c.startswith("valid_")]
        prov_cols = [c for c in result.columns if c.startswith("_")]

        keep_cols = spatial_cols + temporal_cols + ["roughness_class", "gust_factor"] + prov_cols
        return result[[c for c in keep_cols if c in result.columns]].copy()


class WindClimatologyBuilder:
    """Builds wind climatology statistics per H3 cell.

    Computes monthly and seasonal mean wind speed, percentiles, and
    dominant direction from wind observation data.

    Args:
        config: Temporal climatology configuration.
    """

    def __init__(self, config: TemporalClimatologyConfig) -> None:
        self.config = config

    def _circular_mean(self, angles_deg: pd.Series) -> float:
        """Compute circular mean of angles in degrees.

        Args:
            angles_deg: Series of angle values in degrees.

        Returns:
            Circular mean angle in degrees [0, 360).
        """
        angles_rad = np.radians(angles_deg.dropna())
        if len(angles_rad) == 0:
            return 0.0
        sin_mean = np.mean(np.sin(angles_rad))
        cos_mean = np.mean(np.cos(angles_rad))
        return float(np.degrees(np.arctan2(sin_mean, cos_mean)) % 360)

    def _circular_std(self, angles_deg: pd.Series) -> float:
        """Compute circular standard deviation of angles.

        Args:
            angles_deg: Series of angle values in degrees.

        Returns:
            Circular standard deviation in degrees.
        """
        angles_rad = np.radians(angles_deg.dropna())
        if len(angles_rad) == 0:
            return 0.0
        r = np.sqrt(np.mean(np.sin(angles_rad)) ** 2 + np.mean(np.cos(angles_rad)) ** 2)
        r = min(r, 1.0)
        return float(np.degrees(np.sqrt(-2 * np.log(max(r, 1e-10)))))

    def build(
        self,
        wind_df: pd.DataFrame,
        h3_col: str = "h3_index_res9",
        speed_col: str = "wind_speed_mps",
        direction_col: str = "wind_direction_deg",
        timestamp_col: str = "timestamp",
    ) -> pd.DataFrame:
        """Build wind climatology from wind observation data.

        Args:
            wind_df: DataFrame with wind speed, direction, and timestamp.
            h3_col: H3 index column name.
            speed_col: Wind speed column name.
            direction_col: Wind direction column name.
            timestamp_col: Timestamp column name.

        Returns:
            DataFrame with climatology statistics per cell and period.
        """
        logger.info("Building wind climatology (%d records)", len(wind_df))

        df = wind_df.copy()
        df["_month"] = pd.to_datetime(df[timestamp_col]).dt.month

        # Identify spatial metadata columns to preserve per cell
        spatial_cols = [c for c in df.columns if c.startswith("h3_") or c.startswith("centroid_")]

        records = []

        # Monthly climatology
        for (cell, month), group in df.groupby([h3_col, "_month"]):
            speeds = group[speed_col].dropna()
            if len(speeds) == 0:
                continue

            row = {h3_col: cell, "period_type": "monthly", "period_value": f"{month:02d}"}
            # Copy spatial metadata from first row
            for sc in spatial_cols:
                if sc != h3_col and sc in group.columns:
                    row[sc] = group[sc].iloc[0]

            row["mean_speed_mps"] = round(float(speeds.mean()), 2)
            for p in self.config.percentiles:
                row[f"p{p}_speed_mps"] = round(float(np.percentile(speeds, p)), 2)
            row["dominant_direction_deg"] = round(self._circular_mean(group[direction_col]), 1)
            row["direction_std_deg"] = round(self._circular_std(group[direction_col]), 1)
            records.append(row)

        # Seasonal climatology
        month_to_season = {}
        for season_name, months in self.config.seasons.items():
            for m in months:
                month_to_season[m] = season_name

        df["_season"] = df["_month"].map(month_to_season)

        for (cell, season), group in df.groupby([h3_col, "_season"]):
            if pd.isna(season):
                continue
            speeds = group[speed_col].dropna()
            if len(speeds) == 0:
                continue

            row = {h3_col: cell, "period_type": "seasonal", "period_value": season}
            for sc in spatial_cols:
                if sc != h3_col and sc in group.columns:
                    row[sc] = group[sc].iloc[0]

            row["mean_speed_mps"] = round(float(speeds.mean()), 2)
            for p in self.config.percentiles:
                row[f"p{p}_speed_mps"] = round(float(np.percentile(speeds, p)), 2)
            row["dominant_direction_deg"] = round(self._circular_mean(group[direction_col]), 1)
            row["direction_std_deg"] = round(self._circular_std(group[direction_col]), 1)
            records.append(row)

        return pd.DataFrame(records)
