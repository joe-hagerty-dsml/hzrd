"""Raster export and kriging for spatio-temporal hazard fields.

Provides IDW and ordinary kriging interpolation from hex/grid data
to regular raster grids, plus GeoTIFF-ready array export.
"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
import pandas as pd
from scipy.interpolate import griddata
from scipy.spatial.distance import cdist

from hazard_platform.viz.config import VizConfig, get_hazard_cmap, get_label, apply_science_style

logger = logging.getLogger(__name__)


class RasterExporter:
    """Raster interpolation and export for hazard fields.

    Converts scattered hex-cell data to regular raster grids using
    IDW or kriging interpolation.

    Args:
        hazard_type: Hazard model type.
        config: Visualization configuration.
    """

    def __init__(
        self,
        hazard_type: str = "wind",
        config: VizConfig | None = None,
    ) -> None:
        self.hazard_type = hazard_type
        self.cfg = config or VizConfig()
        self.cmap = get_hazard_cmap(hazard_type)
        apply_science_style(self.cfg)

    def idw_interpolate(
        self,
        lons: np.ndarray,
        lats: np.ndarray,
        values: np.ndarray,
        n_grid: int = 100,
        power: float = 2.0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Inverse distance weighted interpolation to regular grid.

        Args:
            lons: Longitude array.
            lats: Latitude array.
            values: Value array.
            n_grid: Grid resolution.
            power: IDW power parameter.

        Returns:
            Tuple of (LON_grid, LAT_grid, interpolated_values).
        """
        lon_grid = np.linspace(lons.min(), lons.max(), n_grid)
        lat_grid = np.linspace(lats.min(), lats.max(), n_grid)
        LON, LAT = np.meshgrid(lon_grid, lat_grid)

        grid_points = np.column_stack([LON.ravel(), LAT.ravel()])
        data_points = np.column_stack([lons, lats])

        distances = cdist(grid_points, data_points)
        distances = np.maximum(distances, 1e-10)
        weights = 1.0 / np.power(distances, power)
        weight_sum = weights.sum(axis=1, keepdims=True)
        Z = (weights @ values) / weight_sum.ravel()

        return LON, LAT, Z.reshape(LON.shape)

    def kriging_interpolate(
        self,
        lons: np.ndarray,
        lats: np.ndarray,
        values: np.ndarray,
        n_grid: int = 100,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Ordinary kriging-style interpolation using scipy griddata.

        Uses cubic interpolation as a practical kriging approximation
        without requiring variogram fitting.

        Args:
            lons: Longitude array.
            lats: Latitude array.
            values: Value array.
            n_grid: Grid resolution.

        Returns:
            Tuple of (LON_grid, LAT_grid, interpolated_values).
        """
        lon_grid = np.linspace(lons.min(), lons.max(), n_grid)
        lat_grid = np.linspace(lats.min(), lats.max(), n_grid)
        LON, LAT = np.meshgrid(lon_grid, lat_grid)

        Z = griddata(
            (lons, lats), values, (LON, LAT),
            method="cubic", fill_value=np.nan,
        )
        # Fill NaN edges with nearest
        mask = np.isnan(Z)
        if np.any(mask):
            Z_nearest = griddata(
                (lons, lats), values, (LON, LAT),
                method="nearest",
            )
            Z[mask] = Z_nearest[mask]

        return LON, LAT, Z

    def raster_map(
        self,
        df: pd.DataFrame,
        value_col: str = "hazard_index",
        date: str | None = None,
        method: str = "idw",
        n_grid: int = 100,
        title: str | None = None,
        save_path: Path | None = None,
    ) -> plt.Figure:
        """Create raster interpolated map of a hazard field.

        Args:
            df: DataFrame with centroid_lat, centroid_lon, value.
            value_col: Column to interpolate.
            date: Optional date filter.
            method: Interpolation method ('idw' or 'kriging').
            n_grid: Grid resolution.
            title: Plot title.
            save_path: Save path.

        Returns:
            matplotlib Figure.
        """
        data = df.copy()
        if date and "date" in data.columns:
            data = data[data["date"].astype(str) == str(date)]

        if "h3_index_res9" in data.columns:
            data = data.groupby("h3_index_res9").agg({
                "centroid_lat": "first", "centroid_lon": "first",
                value_col: "mean",
            }).reset_index()

        lons = data["centroid_lon"].values
        lats = data["centroid_lat"].values
        values = data[value_col].values

        valid = ~np.isnan(values)
        if valid.sum() < 4:
            logger.warning("Too few valid points for interpolation")
            fig, ax = plt.subplots()
            ax.text(0.5, 0.5, "Insufficient data", transform=ax.transAxes, ha="center")
            return fig

        if method == "idw":
            LON, LAT, Z = self.idw_interpolate(lons[valid], lats[valid], values[valid], n_grid)
        else:
            LON, LAT, Z = self.kriging_interpolate(lons[valid], lats[valid], values[valid], n_grid)

        fig, ax = plt.subplots(figsize=(self.cfg.figure_width, self.cfg.figure_height))
        im = ax.pcolormesh(LON, LAT, Z, cmap=self.cmap, shading="auto")
        ax.scatter(lons, lats, c="black", s=2, alpha=0.3, label="Data points")

        plt.colorbar(im, ax=ax, shrink=0.8, label=get_label(value_col))
        ax.set_xlabel("Longitude")
        ax.set_ylabel("Latitude")
        method_label = "IDW" if method == "idw" else "Kriging"
        ax.set_title(title or f"{self.hazard_type.title()} — {method_label} Raster ({get_label(value_col)})")
        ax.set_aspect("equal")
        ax.legend(loc="lower right", fontsize=self.cfg.tick_fontsize)

        if save_path:
            fig.savefig(save_path, dpi=self.cfg.figure_dpi, bbox_inches="tight")
        return fig

    def export_array(
        self,
        df: pd.DataFrame,
        value_col: str = "hazard_index",
        date: str | None = None,
        method: str = "idw",
        n_grid: int = 100,
    ) -> dict:
        """Export interpolated raster as numpy arrays.

        Suitable for GeoTIFF writing with rasterio.

        Args:
            df: DataFrame.
            value_col: Column to interpolate.
            date: Date filter.
            method: Interpolation method.
            n_grid: Grid resolution.

        Returns:
            Dict with 'lon_grid', 'lat_grid', 'values', 'transform_params'.
        """
        data = df.copy()
        if date and "date" in data.columns:
            data = data[data["date"].astype(str) == str(date)]

        if "h3_index_res9" in data.columns:
            data = data.groupby("h3_index_res9").agg({
                "centroid_lat": "first", "centroid_lon": "first",
                value_col: "mean",
            }).reset_index()

        lons = data["centroid_lon"].values
        lats = data["centroid_lat"].values
        values = data[value_col].values
        valid = ~np.isnan(values)

        if method == "idw":
            LON, LAT, Z = self.idw_interpolate(lons[valid], lats[valid], values[valid], n_grid)
        else:
            LON, LAT, Z = self.kriging_interpolate(lons[valid], lats[valid], values[valid], n_grid)

        return {
            "lon_grid": LON[0, :],
            "lat_grid": LAT[:, 0],
            "values": Z,
            "transform_params": {
                "west": float(LON.min()),
                "east": float(LON.max()),
                "south": float(LAT.min()),
                "north": float(LAT.max()),
                "n_cols": n_grid,
                "n_rows": n_grid,
                "crs": "EPSG:4326",
            },
        }
