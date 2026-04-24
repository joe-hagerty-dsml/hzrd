"""Vector field visualization — especially for wind loading hazard.

Provides quiver plots, streamlines, and wind rose diagrams.
"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
import pandas as pd

from hazard_platform.viz.config import VizConfig, get_hazard_cmap, get_label, apply_science_style

logger = logging.getLogger(__name__)


class VectorFieldPlotter:
    """Vector field visualization for wind hazard outputs.

    Args:
        config: Visualization configuration.
    """

    def __init__(self, config: VizConfig | None = None) -> None:
        self.cfg = config or VizConfig()
        self.cmap = get_hazard_cmap("wind")
        apply_science_style(self.cfg)

    def quiver_map(
        self,
        df: pd.DataFrame,
        speed_col: str = "wind_speed_mps",
        direction_col: str = "wind_direction_deg",
        magnitude_col: str | None = None,
        date: str | None = None,
        title: str | None = None,
        save_path: Path | None = None,
    ) -> plt.Figure:
        """Create quiver (arrow) plot showing wind vectors.

        Args:
            df: DataFrame with lat, lon, speed, direction.
            speed_col: Wind speed column.
            direction_col: Wind direction column (meteorological, degrees from N).
            magnitude_col: Optional column for arrow coloring.
            date: Optional date filter.
            title: Plot title.
            save_path: Save path.

        Returns:
            matplotlib Figure.
        """
        data = df.copy()
        if date and "date" in data.columns:
            data = data[data["date"].astype(str) == str(date)]

        # Average per cell if multiple timestamps
        if "h3_index_res9" in data.columns:
            agg_cols = {"centroid_lat": "mean", "centroid_lon": "mean",
                        speed_col: "mean", direction_col: "mean"}
            if magnitude_col and magnitude_col in data.columns:
                agg_cols[magnitude_col] = "mean"
            data = data.groupby("h3_index_res9").agg(agg_cols).reset_index()

        # Convert meteorological direction to math vectors
        dir_rad = np.deg2rad(data[direction_col].values)
        speed = data[speed_col].values
        u = -speed * np.sin(dir_rad)  # east component
        v = -speed * np.cos(dir_rad)  # north component

        fig, ax = plt.subplots(figsize=(self.cfg.figure_width, self.cfg.figure_height))

        color_data = data[magnitude_col].values if magnitude_col and magnitude_col in data.columns else speed
        norm = mcolors.Normalize(vmin=color_data.min(), vmax=color_data.max())

        q = ax.quiver(
            data["centroid_lon"].values, data["centroid_lat"].values,
            u, v,
            color_data,
            cmap=self.cmap, norm=norm,
            scale=self.cfg.vector_scale, width=self.cfg.vector_width,
            alpha=0.85,
        )

        color_label = get_label(magnitude_col) if magnitude_col else get_label(speed_col)
        plt.colorbar(q, ax=ax, shrink=0.8, label=color_label)
        ax.quiverkey(q, 0.9, 1.02, np.mean(speed), f"{np.mean(speed):.1f} m/s", labelpos="W")

        ax.set_xlabel("Longitude")
        ax.set_ylabel("Latitude")
        ax.set_title(title or "Wind Vector Field")
        ax.set_aspect("equal")

        if save_path:
            fig.savefig(save_path, dpi=self.cfg.figure_dpi, bbox_inches="tight")
        return fig

    def streamline_plot(
        self,
        df: pd.DataFrame,
        speed_col: str = "wind_speed_mps",
        direction_col: str = "wind_direction_deg",
        date: str | None = None,
        n_grid: int = 30,
        title: str | None = None,
        save_path: Path | None = None,
    ) -> plt.Figure:
        """Create streamline plot from wind field.

        Interpolates scattered wind data onto a regular grid for streamlines.

        Args:
            df: DataFrame with lat, lon, speed, direction.
            speed_col: Wind speed column.
            direction_col: Direction column.
            date: Optional date filter.
            n_grid: Grid resolution for interpolation.
            title: Plot title.
            save_path: Save path.

        Returns:
            matplotlib Figure.
        """
        from scipy.interpolate import griddata

        data = df.copy()
        if date and "date" in data.columns:
            data = data[data["date"].astype(str) == str(date)]

        if "h3_index_res9" in data.columns:
            data = data.groupby("h3_index_res9").agg({
                "centroid_lat": "mean", "centroid_lon": "mean",
                speed_col: "mean", direction_col: "mean",
            }).reset_index()

        dir_rad = np.deg2rad(data[direction_col].values)
        speed = data[speed_col].values
        u = -speed * np.sin(dir_rad)
        v = -speed * np.cos(dir_rad)

        lons = data["centroid_lon"].values
        lats = data["centroid_lat"].values

        # Interpolate onto regular grid
        lon_grid = np.linspace(lons.min(), lons.max(), n_grid)
        lat_grid = np.linspace(lats.min(), lats.max(), n_grid)
        LON, LAT = np.meshgrid(lon_grid, lat_grid)

        U = griddata((lons, lats), u, (LON, LAT), method="cubic", fill_value=0)
        V = griddata((lons, lats), v, (LON, LAT), method="cubic", fill_value=0)
        SPEED = np.sqrt(U**2 + V**2)

        fig, ax = plt.subplots(figsize=(self.cfg.figure_width, self.cfg.figure_height))

        strm = ax.streamplot(
            LON, LAT, U, V,
            color=SPEED, cmap=self.cmap, density=1.5,
            linewidth=1.5, arrowsize=1.2,
        )
        plt.colorbar(strm.lines, ax=ax, shrink=0.8, label=get_label(speed_col))

        ax.set_xlabel("Longitude")
        ax.set_ylabel("Latitude")
        ax.set_title(title or "Wind Streamlines")
        ax.set_aspect("equal")

        if save_path:
            fig.savefig(save_path, dpi=self.cfg.figure_dpi, bbox_inches="tight")
        return fig

    def wind_rose(
        self,
        df: pd.DataFrame,
        speed_col: str = "wind_speed_mps",
        direction_col: str = "wind_direction_deg",
        n_dir_bins: int = 16,
        speed_bins: list[float] | None = None,
        title: str | None = None,
        save_path: Path | None = None,
    ) -> plt.Figure:
        """Create wind rose diagram showing directional frequency.

        Args:
            df: DataFrame with speed and direction.
            speed_col: Speed column.
            direction_col: Direction column (degrees from N).
            n_dir_bins: Number of directional bins.
            speed_bins: Speed bin edges.
            title: Plot title.
            save_path: Save path.

        Returns:
            matplotlib Figure.
        """
        if speed_bins is None:
            speed_bins = [0, 2, 5, 10, 15, 20, 30]

        directions = df[direction_col].dropna().values
        speeds = df[speed_col].dropna().values
        n = min(len(directions), len(speeds))
        directions = directions[:n]
        speeds = speeds[:n]

        dir_bin_edges = np.linspace(0, 360, n_dir_bins + 1)
        dir_centers = (dir_bin_edges[:-1] + dir_bin_edges[1:]) / 2
        dir_width = 2 * np.pi / n_dir_bins

        fig = plt.figure(figsize=(self.cfg.figure_width * 0.7, self.cfg.figure_width * 0.7))
        ax = fig.add_subplot(111, projection="polar")
        ax.set_theta_zero_location("N")
        ax.set_theta_direction(-1)

        colors = plt.cm.YlGnBu(np.linspace(0.2, 0.9, len(speed_bins) - 1))

        for s_idx in range(len(speed_bins) - 1):
            mask = (speeds >= speed_bins[s_idx]) & (speeds < speed_bins[s_idx + 1])
            if not np.any(mask):
                continue
            dir_subset = directions[mask]
            counts = np.histogram(dir_subset, bins=dir_bin_edges)[0]
            freq = counts / len(directions) * 100

            ax.bar(
                np.deg2rad(dir_centers), freq,
                width=dir_width, bottom=0 if s_idx == 0 else None,
                color=colors[s_idx], edgecolor="white", linewidth=0.3,
                label=f"{speed_bins[s_idx]}-{speed_bins[s_idx+1]} m/s",
                alpha=0.85,
            )

        ax.set_title(title or "Wind Rose", pad=20, fontsize=self.cfg.title_fontsize)
        ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1), fontsize=self.cfg.tick_fontsize)

        if save_path:
            fig.savefig(save_path, dpi=self.cfg.figure_dpi, bbox_inches="tight")
        return fig
