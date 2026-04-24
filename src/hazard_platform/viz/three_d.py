"""3D visualization for hazard surfaces using plotly.

Provides interactive 3D surface plots, scatter plots, and
elevation-colored hazard displays.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import griddata

from hazard_platform.viz.config import VizConfig, get_label, HAZARD_PALETTES

logger = logging.getLogger(__name__)

# Plotly color scales mapped to hazard types
_PLOTLY_SCALES = {
    "wind": "YlGnBu",
    "soil": "YlOrBr",
    "corrosion": "YlOrRd",
    "thermal": "RdYlBu_r",
}


class ThreeDVisualizer:
    """3D surface and scatter visualization using plotly.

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
        self.color_scale = _PLOTLY_SCALES.get(hazard_type, "Viridis")

    def surface_plot(
        self,
        df: pd.DataFrame,
        value_col: str = "hazard_index",
        date: str | None = None,
        n_grid: int = 50,
        title: str | None = None,
        save_path: Path | None = None,
    ) -> object:
        """Create 3D surface plot of a hazard field.

        Interpolates scattered hex data onto a regular grid for surface rendering.

        Args:
            df: DataFrame with centroid_lat, centroid_lon, value.
            value_col: Column for surface height/color.
            date: Optional date filter.
            n_grid: Grid resolution for interpolation.
            title: Plot title.
            save_path: Optional HTML save path.

        Returns:
            plotly Figure.
        """
        import plotly.graph_objects as go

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

        lon_grid = np.linspace(lons.min(), lons.max(), n_grid)
        lat_grid = np.linspace(lats.min(), lats.max(), n_grid)
        LON, LAT = np.meshgrid(lon_grid, lat_grid)

        Z = griddata((lons, lats), values, (LON, LAT), method="cubic")

        fig = go.Figure(data=[go.Surface(
            x=LON, y=LAT, z=Z,
            colorscale=self.color_scale,
            colorbar=dict(title=get_label(value_col)),
        )])

        fig.update_layout(
            title=title or f"{self.hazard_type.title()} — 3D {get_label(value_col)}",
            scene=dict(
                xaxis_title="Longitude",
                yaxis_title="Latitude",
                zaxis_title=get_label(value_col),
            ),
            width=900, height=700,
        )

        if save_path:
            fig.write_html(str(save_path))
            logger.info("Saved 3D surface to %s", save_path)
        return fig

    def scatter_3d(
        self,
        df: pd.DataFrame,
        value_col: str = "hazard_index",
        size_col: str | None = None,
        date: str | None = None,
        title: str | None = None,
        save_path: Path | None = None,
    ) -> object:
        """Create 3D scatter plot with hazard as Z-axis.

        Args:
            df: DataFrame with lat, lon, value.
            value_col: Z-axis column.
            size_col: Optional column for point size.
            date: Optional date filter.
            title: Plot title.
            save_path: HTML save path.

        Returns:
            plotly Figure.
        """
        import plotly.graph_objects as go

        data = df.copy()
        if date and "date" in data.columns:
            data = data[data["date"].astype(str) == str(date)]

        marker_size = 4
        if size_col and size_col in data.columns:
            sizes = data[size_col].fillna(0).values
            marker_size = 3 + (sizes - sizes.min()) / (sizes.max() - sizes.min() + 1e-10) * 10

        fig = go.Figure(data=[go.Scatter3d(
            x=data["centroid_lon"],
            y=data["centroid_lat"],
            z=data[value_col],
            mode="markers",
            marker=dict(
                size=marker_size,
                color=data[value_col],
                colorscale=self.color_scale,
                colorbar=dict(title=get_label(value_col)),
                opacity=0.8,
            ),
            text=data.get("h3_index_res9", pd.Series(dtype=str)),
        )])

        fig.update_layout(
            title=title or f"{self.hazard_type.title()} — 3D Scatter",
            scene=dict(
                xaxis_title="Longitude",
                yaxis_title="Latitude",
                zaxis_title=get_label(value_col),
            ),
            width=900, height=700,
        )

        if save_path:
            fig.write_html(str(save_path))
        return fig

    def multi_layer_surface(
        self,
        df: pd.DataFrame,
        value_cols: list[str],
        date: str | None = None,
        n_grid: int = 40,
        title: str | None = None,
        save_path: Path | None = None,
    ) -> object:
        """Create stacked 3D surface plot for multiple hazard components.

        Args:
            df: DataFrame.
            value_cols: Columns for each surface layer.
            date: Optional date filter.
            n_grid: Grid resolution.
            title: Plot title.
            save_path: HTML save path.

        Returns:
            plotly Figure.
        """
        import plotly.graph_objects as go

        data = df.copy()
        if date and "date" in data.columns:
            data = data[data["date"].astype(str) == str(date)]

        if "h3_index_res9" in data.columns:
            agg = {"centroid_lat": "first", "centroid_lon": "first"}
            for vc in value_cols:
                if vc in data.columns:
                    agg[vc] = "mean"
            data = data.groupby("h3_index_res9").agg(agg).reset_index()

        lons = data["centroid_lon"].values
        lats = data["centroid_lat"].values
        lon_grid = np.linspace(lons.min(), lons.max(), n_grid)
        lat_grid = np.linspace(lats.min(), lats.max(), n_grid)
        LON, LAT = np.meshgrid(lon_grid, lat_grid)

        scales = ["Viridis", "Plasma", "Inferno", "Cividis", "Turbo"]
        fig = go.Figure()

        for idx, col in enumerate(value_cols):
            if col not in data.columns:
                continue
            Z = griddata((lons, lats), data[col].values, (LON, LAT), method="cubic")
            # Offset each layer vertically
            Z_offset = Z + idx * 0.3 if Z is not None else None

            fig.add_trace(go.Surface(
                x=LON, y=LAT, z=Z_offset,
                colorscale=scales[idx % len(scales)],
                name=get_label(col),
                opacity=0.7,
                showscale=idx == 0,
            ))

        fig.update_layout(
            title=title or f"{self.hazard_type.title()} — Multi-Layer Surface",
            scene=dict(
                xaxis_title="Longitude",
                yaxis_title="Latitude",
                zaxis_title="Value (stacked)",
            ),
            width=1000, height=700,
        )

        if save_path:
            fig.write_html(str(save_path))
        return fig
