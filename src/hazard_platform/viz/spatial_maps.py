"""Spatial mapping for hazard fields on hex and grid frameworks.

Supports folium interactive maps and matplotlib static maps with
hex cell and gridMET grid rendering.
"""

from __future__ import annotations

import logging
import warnings
from pathlib import Path

import branca.colormap as cm
import folium
import folium.plugins
import h3
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import pandas as pd

from hazard_platform.viz.config import VizConfig, get_hazard_cmap, get_label

logger = logging.getLogger(__name__)


class SpatialMapper:
    """Spatial map visualization for hazard outputs.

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

    def folium_hex_map(
        self,
        df: pd.DataFrame,
        value_col: str = "hazard_index",
        date: str | None = None,
        title: str | None = None,
        save_path: Path | None = None,
    ) -> folium.Map:
        """Create an interactive Leaflet map with H3 hex cell coloring.

        .. deprecated::
            Use :func:`hazard_platform.viz.plat_maps.hex_map`, which renders on
            the GPU. Leaflet draws one SVG polygon per cell, so this path stops
            being interactive at roughly ten thousand cells - a single state at
            resolution 9 is far beyond that. Measured at ten thousand cells:
            9.56 MB and ten thousand DOM nodes here, against 0.29 MB and none
            through ``plat``.

            This function is kept, not removed: a few hundred cells in a
            notebook renders fine and needs no extra dependency.

        Args:
            df: DataFrame with h3_index_res9, value column.
            value_col: Column to color by.
            date: Optional date to filter.
            title: Map title.
            save_path: Optional HTML save path.

        Returns:
            folium Map object.
        """
        warnings.warn(
            "folium_hex_map draws one SVG node per cell and does not scale past "
            "roughly 10,000; prefer hazard_platform.viz.plat_maps.hex_map, which "
            "renders on the GPU. This function is not going away.",
            DeprecationWarning,
            stacklevel=2,
        )
        data = df.copy()
        if date and "date" in data.columns:
            data = data[data["date"].astype(str) == str(date)]

        m = folium.Map(
            location=[self.cfg.map_center_lat, self.cfg.map_center_lon],
            zoom_start=self.cfg.map_zoom,
            # CartoDB raster tiles now require an API key; OSM does not.
            tiles="OpenStreetMap",
        )

        values = data[value_col].dropna()
        if len(values) == 0:
            return m

        vmin, vmax = float(values.min()), float(values.max())
        colormap = cm.LinearColormap(
            colors=["#ffffff", self.cmap(0.3), self.cmap(0.6), self.cmap(0.9)],
            vmin=vmin, vmax=vmax,
            caption=get_label(value_col),
        )

        for _, row in data.iterrows():
            h3_id = row.get("h3_index_res9")
            val = row.get(value_col)
            if pd.isna(val) or pd.isna(h3_id):
                continue
            try:
                boundary = h3.cell_to_boundary(h3_id)
                polygon = [[lat, lon] for lat, lon in boundary]
                color = colormap(val)
                folium.Polygon(
                    locations=polygon,
                    color=color,
                    fill=True,
                    fill_color=color,
                    fill_opacity=0.7,
                    weight=0.5,
                    popup=f"{h3_id}<br>{value_col}: {val:.4f}",
                ).add_to(m)
            except Exception:
                continue

        colormap.add_to(m)
        if title:
            folium.map.Marker(
                [self.cfg.map_center_lat + 0.05, self.cfg.map_center_lon],
                icon=folium.DivIcon(html=f'<div style="font-size:14px;font-weight:bold">{title}</div>'),
            ).add_to(m)

        if save_path:
            m.save(str(save_path))
            logger.info("Saved folium map to %s", save_path)
        return m

    def matplotlib_hex_map(
        self,
        df: pd.DataFrame,
        value_col: str = "hazard_index",
        date: str | None = None,
        title: str | None = None,
        save_path: Path | None = None,
    ) -> plt.Figure:
        """Create static matplotlib map with H3 hex cells.

        Args:
            df: DataFrame with h3_index_res9, centroid_lat, centroid_lon, value.
            value_col: Column to color by.
            date: Optional date filter.
            title: Plot title.
            save_path: Save path.

        Returns:
            matplotlib Figure.
        """
        data = df.copy()
        if date and "date" in data.columns:
            data = data[data["date"].astype(str) == str(date)]

        fig, ax = plt.subplots(figsize=(self.cfg.figure_width, self.cfg.figure_height))

        values = data[value_col].dropna()
        if len(values) == 0:
            return fig

        vmin, vmax = float(values.min()), float(values.max())
        norm = mcolors.Normalize(vmin=vmin, vmax=vmax)

        for _, row in data.iterrows():
            h3_id = row.get("h3_index_res9")
            val = row.get(value_col)
            if pd.isna(val) or pd.isna(h3_id):
                continue
            try:
                boundary = h3.cell_to_boundary(h3_id)
                lons = [p[1] for p in boundary]
                lats = [p[0] for p in boundary]
                color = self.cmap(norm(val))
                ax.fill(lons, lats, color=color, edgecolor="gray", linewidth=0.2, alpha=0.85)
            except Exception:
                continue

        sm = plt.cm.ScalarMappable(cmap=self.cmap, norm=norm)
        sm.set_array([])
        plt.colorbar(sm, ax=ax, shrink=0.8, label=get_label(value_col))

        ax.set_xlabel("Longitude")
        ax.set_ylabel("Latitude")
        ax.set_title(title or f"{self.hazard_type.title()} — {get_label(value_col)}")
        ax.set_aspect("equal")

        if save_path:
            fig.savefig(save_path, dpi=self.cfg.figure_dpi, bbox_inches="tight")
        return fig

    def grid_cell_map(
        self,
        df: pd.DataFrame,
        value_col: str = "hazard_index",
        agg_func: str = "mean",
        title: str | None = None,
        save_path: Path | None = None,
    ) -> plt.Figure:
        """Create matplotlib map aggregated to gridMET 4km cells.

        Args:
            df: DataFrame with grid_cell_id, centroid_lat, centroid_lon, value.
            value_col: Column to aggregate and color.
            agg_func: Aggregation function ('mean', 'max', 'min').
            title: Plot title.
            save_path: Save path.

        Returns:
            matplotlib Figure.
        """
        if "grid_cell_id" not in df.columns:
            logger.warning("grid_cell_id not found, falling back to hex map")
            return self.matplotlib_hex_map(df, value_col, title=title, save_path=save_path)

        # Aggregate to grid cells
        agg = df.groupby("grid_cell_id").agg({
            value_col: agg_func,
            "centroid_lat": "mean",
            "centroid_lon": "mean",
        }).reset_index()

        fig, ax = plt.subplots(figsize=(self.cfg.figure_width, self.cfg.figure_height))
        values = agg[value_col].dropna()
        if len(values) == 0:
            return fig

        vmin, vmax = float(values.min()), float(values.max())
        norm = mcolors.Normalize(vmin=vmin, vmax=vmax)

        sc = ax.scatter(
            agg["centroid_lon"], agg["centroid_lat"],
            c=agg[value_col], cmap=self.cmap, norm=norm,
            s=80, edgecolors="gray", linewidth=0.3, alpha=0.85,
            marker="s",  # square for grid cells
        )
        plt.colorbar(sc, ax=ax, shrink=0.8, label=f"{get_label(value_col)} ({agg_func})")

        ax.set_xlabel("Longitude")
        ax.set_ylabel("Latitude")
        ax.set_title(title or f"{self.hazard_type.title()} — Grid Cell {get_label(value_col)}")
        ax.set_aspect("equal")

        if save_path:
            fig.savefig(save_path, dpi=self.cfg.figure_dpi, bbox_inches="tight")
        return fig
