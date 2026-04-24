"""Temporal animation for hazard evolution.

Generates MP4 videos showing how hazard fields evolve over time,
using matplotlib animation and imageio for encoding.
"""

from __future__ import annotations

import logging
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
import pandas as pd

from hazard_platform.viz.config import VizConfig, get_hazard_cmap, get_label, apply_science_style

logger = logging.getLogger(__name__)


class TemporalAnimator:
    """Temporal animation generator for hazard model outputs.

    Creates frame-by-frame animations of spatial hazard fields
    evolving over time, exported as MP4 or GIF.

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

    def animate_hex_field(
        self,
        df: pd.DataFrame,
        value_col: str = "hazard_index",
        date_col: str = "date",
        title_prefix: str | None = None,
        save_path: Path | None = None,
        max_frames: int = 365,
    ) -> Path | None:
        """Create MP4 animation of hex field evolution over time.

        Each frame renders the spatial hazard field for one date.

        Args:
            df: DataFrame with h3_index_res9, centroid_lat, centroid_lon,
                date, and value columns.
            value_col: Column to animate.
            date_col: Date column.
            title_prefix: Prefix for frame titles.
            save_path: Output MP4/GIF path.
            max_frames: Maximum number of frames.

        Returns:
            Path to saved animation, or None if not saved.
        """
        import imageio.v3 as iio

        data = df.copy()
        data[date_col] = pd.to_datetime(data[date_col])
        dates = sorted(data[date_col].unique())[:max_frames]

        if len(dates) == 0:
            logger.warning("No dates found for animation")
            return None

        # Global color range
        vmin = float(data[value_col].min())
        vmax = float(data[value_col].max())
        norm = mcolors.Normalize(vmin=vmin, vmax=vmax)

        prefix = title_prefix or self.hazard_type.title()
        frames = []

        with tempfile.TemporaryDirectory() as tmpdir:
            for idx, date in enumerate(dates):
                frame_data = data[data[date_col] == date]

                fig, ax = plt.subplots(
                    figsize=(self.cfg.figure_width * 0.8, self.cfg.figure_height * 0.8),
                )
                sc = ax.scatter(
                    frame_data["centroid_lon"],
                    frame_data["centroid_lat"],
                    c=frame_data[value_col],
                    cmap=self.cmap, norm=norm,
                    s=15, edgecolors="none", alpha=0.85,
                )

                ax.set_xlabel("Longitude")
                ax.set_ylabel("Latitude")
                date_str = pd.Timestamp(date).strftime("%Y-%m-%d")
                ax.set_title(f"{prefix} — {get_label(value_col)} — {date_str}")
                ax.set_aspect("equal")

                if idx == 0:
                    plt.colorbar(sc, ax=ax, shrink=0.8, label=get_label(value_col))

                frame_path = Path(tmpdir) / f"frame_{idx:04d}.png"
                fig.savefig(frame_path, dpi=self.cfg.animation_dpi, bbox_inches="tight")
                plt.close(fig)

                frame_img = iio.imread(frame_path)
                frames.append(frame_img)

                if idx % 50 == 0:
                    logger.info("Rendered frame %d/%d", idx + 1, len(dates))

        if save_path and frames:
            save_path = Path(save_path)
            if save_path.suffix == ".gif":
                iio.imwrite(save_path, frames, duration=1000 // self.cfg.animation_fps, loop=0)
            else:
                iio.imwrite(save_path, frames, fps=self.cfg.animation_fps)
            logger.info("Saved animation (%d frames) to %s", len(frames), save_path)
            return save_path

        return None

    def animate_raster_field(
        self,
        df: pd.DataFrame,
        value_col: str = "hazard_index",
        date_col: str = "date",
        n_grid: int = 50,
        method: str = "idw",
        title_prefix: str | None = None,
        save_path: Path | None = None,
        max_frames: int = 365,
    ) -> Path | None:
        """Create MP4 animation of interpolated raster field over time.

        Args:
            df: DataFrame.
            value_col: Column to animate.
            date_col: Date column.
            n_grid: Raster grid resolution.
            method: Interpolation method ('idw' or 'cubic').
            title_prefix: Frame title prefix.
            save_path: Output path.
            max_frames: Maximum frames.

        Returns:
            Path to saved animation.
        """
        import imageio.v3 as iio
        from scipy.interpolate import griddata

        data = df.copy()
        data[date_col] = pd.to_datetime(data[date_col])
        dates = sorted(data[date_col].unique())[:max_frames]

        if len(dates) == 0:
            return None

        all_lons = data["centroid_lon"].values
        all_lats = data["centroid_lat"].values
        lon_grid = np.linspace(all_lons.min(), all_lons.max(), n_grid)
        lat_grid = np.linspace(all_lats.min(), all_lats.max(), n_grid)
        LON, LAT = np.meshgrid(lon_grid, lat_grid)

        vmin = float(data[value_col].min())
        vmax = float(data[value_col].max())

        prefix = title_prefix or self.hazard_type.title()
        frames = []

        with tempfile.TemporaryDirectory() as tmpdir:
            for idx, date in enumerate(dates):
                frame_data = data[data[date_col] == date]
                if "h3_index_res9" in frame_data.columns:
                    frame_data = frame_data.groupby("h3_index_res9").agg({
                        "centroid_lat": "first", "centroid_lon": "first",
                        value_col: "mean",
                    }).reset_index()

                lons = frame_data["centroid_lon"].values
                lats = frame_data["centroid_lat"].values
                vals = frame_data[value_col].values
                valid = ~np.isnan(vals)

                if valid.sum() < 4:
                    continue

                interp_method = "cubic" if method != "idw" else "nearest"
                Z = griddata(
                    (lons[valid], lats[valid]), vals[valid],
                    (LON, LAT), method=interp_method,
                )

                fig, ax = plt.subplots(
                    figsize=(self.cfg.figure_width * 0.8, self.cfg.figure_height * 0.8),
                )
                im = ax.pcolormesh(LON, LAT, Z, cmap=self.cmap, vmin=vmin, vmax=vmax, shading="auto")
                date_str = pd.Timestamp(date).strftime("%Y-%m-%d")
                ax.set_title(f"{prefix} — {get_label(value_col)} — {date_str}")
                ax.set_xlabel("Longitude")
                ax.set_ylabel("Latitude")
                ax.set_aspect("equal")
                if idx == 0:
                    plt.colorbar(im, ax=ax, shrink=0.8, label=get_label(value_col))

                frame_path = Path(tmpdir) / f"frame_{idx:04d}.png"
                fig.savefig(frame_path, dpi=self.cfg.animation_dpi, bbox_inches="tight")
                plt.close(fig)

                frames.append(iio.imread(frame_path))

        if save_path and frames:
            save_path = Path(save_path)
            if save_path.suffix == ".gif":
                iio.imwrite(save_path, frames, duration=1000 // self.cfg.animation_fps, loop=0)
            else:
                iio.imwrite(save_path, frames, fps=self.cfg.animation_fps)
            logger.info("Saved raster animation (%d frames) to %s", len(frames), save_path)
            return save_path

        return None
