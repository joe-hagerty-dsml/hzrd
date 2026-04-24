"""Scientific charts for all hazard models.

Provides publication-quality time series, distributions, correlation
matrices, threshold exceedance plots, and model diagnostics.
"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd

from hazard_platform.viz.config import (
    VizConfig,
    apply_science_style,
    get_hazard_cmap,
    get_label,
    make_diverging_cmap,
)

logger = logging.getLogger(__name__)


class ScientificPlotter:
    """Scientific visualization for hazard model outputs.

    Args:
        hazard_type: One of 'wind', 'soil', 'corrosion', 'thermal'.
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

    def time_series(
        self,
        df: pd.DataFrame,
        date_col: str = "date",
        value_cols: list[str] | None = None,
        cell: str | None = None,
        title: str | None = None,
        save_path: Path | None = None,
    ) -> plt.Figure:
        """Plot time series for one or more variables.

        Args:
            df: DataFrame with date and value columns.
            date_col: Date column name.
            value_cols: Columns to plot (auto-detected if None).
            cell: Optional H3 cell to filter.
            title: Plot title.
            save_path: Optional path to save figure.

        Returns:
            matplotlib Figure.
        """
        data = df.copy()
        if cell:
            data = data[data["h3_index_res9"] == cell]
        data[date_col] = pd.to_datetime(data[date_col])
        data = data.sort_values(date_col)

        if value_cols is None:
            numeric = data.select_dtypes(include=[np.number]).columns
            value_cols = [c for c in numeric if c not in ("centroid_lat", "centroid_lon")][:5]

        n_cols = len(value_cols)
        fig, axes = plt.subplots(n_cols, 1, figsize=(self.cfg.figure_width, 3 * n_cols), sharex=True)
        if n_cols == 1:
            axes = [axes]

        colors = plt.cm.Set2(np.linspace(0, 1, n_cols))
        for ax, col, color in zip(axes, value_cols, colors):
            ax.plot(data[date_col], data[col], color=color, linewidth=0.8, alpha=0.9)
            ax.set_ylabel(get_label(col), fontsize=self.cfg.label_fontsize)
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
            ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))

        axes[0].set_title(title or f"{self.hazard_type.title()} — Time Series", fontsize=self.cfg.title_fontsize)
        axes[-1].set_xlabel("Date")
        plt.xticks(rotation=45)

        if save_path:
            fig.savefig(save_path, dpi=self.cfg.figure_dpi, bbox_inches="tight")
            logger.info("Saved time series to %s", save_path)
        return fig

    def distribution(
        self,
        df: pd.DataFrame,
        col: str,
        title: str | None = None,
        bins: int = 50,
        save_path: Path | None = None,
    ) -> plt.Figure:
        """Plot histogram with KDE and summary statistics.

        Args:
            df: DataFrame.
            col: Column to plot.
            title: Plot title.
            bins: Number of histogram bins.
            save_path: Optional save path.

        Returns:
            matplotlib Figure.
        """
        fig, ax = plt.subplots(figsize=(self.cfg.figure_width, self.cfg.figure_height * 0.7))
        values = df[col].dropna()

        ax.hist(values, bins=bins, density=True, alpha=0.6, color=self.cmap(0.6), edgecolor="white", linewidth=0.5)

        # KDE overlay
        from scipy.stats import gaussian_kde
        if len(values) > 10:
            kde = gaussian_kde(values)
            x_range = np.linspace(values.min(), values.max(), 200)
            ax.plot(x_range, kde(x_range), color=self.cmap(0.9), linewidth=2, label="KDE")

        # Stats annotation
        stats_text = f"n={len(values):,}\nμ={values.mean():.3f}\nσ={values.std():.3f}\nmed={values.median():.3f}"
        ax.text(0.97, 0.95, stats_text, transform=ax.transAxes, va="top", ha="right",
                fontsize=self.cfg.tick_fontsize, bbox=dict(boxstyle="round", facecolor="white", alpha=0.8))

        ax.set_xlabel(get_label(col))
        ax.set_ylabel("Density")
        ax.set_title(title or f"{self.hazard_type.title()} — {get_label(col)} Distribution")
        ax.legend()

        if save_path:
            fig.savefig(save_path, dpi=self.cfg.figure_dpi, bbox_inches="tight")
        return fig

    def hazard_exceedance(
        self,
        df: pd.DataFrame,
        hazard_col: str = "hazard_index",
        thresholds: list[float] | None = None,
        title: str | None = None,
        save_path: Path | None = None,
    ) -> plt.Figure:
        """Plot hazard exceedance probability curve.

        P(H > h) for a range of threshold values.

        Args:
            df: DataFrame with hazard index column.
            hazard_col: Hazard index column name.
            thresholds: Custom threshold values (auto if None).
            title: Plot title.
            save_path: Save path.

        Returns:
            matplotlib Figure.
        """
        fig, ax = plt.subplots(figsize=(self.cfg.figure_width, self.cfg.figure_height * 0.7))
        values = df[hazard_col].dropna().values

        if thresholds is None:
            thresholds = np.linspace(0.01, 0.99, 100).tolist()

        probs = [np.mean(values > t) for t in thresholds]

        ax.plot(thresholds, probs, color=self.cmap(0.7), linewidth=2)
        ax.fill_between(thresholds, probs, alpha=0.15, color=self.cmap(0.5))
        ax.set_xlabel(f"{get_label(hazard_col)} Threshold")
        ax.set_ylabel("P(H > threshold)")
        ax.set_title(title or f"{self.hazard_type.title()} — Exceedance Probability")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.grid(True, alpha=0.3)

        if save_path:
            fig.savefig(save_path, dpi=self.cfg.figure_dpi, bbox_inches="tight")
        return fig

    def correlation_matrix(
        self,
        df: pd.DataFrame,
        cols: list[str] | None = None,
        title: str | None = None,
        save_path: Path | None = None,
    ) -> plt.Figure:
        """Plot correlation matrix heatmap.

        Args:
            df: DataFrame.
            cols: Columns to include (auto-detected if None).
            title: Plot title.
            save_path: Save path.

        Returns:
            matplotlib Figure.
        """
        if cols is None:
            cols = df.select_dtypes(include=[np.number]).columns.tolist()
            cols = [c for c in cols if c not in ("centroid_lat", "centroid_lon")][:12]

        corr = df[cols].corr()
        fig, ax = plt.subplots(figsize=(self.cfg.figure_width, self.cfg.figure_width * 0.8))

        im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
        ax.set_xticks(range(len(cols)))
        ax.set_yticks(range(len(cols)))
        labels = [get_label(c)[:20] for c in cols]
        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=self.cfg.tick_fontsize - 1)
        ax.set_yticklabels(labels, fontsize=self.cfg.tick_fontsize - 1)

        # Annotate cells
        for i in range(len(cols)):
            for j in range(len(cols)):
                val = corr.values[i, j]
                color = "white" if abs(val) > 0.6 else "black"
                ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                        fontsize=self.cfg.tick_fontsize - 2, color=color)

        plt.colorbar(im, ax=ax, shrink=0.8, label="Correlation")
        ax.set_title(title or f"{self.hazard_type.title()} — Correlation Matrix")

        if save_path:
            fig.savefig(save_path, dpi=self.cfg.figure_dpi, bbox_inches="tight")
        return fig

    def anomaly_heatmap(
        self,
        df: pd.DataFrame,
        date_col: str = "date",
        anomaly_col: str = "anomaly",
        cell_col: str = "h3_index_res9",
        title: str | None = None,
        save_path: Path | None = None,
    ) -> plt.Figure:
        """Plot anomaly heatmap (time x cell).

        Args:
            df: DataFrame with date, cell, anomaly columns.
            date_col: Date column.
            anomaly_col: Anomaly column.
            cell_col: Cell identifier column.
            title: Plot title.
            save_path: Save path.

        Returns:
            matplotlib Figure.
        """
        pivot = df.pivot_table(index=cell_col, columns=date_col, values=anomaly_col, aggfunc="mean")

        fig, ax = plt.subplots(figsize=(self.cfg.figure_width, max(4, len(pivot) * 0.3)))
        vmax = max(abs(pivot.min().min()), abs(pivot.max().max()))
        im = ax.imshow(pivot.values, cmap=make_diverging_cmap(self.hazard_type),
                       vmin=-vmax, vmax=vmax, aspect="auto")

        n_dates = pivot.shape[1]
        tick_spacing = max(1, n_dates // 10)
        ax.set_xticks(range(0, n_dates, tick_spacing))
        ax.set_xticklabels([str(pivot.columns[i])[:10] for i in range(0, n_dates, tick_spacing)],
                           rotation=45, ha="right", fontsize=self.cfg.tick_fontsize - 1)
        ax.set_ylabel("Cell")
        plt.colorbar(im, ax=ax, shrink=0.8, label=get_label(anomaly_col))
        ax.set_title(title or f"{self.hazard_type.title()} — Anomaly Heatmap")

        if save_path:
            fig.savefig(save_path, dpi=self.cfg.figure_dpi, bbox_inches="tight")
        return fig

    def seasonal_box(
        self,
        df: pd.DataFrame,
        date_col: str = "date",
        value_col: str = "hazard_index",
        title: str | None = None,
        save_path: Path | None = None,
    ) -> plt.Figure:
        """Plot seasonal boxplots.

        Args:
            df: DataFrame.
            date_col: Date column.
            value_col: Value column.
            title: Plot title.
            save_path: Save path.

        Returns:
            matplotlib Figure.
        """
        data = df.copy()
        data[date_col] = pd.to_datetime(data[date_col])
        month_to_season = {12: "DJF", 1: "DJF", 2: "DJF",
                           3: "MAM", 4: "MAM", 5: "MAM",
                           6: "JJA", 7: "JJA", 8: "JJA",
                           9: "SON", 10: "SON", 11: "SON"}
        data["season"] = data[date_col].dt.month.map(month_to_season)

        fig, ax = plt.subplots(figsize=(self.cfg.figure_width * 0.6, self.cfg.figure_height * 0.7))
        season_order = ["DJF", "MAM", "JJA", "SON"]
        box_data = [data[data["season"] == s][value_col].dropna().values for s in season_order]

        bp = ax.boxplot(box_data, tick_labels=season_order, patch_artist=True, notch=True)
        colors = [self.cmap(i / 4) for i in range(4)]
        for patch, color in zip(bp["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)

        ax.set_xlabel("Season")
        ax.set_ylabel(get_label(value_col))
        ax.set_title(title or f"{self.hazard_type.title()} — Seasonal Distribution")

        if save_path:
            fig.savefig(save_path, dpi=self.cfg.figure_dpi, bbox_inches="tight")
        return fig

    def monthly_climatology_bar(
        self,
        df: pd.DataFrame,
        date_col: str = "date",
        value_col: str = "hazard_index",
        title: str | None = None,
        save_path: Path | None = None,
    ) -> plt.Figure:
        """Plot monthly climatology as bar chart with error bars.

        Args:
            df: DataFrame.
            date_col: Date column.
            value_col: Value column.
            title: Plot title.
            save_path: Save path.

        Returns:
            matplotlib Figure.
        """
        data = df.copy()
        data[date_col] = pd.to_datetime(data[date_col])
        data["month"] = data[date_col].dt.month

        monthly = data.groupby("month")[value_col].agg(["mean", "std"]).reindex(range(1, 13))

        fig, ax = plt.subplots(figsize=(self.cfg.figure_width * 0.8, self.cfg.figure_height * 0.7))
        months = range(1, 13)
        month_labels = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                        "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

        bars = ax.bar(months, monthly["mean"], yerr=monthly["std"],
                      color=[self.cmap(m / 12) for m in months],
                      edgecolor="white", linewidth=0.5, capsize=3, alpha=0.85)

        ax.set_xticks(months)
        ax.set_xticklabels(month_labels)
        ax.set_ylabel(get_label(value_col))
        ax.set_title(title or f"{self.hazard_type.title()} — Monthly Climatology")

        if save_path:
            fig.savefig(save_path, dpi=self.cfg.figure_dpi, bbox_inches="tight")
        return fig
