"""Model-specific convenience plotters for all eight hazard / support models.

Provides pre-configured plot generators tailored to the scientific
elements of each model (wind, soil, corrosion, thermal, ice, snow,
snow_shedding, line_slap).
"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from hazard_platform.viz.config import VizConfig, apply_science_style, get_hazard_cmap, get_label
from hazard_platform.viz.raster import RasterExporter
from hazard_platform.viz.scientific import ScientificPlotter
from hazard_platform.viz.spatial_maps import SpatialMapper
from hazard_platform.viz.temporal_animation import TemporalAnimator
from hazard_platform.viz.three_d import ThreeDVisualizer
from hazard_platform.viz.vector_fields import VectorFieldPlotter

logger = logging.getLogger(__name__)


# ── Wind Hazard Plotter ─────────────────────────────────────────────────────

class WindHazardPlotter:
    """Pre-configured visualizations for wind loading hazard.

    Includes: wind rose, quiver map, streamlines, gust factor spatial,
    dynamic pressure distribution, hazard index maps, fatigue time series.
    """

    def __init__(self, config: VizConfig | None = None) -> None:
        self.cfg = config or VizConfig()
        self.sci = ScientificPlotter("wind", self.cfg)
        self.spatial = SpatialMapper("wind", self.cfg)
        self.vector = VectorFieldPlotter(self.cfg)
        self.three_d = ThreeDVisualizer("wind", self.cfg)
        self.raster = RasterExporter("wind", self.cfg)
        self.animator = TemporalAnimator("wind", self.cfg)

    def full_diagnostic(
        self, df: pd.DataFrame, output_dir: Path,
    ) -> list[Path]:
        """Generate full diagnostic plot suite for wind hazard output.

        Args:
            df: Wind hazard pipeline output DataFrame.
            output_dir: Directory for saved plots.

        Returns:
            List of saved file paths.
        """
        output_dir.mkdir(parents=True, exist_ok=True)
        paths = []

        # Hazard index distribution
        fig = self.sci.distribution(df, "hazard_index", title="Wind Hazard Index Distribution")
        p = output_dir / "wind_hazard_distribution.png"
        fig.savefig(p, dpi=self.cfg.figure_dpi, bbox_inches="tight")
        plt.close(fig)
        paths.append(p)

        # Exceedance curve
        fig = self.sci.hazard_exceedance(df, "hazard_index")
        p = output_dir / "wind_hazard_exceedance.png"
        fig.savefig(p, dpi=self.cfg.figure_dpi, bbox_inches="tight")
        plt.close(fig)
        paths.append(p)

        # Seasonal box
        fig = self.sci.seasonal_box(df, value_col="hazard_index")
        p = output_dir / "wind_seasonal_box.png"
        fig.savefig(p, dpi=self.cfg.figure_dpi, bbox_inches="tight")
        plt.close(fig)
        paths.append(p)

        # Monthly climatology
        fig = self.sci.monthly_climatology_bar(df, value_col="hazard_index")
        p = output_dir / "wind_monthly_climatology.png"
        fig.savefig(p, dpi=self.cfg.figure_dpi, bbox_inches="tight")
        plt.close(fig)
        paths.append(p)

        # Spatial map (first date)
        dates = sorted(df["date"].unique())
        if dates:
            fig = self.spatial.matplotlib_hex_map(df, "hazard_index", date=dates[0])
            p = output_dir / "wind_spatial_hazard.png"
            fig.savefig(p, dpi=self.cfg.figure_dpi, bbox_inches="tight")
            plt.close(fig)
            paths.append(p)

        # IDW raster
        if dates:
            fig = self.raster.raster_map(df, "hazard_index", date=dates[0], method="idw")
            p = output_dir / "wind_raster_idw.png"
            fig.savefig(p, dpi=self.cfg.figure_dpi, bbox_inches="tight")
            plt.close(fig)
            paths.append(p)

        logger.info("Wind diagnostic: %d plots saved to %s", len(paths), output_dir)
        return paths


# ── Soil Saturation Hazard Plotter ──────────────────────────────────────────

class SoilHazardPlotter:
    """Pre-configured visualizations for soil saturation hazard.

    Includes: saturation ratio time series, water balance components,
    drainage curves, threshold exceedance, anomaly heatmaps.
    """

    def __init__(self, config: VizConfig | None = None) -> None:
        self.cfg = config or VizConfig()
        self.sci = ScientificPlotter("soil", self.cfg)
        self.spatial = SpatialMapper("soil", self.cfg)
        self.raster = RasterExporter("soil", self.cfg)
        self.three_d = ThreeDVisualizer("soil", self.cfg)
        self.animator = TemporalAnimator("soil", self.cfg)

    def full_diagnostic(
        self, df: pd.DataFrame, output_dir: Path,
    ) -> list[Path]:
        output_dir.mkdir(parents=True, exist_ok=True)
        paths = []

        fig = self.sci.distribution(df, "hazard_index")
        p = output_dir / "soil_hazard_distribution.png"
        fig.savefig(p, dpi=self.cfg.figure_dpi, bbox_inches="tight")
        plt.close(fig)
        paths.append(p)

        fig = self.sci.hazard_exceedance(df, "hazard_index")
        p = output_dir / "soil_hazard_exceedance.png"
        fig.savefig(p, dpi=self.cfg.figure_dpi, bbox_inches="tight")
        plt.close(fig)
        paths.append(p)

        fig = self.sci.seasonal_box(df, value_col="hazard_index")
        p = output_dir / "soil_seasonal_box.png"
        fig.savefig(p, dpi=self.cfg.figure_dpi, bbox_inches="tight")
        plt.close(fig)
        paths.append(p)

        # Water balance components time series
        wb_cols = [c for c in ("saturation_ratio", "drainage_mm", "et_mm", "effective_precipitation_mm")
                   if c in df.columns]
        if wb_cols:
            fig = self.sci.time_series(df, value_cols=wb_cols, title="Water Balance Components")
            p = output_dir / "soil_water_balance_ts.png"
            fig.savefig(p, dpi=self.cfg.figure_dpi, bbox_inches="tight")
            plt.close(fig)
            paths.append(p)

        logger.info("Soil diagnostic: %d plots saved to %s", len(paths), output_dir)
        return paths


# ── Corrosion Hazard Plotter ────────────────────────────────────────────────

class CorrosionHazardPlotter:
    """Pre-configured visualizations for atmospheric corrosion hazard.

    Includes: TOW distributions, chloride/sulfur loading maps, marine
    enhancement visualization, corrosivity category maps.
    """

    def __init__(self, config: VizConfig | None = None) -> None:
        self.cfg = config or VizConfig()
        self.sci = ScientificPlotter("corrosion", self.cfg)
        self.spatial = SpatialMapper("corrosion", self.cfg)
        self.raster = RasterExporter("corrosion", self.cfg)
        self.three_d = ThreeDVisualizer("corrosion", self.cfg)
        self.animator = TemporalAnimator("corrosion", self.cfg)

    def full_diagnostic(
        self, df: pd.DataFrame, output_dir: Path,
    ) -> list[Path]:
        output_dir.mkdir(parents=True, exist_ok=True)
        paths = []

        fig = self.sci.distribution(df, "corrosion_hazard_index")
        p = output_dir / "corrosion_hazard_distribution.png"
        fig.savefig(p, dpi=self.cfg.figure_dpi, bbox_inches="tight")
        plt.close(fig)
        paths.append(p)

        fig = self.sci.hazard_exceedance(df, "corrosion_hazard_index")
        p = output_dir / "corrosion_hazard_exceedance.png"
        fig.savefig(p, dpi=self.cfg.figure_dpi, bbox_inches="tight")
        plt.close(fig)
        paths.append(p)

        # Correlation matrix of corrosion components
        corr_cols = [c for c in (
            "time_of_wetness", "chloride_loading", "sulfur_loading",
            "marine_chloride_loading", "wet_dry_cycles", "temperature_factor",
            "corrosion_baseline", "corrosion_hazard_index",
        ) if c in df.columns]
        if len(corr_cols) > 2:
            fig = self.sci.correlation_matrix(df, corr_cols)
            p = output_dir / "corrosion_correlation_matrix.png"
            fig.savefig(p, dpi=self.cfg.figure_dpi, bbox_inches="tight")
            plt.close(fig)
            paths.append(p)

        fig = self.sci.monthly_climatology_bar(df, value_col="corrosion_hazard_index")
        p = output_dir / "corrosion_monthly_climatology.png"
        fig.savefig(p, dpi=self.cfg.figure_dpi, bbox_inches="tight")
        plt.close(fig)
        paths.append(p)

        logger.info("Corrosion diagnostic: %d plots saved to %s", len(paths), output_dir)
        return paths


# ── Thermal Hazard Plotter ──────────────────────────────────────────────────

class ThermalHazardPlotter:
    """Pre-configured visualizations for thermal stress hazard.

    Includes: temperature distributions, degree day accumulation,
    diurnal range analysis, freeze-thaw cycling, thermal hazard maps.
    """

    def __init__(self, config: VizConfig | None = None) -> None:
        self.cfg = config or VizConfig()
        self.sci = ScientificPlotter("thermal", self.cfg)
        self.spatial = SpatialMapper("thermal", self.cfg)
        self.raster = RasterExporter("thermal", self.cfg)
        self.three_d = ThreeDVisualizer("thermal", self.cfg)
        self.animator = TemporalAnimator("thermal", self.cfg)

    def full_diagnostic(
        self, df: pd.DataFrame, output_dir: Path,
    ) -> list[Path]:
        output_dir.mkdir(parents=True, exist_ok=True)
        paths = []

        fig = self.sci.distribution(df, "thermal_hazard_index")
        p = output_dir / "thermal_hazard_distribution.png"
        fig.savefig(p, dpi=self.cfg.figure_dpi, bbox_inches="tight")
        plt.close(fig)
        paths.append(p)

        fig = self.sci.hazard_exceedance(df, "thermal_hazard_index")
        p = output_dir / "thermal_hazard_exceedance.png"
        fig.savefig(p, dpi=self.cfg.figure_dpi, bbox_inches="tight")
        plt.close(fig)
        paths.append(p)

        # Degree day components
        dd_cols = [c for c in ("heating_degree_support", "cooling_degree_support")
                   if c in df.columns]
        if dd_cols:
            fig = self.sci.time_series(df, value_cols=dd_cols, title="Degree Day Components")
            p = output_dir / "thermal_degree_days_ts.png"
            fig.savefig(p, dpi=self.cfg.figure_dpi, bbox_inches="tight")
            plt.close(fig)
            paths.append(p)

        # Diurnal range distribution
        if "diurnal_temperature_range" in df.columns:
            fig = self.sci.distribution(df, "diurnal_temperature_range")
            p = output_dir / "thermal_diurnal_range_dist.png"
            fig.savefig(p, dpi=self.cfg.figure_dpi, bbox_inches="tight")
            plt.close(fig)
            paths.append(p)

        fig = self.sci.seasonal_box(df, value_col="thermal_hazard_index")
        p = output_dir / "thermal_seasonal_box.png"
        fig.savefig(p, dpi=self.cfg.figure_dpi, bbox_inches="tight")
        plt.close(fig)
        paths.append(p)

        logger.info("Thermal diagnostic: %d plots saved to %s", len(paths), output_dir)
        return paths


# ── Ice Accretion Hazard Plotter ─────────────────────────────────────────────

class IceHazardPlotter:
    """Pre-configured visualizations for ice accretion hazard.

    Includes: icing efficiency distributions, freezing opportunity maps,
    near-freezing precipitation, chronic icing accumulation.
    """

    def __init__(self, config: VizConfig | None = None) -> None:
        self.cfg = config or VizConfig()
        self.sci = ScientificPlotter("ice", self.cfg)
        self.spatial = SpatialMapper("ice", self.cfg)
        self.raster = RasterExporter("ice", self.cfg)
        self.three_d = ThreeDVisualizer("ice", self.cfg)
        self.animator = TemporalAnimator("ice", self.cfg)

    def full_diagnostic(
        self, df: pd.DataFrame, output_dir: Path,
    ) -> list[Path]:
        output_dir.mkdir(parents=True, exist_ok=True)
        paths = []

        fig = self.sci.distribution(df, "ice_hazard_index")
        p = output_dir / "ice_hazard_distribution.png"
        fig.savefig(p, dpi=self.cfg.figure_dpi, bbox_inches="tight")
        plt.close(fig)
        paths.append(p)

        fig = self.sci.hazard_exceedance(df, "ice_hazard_index")
        p = output_dir / "ice_hazard_exceedance.png"
        fig.savefig(p, dpi=self.cfg.figure_dpi, bbox_inches="tight")
        plt.close(fig)
        paths.append(p)

        # Icing components
        ice_cols = [c for c in (
            "freezing_opportunity", "near_freezing_precipitation",
            "wetness_retention", "icing_efficiency", "icing_baseline",
        ) if c in df.columns]
        if len(ice_cols) > 2:
            fig = self.sci.correlation_matrix(df, ice_cols)
            p = output_dir / "ice_component_correlation.png"
            fig.savefig(p, dpi=self.cfg.figure_dpi, bbox_inches="tight")
            plt.close(fig)
            paths.append(p)

        fig = self.sci.seasonal_box(df, value_col="ice_hazard_index")
        p = output_dir / "ice_seasonal_box.png"
        fig.savefig(p, dpi=self.cfg.figure_dpi, bbox_inches="tight")
        plt.close(fig)
        paths.append(p)

        logger.info("Ice diagnostic: %d plots saved to %s", len(paths), output_dir)
        return paths


# ── Snow Accretion Hazard Plotter ────────────────────────────────────────────

class SnowHazardPlotter:
    """Pre-configured visualizations for snow accretion hazard.

    Includes: snow baseline distributions, sticking efficiency maps,
    wet snow precipitation, chronic snow accumulation.
    """

    def __init__(self, config: VizConfig | None = None) -> None:
        self.cfg = config or VizConfig()
        self.sci = ScientificPlotter("snow", self.cfg)
        self.spatial = SpatialMapper("snow", self.cfg)
        self.raster = RasterExporter("snow", self.cfg)
        self.three_d = ThreeDVisualizer("snow", self.cfg)
        self.animator = TemporalAnimator("snow", self.cfg)

    def full_diagnostic(
        self, df: pd.DataFrame, output_dir: Path,
    ) -> list[Path]:
        output_dir.mkdir(parents=True, exist_ok=True)
        paths = []

        fig = self.sci.distribution(df, "snow_hazard_index")
        p = output_dir / "snow_hazard_distribution.png"
        fig.savefig(p, dpi=self.cfg.figure_dpi, bbox_inches="tight")
        plt.close(fig)
        paths.append(p)

        fig = self.sci.hazard_exceedance(df, "snow_hazard_index")
        p = output_dir / "snow_hazard_exceedance.png"
        fig.savefig(p, dpi=self.cfg.figure_dpi, bbox_inches="tight")
        plt.close(fig)
        paths.append(p)

        # Snow components
        snow_cols = [c for c in (
            "wet_snow_temp_band", "wet_snow_precipitation",
            "sticking_efficiency", "wetness_retention", "snow_baseline",
        ) if c in df.columns]
        if len(snow_cols) > 2:
            fig = self.sci.correlation_matrix(df, snow_cols)
            p = output_dir / "snow_component_correlation.png"
            fig.savefig(p, dpi=self.cfg.figure_dpi, bbox_inches="tight")
            plt.close(fig)
            paths.append(p)

        fig = self.sci.seasonal_box(df, value_col="snow_hazard_index")
        p = output_dir / "snow_seasonal_box.png"
        fig.savefig(p, dpi=self.cfg.figure_dpi, bbox_inches="tight")
        plt.close(fig)
        paths.append(p)

        fig = self.sci.monthly_climatology_bar(df, value_col="snow_hazard_index")
        p = output_dir / "snow_monthly_climatology.png"
        fig.savefig(p, dpi=self.cfg.figure_dpi, bbox_inches="tight")
        plt.close(fig)
        paths.append(p)

        logger.info("Snow diagnostic: %d plots saved to %s", len(paths), output_dir)
        return paths


# ── Snow Shedding Support Plotter ───────────────────────────────────────────

class SnowSheddingHazardPlotter:
    """Pre-configured visualizations for the snow shedding support model.

    Includes: final support index distribution, exceedance curve, trigger
    correlation, monthly / seasonal climatology of the support index, and
    cumulative shedding opportunity time series.
    """

    def __init__(self, config: VizConfig | None = None) -> None:
        self.cfg = config or VizConfig()
        self.sci = ScientificPlotter("snow", self.cfg)
        self.spatial = SpatialMapper("snow", self.cfg)
        self.raster = RasterExporter("snow", self.cfg)
        self.three_d = ThreeDVisualizer("snow", self.cfg)
        self.animator = TemporalAnimator("snow", self.cfg)

    def full_diagnostic(
        self, df: pd.DataFrame, output_dir: Path,
    ) -> list[Path]:
        """Generate the full diagnostic plot suite for the shedding support model.

        Args:
            df: Output of ``SnowSheddingSupportPipeline.run`` (gold-shaped).
            output_dir: Directory for saved plots.

        Returns:
            List of saved file paths.
        """
        output_dir.mkdir(parents=True, exist_ok=True)
        paths = []

        # Final support index distribution
        fig = self.sci.distribution(
            df, "snow_shedding_support_index",
            title="Snow Shedding Support Index Distribution",
        )
        p = output_dir / "shedding_index_distribution.png"
        fig.savefig(p, dpi=self.cfg.figure_dpi, bbox_inches="tight")
        plt.close(fig)
        paths.append(p)

        # Exceedance curve
        fig = self.sci.hazard_exceedance(df, "snow_shedding_support_index")
        p = output_dir / "shedding_index_exceedance.png"
        fig.savefig(p, dpi=self.cfg.figure_dpi, bbox_inches="tight")
        plt.close(fig)
        paths.append(p)

        # Trigger correlation
        trig_cols = [c for c in (
            "temperature_trigger", "radiation_trigger", "wind_trigger",
            "load_instability", "retention_loss", "shedding_baseline",
            "shedding_probability", "shedding_intensity",
            "snow_shedding_support_index",
        ) if c in df.columns]
        if len(trig_cols) > 2:
            fig = self.sci.correlation_matrix(df, trig_cols)
            p = output_dir / "shedding_component_correlation.png"
            fig.savefig(p, dpi=self.cfg.figure_dpi, bbox_inches="tight")
            plt.close(fig)
            paths.append(p)

        # Seasonal + monthly climatology of the support index
        fig = self.sci.seasonal_box(df, value_col="snow_shedding_support_index")
        p = output_dir / "shedding_index_seasonal_box.png"
        fig.savefig(p, dpi=self.cfg.figure_dpi, bbox_inches="tight")
        plt.close(fig)
        paths.append(p)

        fig = self.sci.monthly_climatology_bar(
            df, value_col="snow_shedding_support_index",
        )
        p = output_dir / "shedding_index_monthly_climatology.png"
        fig.savefig(p, dpi=self.cfg.figure_dpi, bbox_inches="tight")
        plt.close(fig)
        paths.append(p)

        # Cumulative shedding opportunity time series (3/7/30 day)
        cum_cols = [c for c in (
            "cumulative_shedding_opportunity_3d",
            "cumulative_shedding_opportunity_7d",
            "cumulative_shedding_opportunity_30d",
        ) if c in df.columns]
        if cum_cols:
            fig = self.sci.time_series(
                df, value_cols=cum_cols,
                title="Cumulative Shedding Opportunity",
            )
            p = output_dir / "shedding_cumulative_opportunity_ts.png"
            fig.savefig(p, dpi=self.cfg.figure_dpi, bbox_inches="tight")
            plt.close(fig)
            paths.append(p)

        logger.info("Snow shedding diagnostic: %d plots saved to %s",
                    len(paths), output_dir)
        return paths


# ── Line Slap Support Plotter ───────────────────────────────────────────────

class LineSlapHazardPlotter:
    """Pre-configured visualizations for the Line Slap Support Model.

    Includes: final support index distribution, exceedance curve, trigger
    correlation, seasonal + monthly climatology of the support index, and
    cumulative line-slap opportunity time series.
    """

    def __init__(self, config: VizConfig | None = None) -> None:
        self.cfg = config or VizConfig()
        self.sci = ScientificPlotter("ice", self.cfg)
        self.spatial = SpatialMapper("ice", self.cfg)
        self.raster = RasterExporter("ice", self.cfg)
        self.three_d = ThreeDVisualizer("ice", self.cfg)
        self.animator = TemporalAnimator("ice", self.cfg)

    def full_diagnostic(
        self, df: pd.DataFrame, output_dir: Path,
    ) -> list[Path]:
        """Generate the full diagnostic plot suite.

        Args:
            df: Output of ``LineSlapSupportPipeline.run`` (gold-shaped).
            output_dir: Directory for saved plots.

        Returns:
            List of saved file paths.
        """
        output_dir.mkdir(parents=True, exist_ok=True)
        paths = []

        # Final support index distribution
        fig = self.sci.distribution(
            df, "line_slap_support_index",
            title="Line Slap Support Index Distribution",
        )
        p = output_dir / "line_slap_index_distribution.png"
        fig.savefig(p, dpi=self.cfg.figure_dpi, bbox_inches="tight")
        plt.close(fig)
        paths.append(p)

        # Exceedance curve
        fig = self.sci.hazard_exceedance(df, "line_slap_support_index")
        p = output_dir / "line_slap_index_exceedance.png"
        fig.savefig(p, dpi=self.cfg.figure_dpi, bbox_inches="tight")
        plt.close(fig)
        paths.append(p)

        # Trigger correlation
        trig_cols = [c for c in (
            "recent_release_support", "release_transition_support",
            "asymmetric_loading_support", "dynamic_excitation_support",
            "rebound_opportunity_support",
            "line_slap_baseline", "line_slap_probability", "line_slap_intensity",
            "line_slap_support_index",
        ) if c in df.columns]
        if len(trig_cols) > 2:
            fig = self.sci.correlation_matrix(df, trig_cols)
            p = output_dir / "line_slap_component_correlation.png"
            fig.savefig(p, dpi=self.cfg.figure_dpi, bbox_inches="tight")
            plt.close(fig)
            paths.append(p)

        # Seasonal + monthly climatology
        fig = self.sci.seasonal_box(df, value_col="line_slap_support_index")
        p = output_dir / "line_slap_index_seasonal_box.png"
        fig.savefig(p, dpi=self.cfg.figure_dpi, bbox_inches="tight")
        plt.close(fig)
        paths.append(p)

        fig = self.sci.monthly_climatology_bar(
            df, value_col="line_slap_support_index",
        )
        p = output_dir / "line_slap_index_monthly_climatology.png"
        fig.savefig(p, dpi=self.cfg.figure_dpi, bbox_inches="tight")
        plt.close(fig)
        paths.append(p)

        # Cumulative opportunity time series
        cum_cols = [c for c in (
            "cumulative_line_slap_opportunity_3d",
            "cumulative_line_slap_opportunity_7d",
            "cumulative_line_slap_opportunity_30d",
        ) if c in df.columns]
        if cum_cols:
            fig = self.sci.time_series(
                df, value_cols=cum_cols,
                title="Cumulative Line Slap Opportunity",
            )
            p = output_dir / "line_slap_cumulative_opportunity_ts.png"
            fig.savefig(p, dpi=self.cfg.figure_dpi, bbox_inches="tight")
            plt.close(fig)
            paths.append(p)

        logger.info("Line slap diagnostic: %d plots saved to %s",
                    len(paths), output_dir)
        return paths
