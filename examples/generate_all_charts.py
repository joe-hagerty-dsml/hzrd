#!/usr/bin/env python3
"""Generate diagnostic charts for all four hazard models using mock data.

Usage:
    python examples/generate_all_charts.py

Outputs charts to examples/charts/{wind,soil,corrosion,thermal}/
"""

from __future__ import annotations

import datetime
import logging
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Ensure src is on path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from hazard_platform.config.models import (
    BoundingBox, CoastMockConfig, DomainConfig, LandcoverMockConfig,
    MarineMockConfig, MockConfig, SoilsMockConfig, TerrainMockConfig,
)
from hazard_platform.spatial.domain import build_domain_grid
from hazard_platform.viz.config import VizConfig, apply_science_style
from hazard_platform.viz.model_plots import (
    CorrosionHazardPlotter,
    SoilHazardPlotter,
    ThermalHazardPlotter,
    WindHazardPlotter,
)
from hazard_platform.viz.raster import RasterExporter
from hazard_platform.viz.scientific import ScientificPlotter
from hazard_platform.viz.spatial_maps import SpatialMapper
from hazard_platform.viz.temporal_animation import TemporalAnimator
from hazard_platform.viz.three_d import ThreeDVisualizer
from hazard_platform.viz.vector_fields import VectorFieldPlotter

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
logger = logging.getLogger("chart_generator")

CHART_DIR = Path(__file__).resolve().parent / "charts"
START = datetime.date(2020, 1, 1)
END = datetime.date(2020, 12, 31)

# Use a small grid for fast generation
DOMAIN = DomainConfig(
    name="rhode_island",
    state_fips="44",
    bounding_box=BoundingBox(min_lon=-71.7, max_lon=-71.3, min_lat=41.4, max_lat=41.8),
    h3_resolution=5,  # coarse for fast chart generation
    h3_parent_resolutions=[3, 4],
    mock=MockConfig(
        seed=42,
        terrain=TerrainMockConfig(elevation_range_m=(0, 150), mean_elevation_m=40),
        soils=SoilsMockConfig(dominant_textures=["loam", "sandy_loam"], drainage_classes=["well_drained", "moderately_well"]),
        landcover=LandcoverMockConfig(nlcd_classes=[11, 21, 41, 42, 43]),
        coast=CoastMockConfig(max_distance_km=40),
        marine=MarineMockConfig(wave_height_range_m=(0, 3), surge_height_range_m=(0, 2)),
    ),
)


def build_grid() -> pd.DataFrame:
    """Build a small domain grid."""
    grid = build_domain_grid(DOMAIN)
    # Rename for consistency with res-9 column name used by pipelines
    if "h3_index_res9" not in grid.columns and "h3_index_res7" in grid.columns:
        grid = grid.rename(columns={"h3_index_res7": "h3_index_res9"})
    logger.info("Grid: %d cells", len(grid))
    return grid


# ═══════════════════════════════════════════════════════════════════════════
# WIND CHARTS
# ═══════════════════════════════════════════════════════════════════════════

def generate_wind_charts(grid: pd.DataFrame) -> None:
    """Generate wind hazard charts from mock pipeline output."""
    logger.info("=== Generating Wind Charts ===")
    out_dir = CHART_DIR / "wind"

    from hazard_platform.hazards.wind.pipeline import WindHazardPipeline
    from hazard_platform.mock.wind import generate_mock_wind

    # Generate mock wind observations
    rng = np.random.default_rng(42)
    dates = pd.date_range(START, END, freq="D")
    records = []
    for cell_idx, cell in enumerate(grid["h3_index_res9"].values):
        for d in dates:
            doy = d.timetuple().tm_yday
            seasonal = 1.0 + 0.3 * np.cos(2 * np.pi * (doy - 30) / 365)
            records.append({
                "h3_index_res9": cell,
                "timestamp": pd.Timestamp(d),
                "date": d.date(),
                "wind_speed_mps": max(0.5, rng.normal(8 * seasonal, 3)),
                "wind_direction_deg": rng.uniform(180, 300),
                "gust_speed_mps": max(1, rng.normal(12 * seasonal, 4)),
            })
    met_df = pd.DataFrame(records)

    # Build support
    support_df = grid.copy()
    support_df["z0_m"] = rng.uniform(0.01, 1.0, len(grid))
    support_df["roughness_class"] = rng.choice(["open", "rough", "urban"], len(grid))
    support_df["distance_to_coast_km"] = rng.uniform(0.5, 30, len(grid))
    support_df["marine_exposure"] = np.exp(-0.1 * support_df["distance_to_coast_km"])
    support_df["gust_factor"] = rng.uniform(1.3, 1.8, len(grid))
    support_df["elevation_m"] = rng.uniform(5, 100, len(grid))

    pipeline = WindHazardPipeline()
    result = pipeline.run(met_df, support_df)

    if len(result) == 0:
        logger.warning("Wind pipeline produced no output")
        return

    # Diagnostic suite
    plotter = WindHazardPlotter()
    plotter.full_diagnostic(result, out_dir)

    # Extra: wind rose using raw met data
    vf = VectorFieldPlotter()
    fig = vf.wind_rose(met_df)
    fig.savefig(out_dir / "wind_rose.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Quiver map — merge centroid coords into met_df
    met_with_coords = met_df.merge(grid[["h3_index_res9", "centroid_lat", "centroid_lon"]], on="h3_index_res9")
    fig = vf.quiver_map(met_with_coords, date=str(START))
    fig.savefig(out_dir / "wind_quiver.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 3D surface
    viz3d = ThreeDVisualizer("wind")
    fig3d = viz3d.surface_plot(result, "hazard_index", date=result["date"].iloc[len(result) // 2])
    if hasattr(fig3d, "write_html"):
        fig3d.write_html(str(out_dir / "wind_3d_surface.html"))

    # Raster
    raster = RasterExporter("wind")
    fig = raster.raster_map(result, "hazard_index", date=result["date"].iloc[0], method="idw", n_grid=50)
    fig.savefig(out_dir / "wind_raster_idw.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    logger.info("Wind charts complete: %s", out_dir)


# ═══════════════════════════════════════════════════════════════════════════
# SOIL CHARTS
# ═══════════════════════════════════════════════════════════════════════════

def generate_soil_charts(grid: pd.DataFrame) -> None:
    """Generate soil saturation hazard charts."""
    logger.info("=== Generating Soil Charts ===")
    out_dir = CHART_DIR / "soil"

    from hazard_platform.hazards.soil.pipeline import SoilHazardPipeline

    rng = np.random.default_rng(43)
    dates = pd.date_range(START, END, freq="D")
    records = []
    for cell in grid["h3_index_res9"].values:
        for d in dates:
            doy = d.timetuple().tm_yday
            seasonal_p = 0.5 * (1 + np.cos(2 * np.pi * (doy - 100) / 365))
            seasonal_t = 10.5 + 13 * np.cos(2 * np.pi * (doy - 200) / 365)
            records.append({
                "h3_index_res9": cell,
                "date": d.date(),
                "precipitation_mm": max(0, rng.exponential(5) * seasonal_p) if rng.random() < 0.3 else 0,
                "temperature_min_c": round(seasonal_t - rng.uniform(2, 7), 1),
                "temperature_max_c": round(seasonal_t + rng.uniform(2, 7), 1),
                "temperature_mean_c": round(seasonal_t + rng.uniform(-1, 1), 1),
                "radiation_wm2": max(30, 200 * (0.5 * (1 - np.cos(2 * np.pi * (doy - 172) / 365))) + rng.normal(0, 30)),
            })
    met_df = pd.DataFrame(records)

    support_df = grid.copy()
    support_df["runoff_coefficient"] = rng.uniform(0.15, 0.5, len(grid))
    support_df["infiltration_capacity_mm_hr"] = rng.uniform(5, 20, len(grid))
    support_df["drainage_factor"] = rng.uniform(0.3, 0.8, len(grid))
    support_df["storage_capacity_mm"] = rng.uniform(80, 250, len(grid))
    support_df["surface_wetness_index"] = rng.uniform(0.1, 0.6, len(grid))
    support_df["lateral_redistribution_factor"] = rng.uniform(0.05, 0.4, len(grid))

    pipeline = SoilHazardPipeline()
    result = pipeline.run(met_df, support_df)

    if len(result) == 0:
        logger.warning("Soil pipeline produced no output")
        return

    plotter = SoilHazardPlotter()
    plotter.full_diagnostic(result, out_dir)

    # Extra: raster kriging
    raster = RasterExporter("soil")
    fig = raster.raster_map(result, "hazard_index", date=result["date"].iloc[0], method="kriging", n_grid=50)
    fig.savefig(out_dir / "soil_raster_kriging.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Correlation matrix
    sci = ScientificPlotter("soil")
    cols = [c for c in ("saturation_ratio", "drainage_mm", "et_mm", "hazard_index") if c in result.columns]
    if len(cols) > 2:
        fig = sci.correlation_matrix(result, cols)
        fig.savefig(out_dir / "soil_correlation.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    # 3D
    viz3d = ThreeDVisualizer("soil")
    fig3d = viz3d.surface_plot(result, "hazard_index", date=result["date"].iloc[len(result) // 2])
    if hasattr(fig3d, "write_html"):
        fig3d.write_html(str(out_dir / "soil_3d_surface.html"))

    logger.info("Soil charts complete: %s", out_dir)


# ═══════════════════════════════════════════════════════════════════════════
# CORROSION CHARTS
# ═══════════════════════════════════════════════════════════════════════════

def generate_corrosion_charts(grid: pd.DataFrame) -> None:
    """Generate atmospheric corrosion hazard charts."""
    logger.info("=== Generating Corrosion Charts ===")
    out_dir = CHART_DIR / "corrosion"

    from hazard_platform.hazards.corrosion.pipeline import CorrosionHazardPipeline

    rng = np.random.default_rng(44)
    dates = pd.date_range(START, END, freq="D")

    met_records, chem_records = [], []
    for cell in grid["h3_index_res9"].values:
        for d in dates:
            doy = d.timetuple().tm_yday
            summer = 0.5 * (1 - np.cos(2 * np.pi * (doy - 172) / 365))
            winter = 1.0 - summer
            met_records.append({
                "h3_index_res9": cell, "date": d.date(),
                "relative_humidity_mean_pct": rng.uniform(50 + 20 * summer, 95),
                "relative_humidity_max_pct": rng.uniform(70, 100),
                "precipitation_mm": max(0, rng.exponential(4)) if rng.random() < 0.3 else 0,
                "temperature_mean_c": 10.5 + 13 * np.cos(2 * np.pi * (doy - 200) / 365) + rng.normal(0, 2),
            })
            chem_records.append({
                "h3_index_res9": cell, "date": d.date(),
                "chloride_dry_mg_m2_day": rng.uniform(1, 25) * (0.7 + 0.3 * summer),
                "chloride_wet_mg_m2_day": rng.uniform(0.5, 15) * (0.5 + 0.5 * winter),
                "chloride_total_mg_m2_day": rng.uniform(2, 35),
                "chloride_concentration_mg_l": rng.uniform(0.2, 8),
                "sulfur_dry_mg_m2_day": rng.uniform(0.5, 10) * (0.6 + 0.4 * winter),
                "sulfur_nitrogen_wet_mg_m2_day": rng.uniform(0.2, 5),
            })

    met_df = pd.DataFrame(met_records)
    chem_df = pd.DataFrame(chem_records)

    support_df = grid.copy()
    support_df["marine_exposure_index"] = rng.uniform(0.05, 0.9, len(grid))

    pipeline = CorrosionHazardPipeline()
    result = pipeline.run(met_df, chem_df, support_df)

    if len(result) == 0:
        logger.warning("Corrosion pipeline produced no output")
        return

    plotter = CorrosionHazardPlotter()
    plotter.full_diagnostic(result, out_dir)

    # Extra: time series
    sci = ScientificPlotter("corrosion")
    ts_cols = [c for c in ("time_of_wetness", "chloride_loading", "corrosion_baseline", "corrosion_hazard_index")
               if c in result.columns]
    cell0 = result["h3_index_res9"].iloc[0]
    fig = sci.time_series(result, value_cols=ts_cols, cell=cell0, title="Corrosion Components — Single Cell")
    fig.savefig(out_dir / "corrosion_timeseries.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Raster
    raster = RasterExporter("corrosion")
    fig = raster.raster_map(result, "corrosion_hazard_index", date=result["date"].iloc[len(result) // 2],
                            method="idw", n_grid=50)
    fig.savefig(out_dir / "corrosion_raster_idw.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 3D
    viz3d = ThreeDVisualizer("corrosion")
    fig3d = viz3d.surface_plot(result, "corrosion_hazard_index", date=result["date"].iloc[len(result) // 2])
    if hasattr(fig3d, "write_html"):
        fig3d.write_html(str(out_dir / "corrosion_3d_surface.html"))

    logger.info("Corrosion charts complete: %s", out_dir)


# ═══════════════════════════════════════════════════════════════════════════
# THERMAL CHARTS
# ═══════════════════════════════════════════════════════════════════════════

def generate_thermal_charts(grid: pd.DataFrame) -> None:
    """Generate thermal stress hazard charts."""
    logger.info("=== Generating Thermal Charts ===")
    out_dir = CHART_DIR / "thermal"

    from hazard_platform.hazards.thermal.pipeline import ThermalHazardPipeline

    rng = np.random.default_rng(45)
    dates = pd.date_range(START, END, freq="D")
    records = []
    for cell in grid["h3_index_res9"].values:
        for d in dates:
            doy = d.timetuple().tm_yday
            seasonal = 10.5 + 13 * np.cos(2 * np.pi * (doy - 200) / 365)
            summer = 0.5 * (1 - np.cos(2 * np.pi * (doy - 172) / 365))
            diurnal = rng.uniform(4, 16)
            records.append({
                "h3_index_res9": cell, "date": d.date(),
                "temperature_min_c": round(seasonal - diurnal / 2 + rng.normal(0, 1.5), 1),
                "temperature_max_c": round(seasonal + diurnal / 2 + rng.normal(0, 1.5), 1),
                "radiation_wm2": max(20, (50 + 250 * summer) + rng.normal(0, 30)),
                "vpd_kpa": max(0, rng.uniform(0.2, 3.5 * summer + 0.5)),
            })
    met_df = pd.DataFrame(records)
    support_df = grid.copy()

    pipeline = ThermalHazardPipeline()
    result = pipeline.run(met_df, support_df)

    if len(result) == 0:
        logger.warning("Thermal pipeline produced no output")
        return

    plotter = ThermalHazardPlotter()
    plotter.full_diagnostic(result, out_dir)

    # Extra: temperature time series
    sci = ScientificPlotter("thermal")
    ts_cols = [c for c in ("mean_temperature", "diurnal_temperature_range", "thermal_hazard_index")
               if c in result.columns]
    cell0 = result["h3_index_res9"].iloc[0]
    fig = sci.time_series(result, value_cols=ts_cols, cell=cell0, title="Thermal Components — Single Cell")
    fig.savefig(out_dir / "thermal_timeseries.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Anomaly heatmap
    if "temperature_anomaly" in result.columns:
        fig = sci.anomaly_heatmap(result, anomaly_col="temperature_anomaly", title="Temperature Anomaly Heatmap")
        fig.savefig(out_dir / "thermal_anomaly_heatmap.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    # Raster
    raster = RasterExporter("thermal")
    fig = raster.raster_map(result, "thermal_hazard_index", date=result["date"].iloc[len(result) // 2],
                            method="kriging", n_grid=50)
    fig.savefig(out_dir / "thermal_raster_kriging.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 3D
    viz3d = ThreeDVisualizer("thermal")
    fig3d = viz3d.surface_plot(result, "thermal_hazard_index", date=result["date"].iloc[len(result) // 2])
    if hasattr(fig3d, "write_html"):
        fig3d.write_html(str(out_dir / "thermal_3d_surface.html"))

    logger.info("Thermal charts complete: %s", out_dir)


# ═══════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════

def main() -> None:
    logger.info("Building domain grid...")
    grid = build_grid()
    logger.info("Grid built: %d cells", len(grid))

    generate_wind_charts(grid)
    generate_soil_charts(grid)
    generate_corrosion_charts(grid)
    generate_thermal_charts(grid)

    # Count outputs
    total = sum(1 for p in CHART_DIR.rglob("*") if p.is_file())
    logger.info("Done! %d total chart files in %s", total, CHART_DIR)


if __name__ == "__main__":
    main()
