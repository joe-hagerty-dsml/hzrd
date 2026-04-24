#!/usr/bin/env python3
"""Generate comprehensive GIS map examples for all hazard models.

Produces:
- Folium interactive hex maps (HTML)
- Folium interactive grid cell maps (HTML)
- Matplotlib hex cell maps (PNG)
- GridMET 4km grid cell maps (PNG)
- IDW raster interpolation maps (PNG)
- Kriging raster interpolation maps (PNG)
- Vector quiver maps (PNG) — wind
- Streamline maps (PNG) — wind
- 3D surface plots (HTML)
- Multi-layer 3D (HTML)

Usage:
    python examples/generate_gis_maps.py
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

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from hazard_platform.config.models import (
    BoundingBox, CoastMockConfig, DomainConfig, LandcoverMockConfig,
    MarineMockConfig, MockConfig, SoilsMockConfig, TerrainMockConfig,
)
from hazard_platform.spatial.domain import build_domain_grid
from hazard_platform.viz.config import VizConfig
from hazard_platform.viz.raster import RasterExporter
from hazard_platform.viz.spatial_maps import SpatialMapper
from hazard_platform.viz.three_d import ThreeDVisualizer
from hazard_platform.viz.vector_fields import VectorFieldPlotter

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
logger = logging.getLogger("gis_maps")

MAP_DIR = Path(__file__).resolve().parent / "charts" / "gis_maps"
START = datetime.date(2020, 1, 1)
END = datetime.date(2020, 12, 31)

DOMAIN = DomainConfig(
    name="rhode_island", state_fips="44",
    bounding_box=BoundingBox(min_lon=-71.7, max_lon=-71.3, min_lat=41.4, max_lat=41.8),
    h3_resolution=5, h3_parent_resolutions=[3, 4],
    mock=MockConfig(
        seed=42,
        terrain=TerrainMockConfig(elevation_range_m=(0, 150), mean_elevation_m=40),
        soils=SoilsMockConfig(dominant_textures=["loam"], drainage_classes=["well_drained"]),
        landcover=LandcoverMockConfig(nlcd_classes=[11, 21, 41, 42]),
        coast=CoastMockConfig(max_distance_km=40),
        marine=MarineMockConfig(wave_height_range_m=(0, 3), surge_height_range_m=(0, 2)),
    ),
)

VIZ_CFG = VizConfig(
    map_center_lat=41.6,
    map_center_lon=-71.5,
    map_zoom=10,
)


def build_grid() -> pd.DataFrame:
    grid = build_domain_grid(DOMAIN)
    if "h3_index_res9" not in grid.columns:
        first_h3_col = [c for c in grid.columns if c.startswith("h3_index_res")][0]
        grid = grid.rename(columns={first_h3_col: "h3_index_res9"})
    return grid


def run_all_pipelines(grid: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Run all 4 pipelines and return results dict."""
    rng = np.random.default_rng(42)
    dates = pd.date_range(START, END, freq="D")
    cells = grid["h3_index_res9"].values
    n_cells = len(cells)
    results = {}

    # ── WIND ────────────────────────────────────────────────────────
    logger.info("Running wind pipeline...")
    from hazard_platform.hazards.wind.pipeline import WindHazardPipeline

    wind_records = []
    for cell in cells:
        for d in dates:
            doy = d.timetuple().tm_yday
            seasonal = 1.0 + 0.3 * np.cos(2 * np.pi * (doy - 30) / 365)
            wind_records.append({
                "h3_index_res9": cell, "timestamp": pd.Timestamp(d), "date": d.date(),
                "wind_speed_mps": max(0.5, rng.normal(8 * seasonal, 3)),
                "wind_direction_deg": rng.uniform(180, 300),
                "gust_speed_mps": max(1, rng.normal(12 * seasonal, 4)),
            })
    wind_met = pd.DataFrame(wind_records)
    wind_support = grid.copy()
    wind_support["z0_m"] = rng.uniform(0.01, 1.0, n_cells)
    wind_support["roughness_class"] = rng.choice(["open", "rough", "urban"], n_cells)
    wind_support["distance_to_coast_km"] = rng.uniform(0.5, 30, n_cells)
    wind_support["marine_exposure"] = np.exp(-0.1 * wind_support["distance_to_coast_km"])
    wind_support["gust_factor"] = rng.uniform(1.3, 1.8, n_cells)
    wind_support["elevation_m"] = rng.uniform(5, 100, n_cells)
    results["wind"] = WindHazardPipeline().run(wind_met, wind_support)
    results["wind_met"] = wind_met.merge(grid[["h3_index_res9", "centroid_lat", "centroid_lon"]], on="h3_index_res9")

    # ── SOIL ────────────────────────────────────────────────────────
    logger.info("Running soil pipeline...")
    from hazard_platform.hazards.soil.pipeline import SoilHazardPipeline

    soil_records = []
    for cell in cells:
        for d in dates:
            doy = d.timetuple().tm_yday
            seasonal_t = 10.5 + 13 * np.cos(2 * np.pi * (doy - 200) / 365)
            soil_records.append({
                "h3_index_res9": cell, "date": d.date(),
                "precipitation_mm": max(0, rng.exponential(5) * (0.5 + 0.5 * np.cos(2 * np.pi * (doy - 100) / 365))) if rng.random() < 0.3 else 0,
                "temperature_min_c": round(seasonal_t - rng.uniform(2, 7), 1),
                "temperature_max_c": round(seasonal_t + rng.uniform(2, 7), 1),
                "temperature_mean_c": round(seasonal_t + rng.uniform(-1, 1), 1),
                "radiation_wm2": max(30, 200 * (0.5 * (1 - np.cos(2 * np.pi * (doy - 172) / 365))) + rng.normal(0, 30)),
            })
    soil_met = pd.DataFrame(soil_records)
    soil_support = grid.copy()
    soil_support["runoff_coefficient"] = rng.uniform(0.15, 0.5, n_cells)
    soil_support["infiltration_capacity_mm_hr"] = rng.uniform(5, 20, n_cells)
    soil_support["drainage_factor"] = rng.uniform(0.3, 0.8, n_cells)
    soil_support["storage_capacity_mm"] = rng.uniform(80, 250, n_cells)
    soil_support["surface_wetness_index"] = rng.uniform(0.1, 0.6, n_cells)
    soil_support["lateral_redistribution_factor"] = rng.uniform(0.05, 0.4, n_cells)
    results["soil"] = SoilHazardPipeline().run(soil_met, soil_support)

    # ── CORROSION ───────────────────────────────────────────────────
    logger.info("Running corrosion pipeline...")
    from hazard_platform.hazards.corrosion.pipeline import CorrosionHazardPipeline

    corr_met_records, corr_chem_records = [], []
    for cell in cells:
        for d in dates:
            doy = d.timetuple().tm_yday
            summer = 0.5 * (1 - np.cos(2 * np.pi * (doy - 172) / 365))
            corr_met_records.append({
                "h3_index_res9": cell, "date": d.date(),
                "relative_humidity_mean_pct": rng.uniform(50 + 20 * summer, 95),
                "relative_humidity_max_pct": rng.uniform(70, 100),
                "precipitation_mm": max(0, rng.exponential(4)) if rng.random() < 0.3 else 0,
                "temperature_mean_c": 10.5 + 13 * np.cos(2 * np.pi * (doy - 200) / 365) + rng.normal(0, 2),
            })
            corr_chem_records.append({
                "h3_index_res9": cell, "date": d.date(),
                "chloride_dry_mg_m2_day": rng.uniform(1, 25),
                "chloride_wet_mg_m2_day": rng.uniform(0.5, 15),
                "chloride_total_mg_m2_day": rng.uniform(2, 35),
                "chloride_concentration_mg_l": rng.uniform(0.2, 8),
                "sulfur_dry_mg_m2_day": rng.uniform(0.5, 10),
                "sulfur_nitrogen_wet_mg_m2_day": rng.uniform(0.2, 5),
            })
    corr_support = grid.copy()
    corr_support["marine_exposure_index"] = rng.uniform(0.05, 0.9, n_cells)
    results["corrosion"] = CorrosionHazardPipeline().run(
        pd.DataFrame(corr_met_records), pd.DataFrame(corr_chem_records), corr_support,
    )

    # ── THERMAL ─────────────────────────────────────────────────────
    logger.info("Running thermal pipeline...")
    from hazard_platform.hazards.thermal.pipeline import ThermalHazardPipeline

    therm_records = []
    for cell in cells:
        for d in dates:
            doy = d.timetuple().tm_yday
            seasonal = 10.5 + 13 * np.cos(2 * np.pi * (doy - 200) / 365)
            summer = 0.5 * (1 - np.cos(2 * np.pi * (doy - 172) / 365))
            diurnal = rng.uniform(4, 16)
            therm_records.append({
                "h3_index_res9": cell, "date": d.date(),
                "temperature_min_c": round(seasonal - diurnal / 2, 1),
                "temperature_max_c": round(seasonal + diurnal / 2, 1),
                "radiation_wm2": max(20, (50 + 250 * summer) + rng.normal(0, 30)),
                "vpd_kpa": max(0, rng.uniform(0.2, 3.5 * summer + 0.5)),
            })
    results["thermal"] = ThermalHazardPipeline().run(pd.DataFrame(therm_records), grid.copy())

    return results


def save(fig, path: Path) -> None:
    """Save and close a matplotlib figure."""
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("  -> %s", path.name)


def generate_gis_maps(grid: pd.DataFrame, results: dict[str, pd.DataFrame]) -> None:
    """Generate all GIS map variants for all models."""

    # Pick a mid-year date for snapshot maps
    mid_date = "2020-07-01"
    winter_date = "2020-01-15"

    models = {
        "wind": {"df": results["wind"], "hazard_col": "hazard_index"},
        "soil": {"df": results["soil"], "hazard_col": "hazard_index"},
        "corrosion": {"df": results["corrosion"], "hazard_col": "corrosion_hazard_index"},
        "thermal": {"df": results["thermal"], "hazard_col": "thermal_hazard_index"},
    }

    for model_name, spec in models.items():
        df = spec["df"]
        hcol = spec["hazard_col"]
        out = MAP_DIR / model_name
        out.mkdir(parents=True, exist_ok=True)
        logger.info("=== GIS Maps: %s ===", model_name.upper())

        if len(df) == 0:
            logger.warning("  No data for %s, skipping", model_name)
            continue

        mapper = SpatialMapper(model_name, VIZ_CFG)
        raster = RasterExporter(model_name, VIZ_CFG)
        viz3d = ThreeDVisualizer(model_name, VIZ_CFG)

        # ── 1) Folium interactive hex maps ──────────────────────────
        logger.info("  Folium hex maps...")
        for date_label, date_val in [("summer", mid_date), ("winter", winter_date)]:
            m = mapper.folium_hex_map(
                df, hcol, date=date_val,
                title=f"{model_name.title()} Hazard — {date_label.title()}",
                save_path=out / f"folium_hex_{date_label}.html",
            )

        # ── 2) Matplotlib hex maps ──────────────────────────────────
        logger.info("  Matplotlib hex maps...")
        for date_label, date_val in [("summer", mid_date), ("winter", winter_date)]:
            fig = mapper.matplotlib_hex_map(
                df, hcol, date=date_val,
                title=f"{model_name.title()} — Hex Map ({date_label.title()})",
            )
            save(fig, out / f"hex_map_{date_label}.png")

        # ── 3) GridMET 4km grid cell maps ───────────────────────────
        logger.info("  Grid cell maps...")
        if "grid_cell_id" in df.columns:
            for date_label, date_val in [("summer", mid_date), ("winter", winter_date)]:
                date_df = df[df["date"].astype(str) == date_val]
                if len(date_df) > 0:
                    fig = mapper.grid_cell_map(
                        date_df, hcol, agg_func="mean",
                        title=f"{model_name.title()} — 4km Grid ({date_label.title()})",
                    )
                    save(fig, out / f"grid_cell_map_{date_label}.png")

        # ── 4) IDW raster maps ──────────────────────────────────────
        logger.info("  IDW raster maps...")
        for date_label, date_val in [("summer", mid_date), ("winter", winter_date)]:
            fig = raster.raster_map(
                df, hcol, date=date_val, method="idw", n_grid=60,
                title=f"{model_name.title()} — IDW Raster ({date_label.title()})",
            )
            save(fig, out / f"raster_idw_{date_label}.png")

        # ── 5) Kriging raster maps ──────────────────────────────────
        logger.info("  Kriging raster maps...")
        for date_label, date_val in [("summer", mid_date), ("winter", winter_date)]:
            fig = raster.raster_map(
                df, hcol, date=date_val, method="kriging", n_grid=60,
                title=f"{model_name.title()} — Kriging Raster ({date_label.title()})",
            )
            save(fig, out / f"raster_kriging_{date_label}.png")

        # ── 6) 3D surface plots ─────────────────────────────────────
        logger.info("  3D surfaces...")
        for date_label, date_val in [("summer", mid_date)]:
            fig3d = viz3d.surface_plot(
                df, hcol, date=date_val, n_grid=30,
                title=f"{model_name.title()} — 3D Hazard Surface ({date_label.title()})",
                save_path=out / f"surface_3d_{date_label}.html",
            )

        # ── 7) 3D scatter ───────────────────────────────────────────
        logger.info("  3D scatter...")
        fig3d = viz3d.scatter_3d(
            df, hcol, date=mid_date,
            title=f"{model_name.title()} — 3D Scatter",
            save_path=out / f"scatter_3d.html",
        )

        # ── 8) Multi-layer 3D (model-specific components) ──────────
        logger.info("  Multi-layer 3D...")
        layer_cols = {
            "wind": ["hazard_index"],
            "soil": ["saturation_ratio_adjusted", "hazard_index"],
            "corrosion": ["time_of_wetness", "corrosion_baseline", "corrosion_hazard_index"],
            "thermal": ["mean_temperature", "thermal_baseline", "thermal_hazard_index"],
        }
        cols = [c for c in layer_cols.get(model_name, [hcol]) if c in df.columns]
        if len(cols) > 1:
            fig3d = viz3d.multi_layer_surface(
                df, cols, date=mid_date, n_grid=25,
                title=f"{model_name.title()} — Multi-Layer Components",
                save_path=out / f"multi_layer_3d.html",
            )

        # ── 9) Raster arrays export (GeoTIFF-ready) ────────────────
        logger.info("  Raster array export...")
        arr = raster.export_array(df, hcol, date=mid_date, method="idw", n_grid=60)
        np.save(out / f"raster_array_{model_name}.npy", arr["values"])

    # ── 10) Wind-specific: vector maps ──────────────────────────────
    logger.info("=== Wind-specific vector maps ===")
    wind_out = MAP_DIR / "wind"
    vf = VectorFieldPlotter(VIZ_CFG)
    wind_met = results.get("wind_met")

    if wind_met is not None and len(wind_met) > 0:
        # Quiver maps
        for date_label, date_val in [("summer", mid_date), ("winter", winter_date)]:
            fig = vf.quiver_map(
                wind_met, date=date_val,
                magnitude_col="gust_speed_mps",
                title=f"Wind Vectors — {date_label.title()} (colored by gust)",
            )
            save(fig, wind_out / f"quiver_{date_label}.png")

        # Streamline maps
        for date_label, date_val in [("summer", mid_date), ("winter", winter_date)]:
            fig = vf.streamline_plot(
                wind_met, date=date_val, n_grid=20,
                title=f"Wind Streamlines — {date_label.title()}",
            )
            save(fig, wind_out / f"streamlines_{date_label}.png")

        # Wind rose by season
        for season, months in [("winter", [12, 1, 2]), ("summer", [6, 7, 8])]:
            wind_met["_month"] = pd.to_datetime(wind_met["date"]).dt.month
            season_df = wind_met[wind_met["_month"].isin(months)]
            if len(season_df) > 0:
                fig = vf.wind_rose(
                    season_df,
                    title=f"Wind Rose — {season.title()}",
                )
                save(fig, wind_out / f"wind_rose_{season}.png")


def main() -> None:
    logger.info("Building grid...")
    grid = build_grid()
    logger.info("Grid: %d cells", len(grid))

    logger.info("Running all pipelines...")
    results = run_all_pipelines(grid)

    logger.info("Generating GIS maps...")
    generate_gis_maps(grid, results)

    total = sum(1 for p in MAP_DIR.rglob("*") if p.is_file())
    logger.info("Done! %d GIS map files in %s", total, MAP_DIR)


if __name__ == "__main__":
    main()
