#!/usr/bin/env python3
"""Generate a chain-animation MP4: snow -> shedding -> line slap.

Builds all three models over a shared H3 grid + mock utility network, then
renders a three-panel spatiotemporal animation.

Usage:
    python3 examples/notebooks/snow_chain_animation.py

Output:
    examples/charts/animations/snow_chain_evolution.mp4
"""
from __future__ import annotations

import datetime
import logging
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.animation as animation
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "examples"))

from utility_assets import (
    UtilityDomain,
    attach_h3_index,
    generate_utility_network,
)

from hazard_platform.config.models import (
    BoundingBox,
    CoastMockConfig,
    DomainConfig,
    LandcoverMockConfig,
    MarineMockConfig,
    MockConfig,
    SoilsMockConfig,
    TerrainMockConfig,
)
from hazard_platform.features.dynamic_release_support.config import (
    DynamicReleaseSupportConfig,
)
from hazard_platform.features.dynamic_release_support.dynamic_release_support_builder import (  # noqa: E501
    DynamicReleaseSupportPipeline,
)
from hazard_platform.features.line_slap_support.config import LineSlapModelConfig
from hazard_platform.features.line_slap_support.line_slap_pipeline import (
    LineSlapSupportPipeline,
)
from hazard_platform.features.snow_shedding.config import SnowSheddingModelConfig
from hazard_platform.features.snow_shedding.shedding_pipeline import (
    SnowSheddingSupportPipeline,
)
from hazard_platform.features.snow_shedding_support.config import (
    SheddingSupportConfig,
)
from hazard_platform.features.snow_shedding_support.shedding_support_builder import (
    SheddingSupportPipeline,
)
from hazard_platform.hazards.snow.config import SnowHazardModelConfig
from hazard_platform.hazards.snow.pipeline import SnowHazardPipeline

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
log = logging.getLogger("snow_chain_animation")


# ───────────────────────────────────────────────────────────────────────────
# Build network + grid
# ───────────────────────────────────────────────────────────────────────────

def build_network_and_grid(max_cells: int = 24):
    log.info("Building utility network")
    net = generate_utility_network(
        UtilityDomain(n_substations=4, feeders_per_sub=3, poles_per_feeder=18),
    )
    poles = attach_h3_index(net["poles"])
    spans = attach_h3_index(
        net["conductors"], lat_col="midpoint_lat", lon_col="midpoint_lon",
    )
    centroids = (
        poles.groupby("h3_index_res9")
        .agg({"latitude": "mean", "longitude": "mean"})
        .reset_index()
        .rename(columns={"latitude": "centroid_lat", "longitude": "centroid_lon"})
    )
    grid = centroids.head(max_cells).copy()
    grid["grid_cell_id"] = [f"g_{i}" for i in range(len(grid))]
    grid["h3_res7"] = "p"
    grid["h3_res8"] = "m"
    log.info("grid cells: %d | poles: %d | spans: %d", len(grid), len(poles), len(spans))
    return net, poles, spans, grid


def build_winter_met(grid: pd.DataFrame, start: datetime.date, n_days: int = 45):
    rng = np.random.default_rng(7)
    dates = pd.date_range(start, periods=n_days, freq="D")
    rows = []
    for cell in grid["h3_index_res9"]:
        cell_bias = rng.normal(0, 0.8)
        for i, d in enumerate(dates):
            t_mean = -1.0 + cell_bias + rng.normal(0, 1.2)
            t_mean += -3.5 * np.exp(-((i - 12) ** 2) / 18)   # cold snap early
            t_mean += 2.5 * np.exp(-((i - 32) ** 2) / 22)    # thaw bump later
            t_min = t_mean - rng.uniform(2.0, 4.5)
            t_max = t_mean + rng.uniform(2.0, 4.5)
            precip = max(0.0, rng.gamma(1.2, 2.0) - 0.5)
            if 8 < i < 18 or 25 < i < 30:
                precip += rng.gamma(2.0, 6.0)
            rh = float(np.clip(rng.normal(82, 8), 30, 100))
            w = float(np.clip(rng.gamma(2.0, 2.5), 0.5, 18.0))
            rows.append({
                "h3_index_res9": cell,
                "date": d.date(),
                "temperature_min_c": round(float(t_min), 2),
                "temperature_max_c": round(float(t_max), 2),
                "precipitation_mm": round(float(precip), 2),
                "relative_humidity_mean_pct": round(rh, 1),
                "wind_speed_mps": round(w, 2),
            })
    return pd.DataFrame(rows), dates


# ───────────────────────────────────────────────────────────────────────────
# Run chain
# ───────────────────────────────────────────────────────────────────────────

def run_chain(grid: pd.DataFrame, start: datetime.date, n_days: int):
    log.info("Running snow hazard pipeline")
    met, _ = build_winter_met(grid, start, n_days=n_days)
    snow = SnowHazardPipeline(SnowHazardModelConfig()).run(met, grid)

    domain_cfg = DomainConfig(
        name="rhode_island", state_fips="44",
        bounding_box=BoundingBox(min_lon=-71.9, max_lon=-71.1,
                                 min_lat=41.1, max_lat=42.0),
        mock=MockConfig(
            seed=42,
            terrain=TerrainMockConfig(elevation_range_m=(0, 250), mean_elevation_m=60),
            soils=SoilsMockConfig(dominant_textures=["loam"],
                                  drainage_classes=["well_drained"]),
            landcover=LandcoverMockConfig(nlcd_classes=[11, 21, 41]),
            coast=CoastMockConfig(max_distance_km=60),
            marine=MarineMockConfig(wave_height_range_m=(0, 3),
                                    surge_height_range_m=(0, 2)),
        ),
    )
    end = start + datetime.timedelta(days=n_days - 1)

    log.info("Running 5E precursors for shedding")
    shedding_precursors = SheddingSupportPipeline(
        domain_cfg, SheddingSupportConfig(),
    ).run(grid, start, end)

    log.info("Running 5F shedding support")
    shed = SnowSheddingSupportPipeline(SnowSheddingModelConfig()).run(
        shedding_precursors, grid,
    )

    log.info("Running 5G dynamic-release precursors")
    dr_pre = DynamicReleaseSupportPipeline(
        domain_cfg, DynamicReleaseSupportConfig(),
    ).run(
        grid, start, end,
        snow_hazard=snow,
        shedding_support=shed,
        shedding_precursors=shedding_precursors,
    )

    log.info("Running 5H line-slap support")
    ls = LineSlapSupportPipeline(LineSlapModelConfig()).run(dr_pre, grid)

    return snow, shed, ls


# ───────────────────────────────────────────────────────────────────────────
# Animation
# ───────────────────────────────────────────────────────────────────────────

def build_animation(
    grid: pd.DataFrame,
    spans: pd.DataFrame,
    snow: pd.DataFrame,
    shed: pd.DataFrame,
    ls: pd.DataFrame,
    out_path: Path,
) -> None:
    for df in (snow, shed, ls):
        df["date_dt"] = pd.to_datetime(df["date"])

    common_dates = sorted(
        set(snow["date_dt"].unique())
        & set(shed["date_dt"].unique())
        & set(ls["date_dt"].unique()),
    )
    # Take every 2nd date, up to 20 frames max
    frames = common_dates[::2][:20]
    log.info("animation frames: %d (from %s to %s)", len(frames), frames[0], frames[-1])

    # Build per-frame lookup tables keyed by (date, h3) -> value
    def pivot(df: pd.DataFrame, col: str) -> dict:
        return {
            (pd.Timestamp(row.date_dt).normalize(), row.h3_index_res9): row[col]
            for row in df.itertuples(index=False)
        }

    snow_map = pivot(snow, "snow_hazard_index")
    shed_map = pivot(shed, "snow_shedding_support_index")
    ls_map = pivot(ls, "line_slap_support_index")

    cell_coords = grid.set_index("h3_index_res9")[["centroid_lat", "centroid_lon"]]

    # Global colour ranges
    snow_vmax = max(1e-3, float(snow["snow_hazard_index"].max()))
    shed_vmax = max(1e-3, float(shed["snow_shedding_support_index"].max()))
    ls_vmax = max(1e-3, float(ls["line_slap_support_index"].max()))

    # Span segments for overlay — clip spans to the grid-cell footprint
    seg_segs = list(zip(
        zip(spans["lon_from"], spans["lat_from"]),
        zip(spans["lon_to"], spans["lat_to"]),
    ))

    lon_min, lon_max = grid["centroid_lon"].min() - 0.01, grid["centroid_lon"].max() + 0.01
    lat_min, lat_max = grid["centroid_lat"].min() - 0.01, grid["centroid_lat"].max() + 0.01

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    panels = [
        {"ax": axes[0], "map": snow_map, "vmax": snow_vmax, "cmap": plt.cm.Blues,
         "title": "Snow hazard H_snow"},
        {"ax": axes[1], "map": shed_map, "vmax": shed_vmax, "cmap": plt.cm.YlOrBr,
         "title": "Snow shedding support H_shed"},
        {"ax": axes[2], "map": ls_map,  "vmax": ls_vmax,  "cmap": plt.cm.plasma,
         "title": "Line slap support H_LS"},
    ]

    # Add fixed colour bars once
    for p in panels:
        sm = plt.cm.ScalarMappable(
            norm=plt.Normalize(vmin=0, vmax=p["vmax"]), cmap=p["cmap"],
        )
        plt.colorbar(sm, ax=p["ax"], shrink=0.85, pad=0.02)

    def animate(i: int):
        d = pd.Timestamp(frames[i]).normalize()
        for p in panels:
            ax = p["ax"]
            ax.clear()
            cells = cell_coords.index.tolist()
            vals = np.array([p["map"].get((d, c), np.nan) for c in cells])
            lats = cell_coords["centroid_lat"].values
            lons = cell_coords["centroid_lon"].values

            # Grid-cell scatter coloured by index
            mask = ~np.isnan(vals)
            ax.scatter(
                lons[mask], lats[mask], c=vals[mask],
                cmap=p["cmap"], vmin=0, vmax=p["vmax"],
                s=380, marker="h", edgecolor="white", linewidths=0.5, alpha=0.85,
            )

            # Overlay conductor spans
            lc = LineCollection(seg_segs, colors="#333333", linewidths=0.6, alpha=0.55)
            ax.add_collection(lc)

            ax.set_xlim(lon_min, lon_max)
            ax.set_ylim(lat_min, lat_max)
            ax.set_aspect("equal")
            ax.set_title(f"{p['title']}\n{d.date().isoformat()}")
            ax.set_xlabel("lon"); ax.set_ylabel("lat")

        fig.suptitle(
            "Snow → Shedding → Line Slap: spatiotemporal chain evolution",
            fontsize=14, y=1.02,
        )
        return []

    ani = animation.FuncAnimation(
        fig, animate, frames=len(frames), interval=500, blit=False, repeat=False,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    log.info("Saving %s", out_path)
    try:
        ani.save(str(out_path), writer="ffmpeg", dpi=100, fps=2)
        log.info("saved MP4")
    except Exception as exc:
        # ffmpeg may not be installed; fall back to GIF
        log.warning("ffmpeg failed (%s) — falling back to GIF", exc)
        gif = out_path.with_suffix(".gif")
        ani.save(str(gif), writer="pillow", fps=2, dpi=100)
        log.info("saved GIF %s", gif)
    plt.close(fig)


# ───────────────────────────────────────────────────────────────────────────
# Main
# ───────────────────────────────────────────────────────────────────────────

def main() -> None:
    start = datetime.date(2023, 1, 5)
    n_days = 45

    _net, _poles, spans, grid = build_network_and_grid(max_cells=22)
    snow, shed, ls = run_chain(grid, start, n_days)

    out_path = ROOT / "examples" / "charts" / "animations" / "snow_chain_evolution.mp4"
    build_animation(grid, spans, snow, shed, ls, out_path)
    log.info("Done")


if __name__ == "__main__":
    main()
