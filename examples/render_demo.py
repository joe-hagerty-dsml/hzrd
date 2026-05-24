"""Render demo HTML visualizations from real hazard pipelines.

Runs Wind + Drought pipelines on a ~50-cell H3 grid centered in Rhode
Island with 120 days of synthetic met forcing, then writes a series of
self-contained .html files (Plotly + plotly.js loaded from CDN) to
``examples/demo_outputs/``. Open any file in a browser.

Usage::

    .venv/bin/python examples/render_demo.py [--n-cells 50] [--n-days 120]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import h3
import numpy as np
import pandas as pd

from hazard_platform.hazards.drought.pipeline import DroughtHazardPipeline
from hazard_platform.hazards.wind.pipeline import WindHazardPipeline
from hazard_platform.viz import interactive as viz


def build_h3_grid(n_cells: int, *, center_lat: float = 41.65, center_lon: float = -71.50) -> pd.DataFrame:
    """Build an H3 res-9 grid by k-ring expansion around a center."""
    center = h3.latlng_to_cell(center_lat, center_lon, 9)
    k = 1
    while True:
        cells = list(h3.grid_disk(center, k))
        if len(cells) >= n_cells:
            cells = cells[:n_cells]
            break
        k += 1
    lats, lons = zip(*[h3.cell_to_latlng(c) for c in cells])
    return pd.DataFrame(
        {
            "h3_index_res9": cells,
            "grid_cell_id": [f"g4k_{i}" for i in range(len(cells))],
            "h3_res7": [h3.cell_to_parent(c, 7) for c in cells],
            "h3_res8": [h3.cell_to_parent(c, 8) for c in cells],
            "centroid_lat": list(lats),
            "centroid_lon": list(lons),
        }
    )


def synthesize_met(grid: pd.DataFrame, n_days: int) -> pd.DataFrame:
    """Per-cell daily met records with a seasonal cycle + per-cell offset."""
    rng = np.random.default_rng(42)
    dates = pd.date_range("2025-04-01", periods=n_days, freq="D")
    records = []
    for i, row in grid.iterrows():
        # Per-cell wind exposure: cells further north get a touch more wind
        wind_bias = (row["centroid_lat"] - 41.5) * 6.0
        precip_bias = (row["centroid_lon"] + 71.5) * -5.0  # west wetter
        for d in dates:
            doy = d.timetuple().tm_yday
            seasonal_t = 10.5 + 13 * np.cos(2 * np.pi * (doy - 200) / 365)
            seasonal_p = 0.7 + 0.5 * np.cos(2 * np.pi * (doy - 60) / 365)
            diurnal = rng.uniform(5, 10)
            records.append(
                {
                    "h3_index_res9": row["h3_index_res9"],
                    "date": d.date(),
                    "timestamp": d,
                    "temperature_min_c": round(seasonal_t - diurnal / 2 + rng.normal(0, 2), 1),
                    "temperature_max_c": round(seasonal_t + diurnal / 2 + rng.normal(0, 2), 1),
                    "precipitation_mm": round(
                        max(0, rng.exponential(2.5 * max(0.2, seasonal_p) + precip_bias))
                        if rng.random() < 0.30 else 0.0, 2,
                    ),
                    "relative_humidity_mean_pct": rng.uniform(50, 98),
                    "wind_speed_mps": max(0.5, rng.normal(7 + wind_bias, 2.5)),
                    "wind_direction_deg": rng.uniform(0, 360),
                    "gust_speed_mps": max(1.0, rng.normal(11 + wind_bias, 4)),
                    "radiation_wm2": max(20, rng.normal(190, 70)),
                    "vpd_kpa": max(0, rng.normal(1.4, 0.7)),
                }
            )
    return pd.DataFrame(records)


def wind_support(grid: pd.DataFrame) -> pd.DataFrame:
    s = grid.copy()
    s["elevation_m"] = np.linspace(20.0, 95.0, len(s))
    s["slope_deg"] = np.linspace(0.5, 4.5, len(s))
    s["z0_m"] = 0.5
    s["roughness_class"] = "rough"
    # Cells further east are closer to coast
    s["distance_to_coast_km"] = 30.0 - (s["centroid_lon"] + 71.5) * 40.0
    s["distance_to_coast_km"] = s["distance_to_coast_km"].clip(lower=1.0)
    s["marine_exposure"] = (30.0 / s["distance_to_coast_km"]).clip(upper=1.0)
    s["gust_factor"] = 1.7
    return s


def drought_support(grid: pd.DataFrame) -> pd.DataFrame:
    s = grid.copy()
    # Vary clay fraction so shrink-swell exposure differs across cells
    s["clay_fraction"] = np.linspace(0.08, 0.45, len(s))
    s["ra_mj_m2_day"] = 25.0
    return s


def render_outputs(out_dir: Path, wind_df: pd.DataFrame, drought_df: pd.DataFrame) -> list[Path]:
    """Render the demo figures to standalone .html files. Returns paths."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []

    # --- WIND ---------------------------------------------------------------
    fig = viz.choropleth(
        wind_df,
        value_col="hazard_index",
        aggregate="mean",
        title="Wind hazard (mean over 120 days) — H3 res-9 around Providence, RI",
        color_scale="Viridis",
    )
    p = out_dir / "wind_choropleth_mean.html"
    fig.write_html(p, include_plotlyjs="cdn")
    paths.append(p)

    fig = viz.choropleth(
        wind_df,
        value_col="hazard_index",
        animate=True,
        title="Wind hazard — time-slider animation",
    )
    p = out_dir / "wind_choropleth_animated.html"
    fig.write_html(p, include_plotlyjs="cdn")
    paths.append(p)

    fig = viz.time_series(
        wind_df,
        value_cols=["hazard_index"],
        confidence_col="confidence_score" if "confidence_score" in wind_df.columns else None,
        title="Wind hazard index — all cells (mean) ± uncertainty",
    )
    p = out_dir / "wind_time_series.html"
    fig.write_html(p, include_plotlyjs="cdn")
    paths.append(p)

    fig = viz.distribution(
        wind_df,
        value_col="hazard_index",
        kind="hist",
        title="Wind hazard distribution",
    )
    p = out_dir / "wind_distribution.html"
    fig.write_html(p, include_plotlyjs="cdn")
    paths.append(p)

    # Dashboard: pick the cell with the highest mean hazard
    top_cell = (
        wind_df.groupby("h3_index_res9")["hazard_index"].mean().idxmax()
    )
    fig = viz.hazard_dashboard(
        wind_df,
        value_col="hazard_index",
        cell=top_cell,
        title=f"Wind hazard dashboard — focus on cell {top_cell}",
    )
    p = out_dir / "wind_dashboard.html"
    fig.write_html(p, include_plotlyjs="cdn")
    paths.append(p)

    # --- DROUGHT ------------------------------------------------------------
    fig = viz.choropleth(
        drought_df,
        value_col="drought_hazard_index",
        aggregate="mean",
        title="Drought hazard (mean over 120 days)",
        color_scale="YlOrBr",
    )
    p = out_dir / "drought_choropleth_mean.html"
    fig.write_html(p, include_plotlyjs="cdn")
    paths.append(p)

    fig = viz.time_series(
        drought_df,
        value_cols=["cwd_30d", "cwd_90d", "spei_90d"],
        title="Drought metrics over time (all-cell mean)",
    )
    p = out_dir / "drought_time_series.html"
    fig.write_html(p, include_plotlyjs="cdn")
    paths.append(p)

    fig = viz.hazard_dashboard(
        drought_df,
        value_col="drought_hazard_index",
        title="Drought hazard dashboard",
    )
    p = out_dir / "drought_dashboard.html"
    fig.write_html(p, include_plotlyjs="cdn")
    paths.append(p)

    # --- MULTI-HAZARD COMPARE ----------------------------------------------
    fig = viz.multi_hazard_compare(
        {"wind": wind_df, "drought": drought_df},
        value_col_by_hazard={"wind": "hazard_index", "drought": "drought_hazard_index"},
        title="Wind vs Drought — daily mean across all cells",
    )
    p = out_dir / "multi_hazard_compare.html"
    fig.write_html(p, include_plotlyjs="cdn")
    paths.append(p)

    return paths


def build_index(out_dir: Path, paths: list[Path]) -> Path:
    """Write a small index.html that links to each demo file."""
    items = "\n".join(
        f'<li><a href="{p.name}">{p.stem.replace("_", " ").title()}</a></li>'
        for p in paths
    )
    index_html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>hazard-platform demo outputs</title>
<style>
body {{ font-family: -apple-system, system-ui, sans-serif; max-width: 720px;
       margin: 3em auto; padding: 0 1em; color: #222; }}
h1 {{ border-bottom: 2px solid #444; padding-bottom: .25em; }}
li {{ margin: .35em 0; font-size: 1.05em; }}
a {{ color: #2b5797; text-decoration: none; }}
a:hover {{ text-decoration: underline; }}
.note {{ color: #666; font-size: .9em; margin-top: 1em; }}
</style>
</head><body>
<h1>hazard-platform demo outputs</h1>
<p>Generated by <code>examples/render_demo.py</code>. Each file is a
self-contained Plotly figure (plotly.js loaded from CDN).</p>
<ul>{items}</ul>
<p class="note">Grid is H3 res-9, ~50 cells around Providence, RI, with
120 days of synthetic met forcing. Pipelines: WindHazardPipeline,
DroughtHazardPipeline. Confidence scores come from
foundation.uncertainty.</p>
</body></html>
"""
    p = out_dir / "index.html"
    p.write_text(index_html)
    return p


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-cells", type=int, default=50)
    ap.add_argument("--n-days", type=int, default=120)
    ap.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).parent / "demo_outputs",
    )
    args = ap.parse_args(argv)

    print(f"Building H3 grid ({args.n_cells} cells)...")
    grid = build_h3_grid(args.n_cells)
    print(f"  -> {len(grid)} cells, lat {grid['centroid_lat'].min():.3f}..{grid['centroid_lat'].max():.3f}")

    print(f"Synthesizing {args.n_days} days of met...")
    met = synthesize_met(grid, args.n_days)
    print(f"  -> {len(met)} rows")

    print("Running Wind pipeline...")
    wind_df = WindHazardPipeline().run(met, wind_support(grid))
    print(f"  -> wind gold: {len(wind_df)} rows, {len(wind_df.columns)} cols")

    print("Running Drought pipeline...")
    drought_df = DroughtHazardPipeline().run(met, drought_support(grid))
    print(f"  -> drought gold: {len(drought_df)} rows, {len(drought_df.columns)} cols")

    print(f"Rendering visualizations to {args.output_dir}...")
    paths = render_outputs(args.output_dir, wind_df, drought_df)
    index = build_index(args.output_dir, paths)
    print(f"  -> wrote {len(paths)} figures + index")
    print()
    print(f"Open: file://{index.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
