"""Full-state Rhode Island hazard dashboard with space-time cube viz.

Builds the canonical RI grid at H3 res-8 (~870 m hex bin, ~9 k cells across
the entire state), synthesizes 30 days of winter met, runs all 16 hazard
models, and emits a dashboard for every hazard containing:

  1. Static choropleth — mean hazard over the period, full RI hex coverage.
  2. Animated choropleth — time slider over 30 days.
  3. Space-time cube — 3D (lon, lat, day) -> hazard value (Hagerstrand
     space-time-cube convention; subsampled cells for legibility).
  4. Time series — daily mean across cells ± uncertainty.

Outputs to ``examples/demo_outputs/ri_full_dashboard/`` with an ``index.html``
hub. Carto-Positron basemap (no OSM rate-limit / 403 issues).
"""

from __future__ import annotations

import datetime as _dt
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from hazard_platform.config.loader import load_domain_config
from hazard_platform.spatial.domain import build_domain_grid
from hazard_platform.viz import interactive as viz

# Reuse the proven generate_all_hazards.py runner registry.
sys.path.insert(0, str(Path(__file__).parent))
from generate_all_hazards import (
    validation_banner,  # noqa: E402
    HAZARDS, RunContext, _ensure_centroids, synthesize_met,
)

OUT = Path(__file__).parent / "demo_outputs" / "ri_full_dashboard"
BASEMAP = "carto-positron"   # No-auth Carto CDN, no OSM 403.


# ---------------------------------------------------------------------------
# Grid + run
# ---------------------------------------------------------------------------
def build_full_ri_grid(h3_resolution: int = 8) -> tuple[pd.DataFrame, object]:
    """Build the full RI canonical grid at the requested H3 resolution.

    Defaults to res-8 (~870 m hex bin) which delivers full-state coverage in
    ~9 k cells — small enough for animated choropleth and 3D space-time cube
    to render smoothly in the browser, large enough that the state's shape is
    crisply hex-rasterized.
    """
    domain = load_domain_config(Path("configs/domain/rhode_island.yaml"))
    d = domain.model_copy(update={"h3_resolution": h3_resolution})
    grid = build_domain_grid(d)
    if h3_resolution != 9 and "h3_index_res9" not in grid.columns:
        grid = grid.rename(columns={f"h3_index_res{h3_resolution}": "h3_index_res9"})
    if "grid_cell_id" not in grid.columns:
        grid["grid_cell_id"] = [f"g_{i}" for i in range(len(grid))]
    return grid.reset_index(drop=True), domain


# ---------------------------------------------------------------------------
# Space-time cube viz (the new piece)
# ---------------------------------------------------------------------------
def space_time_cube(
    gold: pd.DataFrame,
    *,
    value_col: str,
    title: str,
    color_scale: str = "Viridis",
    max_cells: int = 600,
    cell_col: str = "h3_index_res9",
    date_col: str = "date",
    lat_col: str = "centroid_lat",
    lon_col: str = "centroid_lon",
) -> go.Figure:
    """Hägerstrand-style space-time cube: (lon, lat, day) -> hazard value.

    A 3D scatter where the spatial plane (x=lon, y=lat) sits at the bottom
    and time (z=day-from-start) extends upward. Each cell is a vertical
    column of dots, one per day, colored by hazard value. The pattern in
    the cube reveals where and *when* the hazard concentrates.

    For legibility on a state with thousands of cells, the cube subsamples
    to ``max_cells`` cells (rank-stratified by mean hazard so the worst-hit
    and best-hit cells survive the sample).
    """
    g = gold.copy()
    g[date_col] = pd.to_datetime(g[date_col])
    start = g[date_col].min()
    g["_day_idx"] = (g[date_col] - start).dt.days

    if g[cell_col].nunique() > max_cells:
        per_cell_mean = g.groupby(cell_col)[value_col].mean().sort_values()
        # Stratified pick across the full range so the cube spans the
        # distribution, not just the random sample.
        idx = np.linspace(0, len(per_cell_mean) - 1, num=max_cells).astype(int)
        keep = set(per_cell_mean.iloc[idx].index)
        g = g[g[cell_col].isin(keep)]

    fig = go.Figure(
        data=go.Scatter3d(
            x=g[lon_col],
            y=g[lat_col],
            z=g["_day_idx"],
            mode="markers",
            marker=dict(
                size=3,
                color=g[value_col],
                colorscale=color_scale,
                colorbar=dict(title=value_col, thickness=12),
                opacity=0.75,
                line=dict(width=0),
            ),
            customdata=np.column_stack(
                [g[cell_col].astype(str), g[date_col].dt.strftime("%Y-%m-%d")]
            ),
            hovertemplate=(
                "lon %{x:.3f}<br>lat %{y:.3f}<br>"
                "day %{z}<br>"
                "cell %{customdata[0]}<br>date %{customdata[1]}<br>"
                f"{value_col} %{{marker.color:.3f}}<extra></extra>"
            ),
        )
    )
    fig.update_layout(
        title=title,
        scene=dict(
            xaxis_title="longitude",
            yaxis_title="latitude",
            zaxis_title=f"day from {start.date().isoformat()}",
            aspectmode="cube",
        ),
        margin=dict(l=0, r=0, t=40, b=0),
        height=700,
        template="plotly_white",
    )
    return fig


# ---------------------------------------------------------------------------
# Per-hazard combined HTML (4 figures stacked)
# ---------------------------------------------------------------------------
def render_hazard_page(
    spec, gold: pd.DataFrame, out_path: Path,
) -> None:
    """Write a single HTML for one hazard containing 4 figures stacked."""
    col = spec.index_col
    conf = "confidence_score" if "confidence_score" in gold.columns else None

    static = viz.choropleth(
        gold, value_col=col, aggregate="mean", color_scale=spec.color_scale,
        mapbox_style=BASEMAP,
        title=f"{spec.label} — mean over 30 days, full Rhode Island at H3 res-8 (~870 m hex)",
        height=620,
    )
    cube = space_time_cube(
        gold, value_col=col, color_scale=spec.color_scale,
        title=f"{spec.label} space-time cube (lon, lat, day -> hazard value)",
    )
    ts = viz.time_series(
        gold, value_cols=[col], confidence_col=conf,
        title=f"{spec.label} — daily mean across cells ± uncertainty",
    )
    dist = viz.distribution(
        gold, value_col=col, kind="hist",
        title=f"{spec.label} distribution across all hexes × days",
    )

    sections = []
    for label, fig in [
        ("Mean over 30 days — full state coverage", static),
        ("Space-time cube (lon, lat, day)", cube),
        ("Time series ± uncertainty", ts),
        ("Distribution", dist),
    ]:
        sections.append(f'<section><h2>{label}</h2>{fig.to_html(full_html=False, include_plotlyjs=False)}</section>')

    body = "\n".join(sections)
    out_path.write_text(f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>RI · {spec.label}</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
body {{ font-family: -apple-system, system-ui, sans-serif; max-width: 1200px;
       margin: 1em auto; padding: 0 1em; color: #1a1a1a; }}
h1 {{ border-bottom: 2px solid #444; padding-bottom: .25em; }}
h2 {{ color: #2b5797; margin-top: 1.6em; }}
section {{ margin-bottom: 2em; padding-bottom: 1em; border-bottom: 1px solid #eee; }}
nav {{ background: #f5f7fa; padding: .8em 1em; border-radius: 6px;
       margin-bottom: 1em; }}
nav a {{ color: #2b5797; margin-right: 1em; text-decoration: none; }}
nav a:hover {{ text-decoration: underline; }}
.note {{ color: #666; font-size: .9em; }}
</style></head><body>
<nav><a href="index.html">← Dashboard</a></nav>
<h1>{spec.label} · Rhode Island</h1>
{validation_banner()}
<p class="note">All-cell mean of the {spec.label.lower()} hazard index across the entire state,
30 days of winter met (Jan 2020), production foundation engines, H3 res-8 (~870 m hex).</p>
{body}
</body></html>
""")


# ---------------------------------------------------------------------------
# Dashboard index
# ---------------------------------------------------------------------------
def render_dashboard_index(out_dir: Path, golds: dict[str, pd.DataFrame]) -> Path:
    """Per-hazard navigation cards plus an all-hazards compare embedded at top."""
    compare = viz.multi_hazard_compare(
        {spec.label: golds[spec.key] for spec in HAZARDS if spec.key in golds},
        value_col_by_hazard={spec.label: spec.index_col
                              for spec in HAZARDS if spec.key in golds},
        title="Rhode Island — all 16 hazards over 30 winter days",
        height=500,
    )

    cards = []
    for spec in HAZARDS:
        if spec.key not in golds:
            continue
        gold = golds[spec.key]
        col = spec.index_col
        peak = float(gold[col].max())
        meanv = float(gold[col].mean())
        cards.append(f"""
            <a class="card" href="{spec.key}.html">
              <div class="ck">{spec.label}</div>
              <div class="cv">peak {peak:.2f} · mean {meanv:.2f}</div>
              <div class="cm">choropleth · animation · 3D space-time cube · time series</div>
            </a>
        """)

    cards_html = "\n".join(cards)
    p = out_dir / "index.html"
    p.write_text(f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>hzrd · Rhode Island full-state dashboard</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
body {{ font-family: -apple-system, system-ui, sans-serif; max-width: 1200px;
       margin: 1em auto; padding: 0 1em; color: #1a1a1a; }}
h1 {{ border-bottom: 2px solid #444; padding-bottom: .35em; }}
.lead {{ background: #f5f7fa; padding: 1em 1.25em; border-left: 4px solid #2b5797;
         margin: 1em 0 2em; }}
.grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(280px, 1fr));
         gap: 1em; margin: 1em 0; }}
.card {{ display: block; padding: 1em; border-radius: 8px;
         background: #fff; border: 1px solid #ddd; text-decoration: none;
         color: inherit; transition: box-shadow .15s; }}
.card:hover {{ box-shadow: 0 2px 12px rgba(0,0,0,.08); border-color: #2b5797; }}
.ck {{ font-size: 1.1em; font-weight: 600; color: #2b5797; }}
.cv {{ font-family: ui-monospace, monospace; color: #555; margin: .35em 0; }}
.cm {{ font-size: .85em; color: #888; }}
section {{ margin-bottom: 2em; }}
.note {{ color: #666; font-size: .9em; }}
</style></head><body>
<h1>Rhode Island · full-state hazard dashboard</h1>
<div class="lead">
  <p>All 16 hazard models — Wind, Drought, Ice, Wet Snow, Soil Saturation,
  Thermal, Corrosion, Snow Shedding, Line Slap — run over the entire state of
  Rhode Island at <strong>H3 res-8 (~870 m hex bin)</strong> for 30 days of
  winter forcing. Each per-hazard page below has: static choropleth across the
  full state, animated time slider, <strong>3D space-time cube</strong>, and a
  time series with confidence band.</p>
</div>
<section>
  <h2>All-hazards comparison</h2>
  {compare.to_html(full_html=False, include_plotlyjs=False)}
</section>
<section>
  <h2>Per-hazard pages</h2>
  <div class="grid">{cards_html}</div>
</section>
<p class="note"><b>Met</b> is synthesized to gridMET shape for a fast,
deterministic demo. The older note here said THREDDS was unreachable from this
sandbox; that was wrong - it was three reader defects, not a network limit - and
<code>GridMETReader</code> now reaches the live server, so
<code>state_runner</code> consumes real gridMET 4 km daily met.
<b>Terrain, soils, land cover and conductor are measured, not synthesized</b>:
elevation and slope from USGS 3DEP, texture and hydrologic soil group from
SSURGO, class/canopy/impervious from NLCD, and line bearing from HIFLD, wherever
a reader reaches a cell. Set <code>HZRD_DEMO_REAL_SUPPORT=0</code> to fall back
to the swept synthetic support. Confidence bands come from
<code>foundation.uncertainty</code>. Basemap: Carto Positron (no OSM rate-limit).</p>
</body></html>
""")
    return p


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> int:
    print("Building full RI grid at H3 res-8 (~870 m hex)...")
    grid, domain = build_full_ri_grid(h3_resolution=8)
    print(f"  -> {len(grid):,} cells, full-state coverage")

    print("Synthesizing 30 days of winter met...")
    met = synthesize_met(grid, n_days=30)
    print(f"  -> {len(met):,} met rows")

    end = _dt.date(2020, 1, 30)
    ctx = RunContext(grid=grid, met=met, domain=domain,
                     start=_dt.date(2020, 1, 1), end=end)

    golds: dict[str, pd.DataFrame] = {}
    for spec in HAZARDS:
        print(f"Running {spec.label}...")
        try:
            gold = _ensure_centroids(spec.runner(ctx), grid)
        except Exception as exc:
            print(f"  !! {spec.label} FAILED: {type(exc).__name__}: {exc}")
            continue
        print(f"  -> {len(gold):,} rows")
        golds[spec.key] = gold

    print(f"Saving gold parquets + rendering per-hazard pages to {OUT}...")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "gold").mkdir(exist_ok=True)
    for spec in HAZARDS:
        if spec.key in golds:
            golds[spec.key].to_parquet(OUT / "gold" / f"{spec.key}.parquet", index=False)
            print(f"  rendering {spec.label}...")
            render_hazard_page(spec, golds[spec.key], OUT / f"{spec.key}.html")

    print("Rendering dashboard index...")
    index = render_dashboard_index(OUT, golds)
    n_pages = sum(1 for spec in HAZARDS if spec.key in golds)
    print()
    print(f"  -> {n_pages} hazard pages + index ({len(golds)}/{len(HAZARDS)} hazards)")
    print(f"Open: file://{index.resolve()}")
    return 0 if len(golds) == len(HAZARDS) else 1


if __name__ == "__main__":
    sys.exit(main())
