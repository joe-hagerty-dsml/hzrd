"""Re-render the RI dashboard CLIPPED to the actual state polygon.

Reuses the gold parquets from ``render_ri_full_dashboard.py`` (no recompute),
fetches Rhode Island's polygon (Census GENZ, via a public GeoJSON mirror) once
into a local cache, filters each gold table to only the cells whose centroid
falls inside RI, re-renders the dashboard with the state outline overlaid on
every map.

Carto-Positron basemap (Web Mercator, EPSG:3857 tiles); Plotly takes
GeoJSON in EPSG:4326 and projects on the fly, so passing lat/lon directly is
the correct CRS.
"""

from __future__ import annotations

import json
import sys
import urllib.request
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import shapely.geometry as sg
import shapely.ops
import shapely

from hazard_platform.viz import interactive as viz

# Reuse the runner registry + space-time cube viz.
sys.path.insert(0, str(Path(__file__).parent))
from generate_all_hazards import validation_banner, HAZARDS  # noqa: E402
from render_ri_full_dashboard import space_time_cube  # noqa: E402

SRC = Path(__file__).parent / "demo_outputs" / "ri_full_dashboard"
OUT = Path(__file__).parent / "demo_outputs" / "ri_clipped_dashboard"
CACHE = Path(__file__).parent / "demo_outputs" / "cache"
BASEMAP = "carto-positron"

# Public GeoJSON mirror of US Census state polygons (EPSG:4326 lat/lon).
US_STATES_URL = (
    "https://raw.githubusercontent.com/PublicaMundi/MappingAPI/master/"
    "data/geojson/us-states.json"
)


# ---------------------------------------------------------------------------
# RI polygon: fetch -> cache -> shapely
# ---------------------------------------------------------------------------
def load_ri_polygon() -> tuple[sg.base.BaseGeometry, dict]:
    """Download (once) + parse the RI state polygon.

    Returns ``(shapely_geom, feature_geojson)`` so the geometry can clip
    points and the GeoJSON can be drawn as a basemap layer.
    """
    CACHE.mkdir(parents=True, exist_ok=True)
    cache = CACHE / "us-states.geojson"
    if not cache.exists():
        print(f"Downloading US states GeoJSON to {cache}...")
        urllib.request.urlretrieve(US_STATES_URL, cache)
    raw = json.loads(cache.read_text())
    ri = next(
        f for f in raw["features"]
        if f["properties"]["name"].lower() == "rhode island"
    )
    return sg.shape(ri["geometry"]), ri


def filter_to_polygon(df: pd.DataFrame, poly: sg.base.BaseGeometry) -> pd.DataFrame:
    """Keep only rows whose ``(centroid_lat, centroid_lon)`` lies inside ``poly``."""
    lats = df["centroid_lat"].to_numpy(dtype=np.float64)
    lons = df["centroid_lon"].to_numpy(dtype=np.float64)
    inside = shapely.contains_xy(poly, lons, lats)
    return df.loc[inside].reset_index(drop=True)


# ---------------------------------------------------------------------------
# State-outline layer for the maps
# ---------------------------------------------------------------------------
def outline_lonlat(geom: sg.base.BaseGeometry) -> tuple[list[float], list[float]]:
    """Flatten the (multi)polygon boundary into lon/lat lists (NaN-separated).

    Each polygon ring is appended with a trailing NaN so Plotly draws a break
    between ring boundaries.
    """
    lons: list[float] = []
    lats: list[float] = []

    def _add(ring: Iterable[tuple[float, float]]) -> None:
        for x, y in ring:
            lons.append(float(x))
            lats.append(float(y))
        lons.append(float("nan"))
        lats.append(float("nan"))

    if geom.geom_type == "Polygon":
        _add(geom.exterior.coords)
        for hole in geom.interiors:
            _add(hole.coords)
    else:  # MultiPolygon
        for p in geom.geoms:
            _add(p.exterior.coords)
            for hole in p.interiors:
                _add(hole.coords)
    return lons, lats


def add_state_outline(fig: go.Figure, geom: sg.base.BaseGeometry) -> go.Figure:
    """Overlay the RI state polygon outline on top of a choropleth_mapbox."""
    lons, lats = outline_lonlat(geom)
    fig.add_trace(
        go.Scattermapbox(
            lon=lons, lat=lats, mode="lines",
            line=dict(width=2, color="#000"),
            hoverinfo="skip", showlegend=False,
            name="RI border",
        )
    )
    return fig


# ---------------------------------------------------------------------------
# Per-hazard rendering
# ---------------------------------------------------------------------------
def render_hazard_page(spec, gold: pd.DataFrame, poly, out_path: Path) -> None:
    col = spec.index_col
    conf = "confidence_score" if "confidence_score" in gold.columns else None

    static = viz.choropleth(
        gold, value_col=col, aggregate="mean", color_scale=spec.color_scale,
        mapbox_style=BASEMAP,
        title=f"{spec.label} — mean over 30 days, clipped to Rhode Island",
        height=620,
    )
    add_state_outline(static, poly)

    cube = space_time_cube(
        gold, value_col=col, color_scale=spec.color_scale,
        title=f"{spec.label} space-time cube (lon, lat, day → hazard value)",
    )
    ts = viz.time_series(
        gold, value_cols=[col], confidence_col=conf,
        title=f"{spec.label} — daily mean across cells ± uncertainty",
    )
    dist = viz.distribution(
        gold, value_col=col, kind="hist",
        title=f"{spec.label} distribution across all RI hexes × days",
    )

    sections = []
    for label, fig in [
        ("Mean over 30 days — clipped to RI polygon", static),
        ("Space-time cube (lon, lat, day)", cube),
        ("Time series ± uncertainty", ts),
        ("Distribution", dist),
    ]:
        sections.append(
            f"<section><h2>{label}</h2>"
            f"{fig.to_html(full_html=False, include_plotlyjs=False)}"
            f"</section>"
        )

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
<h1>{spec.label} · Rhode Island (clipped)</h1>
{validation_banner()}
<p class="note">{len(gold):,} cell-day rows after clipping to the RI state polygon.
H3 res-8 (~870 m hex bin). EPSG:4326 lat/lon → Web-Mercator basemap (Carto Positron).</p>
{"".join(sections)}
</body></html>
""")


def render_dashboard_index(
    out_dir: Path, golds: dict[str, pd.DataFrame], poly,
) -> Path:
    compare = viz.multi_hazard_compare(
        {spec.label: golds[spec.key] for spec in HAZARDS if spec.key in golds},
        value_col_by_hazard={spec.label: spec.index_col
                              for spec in HAZARDS if spec.key in golds},
        title="Rhode Island (clipped) — all 16 hazards over 30 winter days",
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
              <div class="cm">choropleth · 3D space-time cube · time series · distribution</div>
            </a>
        """)
    p = out_dir / "index.html"
    n_cells = int(next(iter(golds.values()))["h3_index_res9"].nunique())
    p.write_text(f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>hzrd · Rhode Island clipped dashboard</title>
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
<h1>Rhode Island · clipped to state polygon</h1>
<div class="lead">
  <p>All 16 hazard models run on a hex grid <strong>clipped to the actual RI
  state polygon</strong> (Census GENZ source), H3 res-8 (~870 m hex bin),
  {n_cells:,} cells inside the state. The state border is overlaid as a black
  outline on every map. Geometry is EPSG:4326 lat/lon, basemap (Carto Positron)
  re-projects to Web Mercator on the fly — same convention as OpenStreetMap.</p>
</div>
<section>
  <h2>All-hazards comparison</h2>
  {compare.to_html(full_html=False, include_plotlyjs=False)}
</section>
<section>
  <h2>Per-hazard pages</h2>
  <div class="grid">{"".join(cards)}</div>
</section>
</body></html>
""")
    return p


def main() -> int:
    if not (SRC / "gold").exists():
        print(f"ERROR: gold parquets not found at {SRC}/gold/.")
        print("Run examples/render_ri_full_dashboard.py first.")
        return 1

    print("Loading RI polygon...")
    poly, _ = load_ri_polygon()
    print(f"  -> polygon: {poly.geom_type}, area_deg² {poly.area:.4f}")

    OUT.mkdir(parents=True, exist_ok=True)
    golds: dict[str, pd.DataFrame] = {}
    for spec in HAZARDS:
        src = SRC / "gold" / f"{spec.key}.parquet"
        if not src.exists():
            print(f"  skip {spec.label}: {src} missing")
            continue
        gold = pd.read_parquet(src)
        before = gold["h3_index_res9"].nunique()
        gold = filter_to_polygon(gold, poly)
        after = gold["h3_index_res9"].nunique()
        print(f"  {spec.label}: {before:,} -> {after:,} cells "
              f"({len(gold):,} rows after clip)")
        golds[spec.key] = gold

    for spec in HAZARDS:
        if spec.key in golds:
            print(f"rendering {spec.label}...")
            render_hazard_page(spec, golds[spec.key], poly, OUT / f"{spec.key}.html")

    index = render_dashboard_index(OUT, golds, poly)
    print()
    print(f"Open: file://{index.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
