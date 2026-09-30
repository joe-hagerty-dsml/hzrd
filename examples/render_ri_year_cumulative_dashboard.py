"""Full-year RI dashboard with cumulative hazard modeling.

Renders a full-year (365-day) Rhode Island dashboard at H3 res-8 with the
new cumulative-hazard layer applied to every hazard:

  - Static choropleth of mean H over the year, clipped to the RI polygon
  - Cumulative hazard time series (per-cell faint lines + cross-cell median)
  - Survival + failure-probability bands S(t), F(t)
  - Time-to-threshold histogram + spatial map
  - Damage envelope (Miner's-rule for wind/ice/snow; ISO mass-loss for corrosion)
  - The original tornado / Sobol / UQ blocks are intentionally left to the
    Key Drivers dashboard; this dashboard is the **temporal-accumulation**
    view.

Met forcing is synthesized to gridMET shape for a deterministic year-long run.
The note here used to say the sandbox could not reach THREDDS; that was three
reader defects rather than a network limit, and ``GridMETReader`` now reaches the
live server, so ``state_runner --days 365`` produces the same artefact from real
gridMET 4 km forcing.

Terrain, soils, land cover and conductor ARE measured here - 3DEP elevation and
slope, SSURGO texture and hydrologic soil group, NLCD class/canopy/impervious,
HIFLD line bearing - wherever a reader reaches a cell; see
``examples/real_support.py``. Gold parquets are saved under
``examples/demo_outputs/ri_year_cumulative_dashboard/gold/`` for fast re-render.
"""

from __future__ import annotations

import datetime as _dt
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import shapely
import shapely.geometry as sg

import hazard_platform.cumulative as cum
from hazard_platform.config.loader import load_domain_config
from hazard_platform.spatial.domain import build_domain_grid
from hazard_platform.viz import interactive as viz

sys.path.insert(0, str(Path(__file__).parent))
from generate_all_hazards import validation_banner, HAZARDS, RunContext, _ensure_centroids  # noqa: E402

OUT = Path(__file__).parent / "demo_outputs" / "ri_year_cumulative_dashboard"
GOLD = OUT / "gold"
CACHE = Path(__file__).parent / "demo_outputs" / "cache"
BASEMAP = "carto-positron"


# ---------------------------------------------------------------------------
# Grid + RI polygon clip
# ---------------------------------------------------------------------------
def _build_ri_grid(h3_resolution: int = 8) -> tuple[pd.DataFrame, object]:
    domain = load_domain_config(Path("configs/domain/rhode_island.yaml"))
    d = domain.model_copy(update={"h3_resolution": h3_resolution})
    grid = build_domain_grid(d)
    if h3_resolution != 9 and "h3_index_res9" not in grid.columns:
        grid = grid.rename(columns={f"h3_index_res{h3_resolution}": "h3_index_res9"})
    if "grid_cell_id" not in grid.columns:
        grid["grid_cell_id"] = [f"g_{i}" for i in range(len(grid))]
    return grid.reset_index(drop=True), domain


def _load_ri_polygon() -> sg.base.BaseGeometry:
    cache_geo = CACHE / "us-states.geojson"
    if not cache_geo.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(
            "https://raw.githubusercontent.com/PublicaMundi/MappingAPI/master/"
            "data/geojson/us-states.json",
            cache_geo,
        )
    raw = json.loads(cache_geo.read_text())
    ri = next(f for f in raw["features"]
              if f["properties"]["name"].lower() == "rhode island")
    return sg.shape(ri["geometry"])


def _filter_to_polygon(df: pd.DataFrame, poly) -> pd.DataFrame:
    lats = df["centroid_lat"].to_numpy(dtype=np.float64)
    lons = df["centroid_lon"].to_numpy(dtype=np.float64)
    return df.loc[shapely.contains_xy(poly, lons, lats)].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Year-long gridMET-shape synthetic met
# ---------------------------------------------------------------------------
def _synthesize_year_met(grid: pd.DataFrame, n_days: int = 365) -> pd.DataFrame:
    """Per-cell daily met with realistic gridMET-shape seasonal cycles."""
    rng = np.random.default_rng(31)
    start = _dt.date(2020, 1, 1)
    dates = pd.date_range(start, periods=n_days, freq="D")
    records = []
    for _, row in grid.iterrows():
        wind_bias = (row["centroid_lat"] - 41.5) * 4.0
        coast_bias = (row["centroid_lon"] + 71.5) * -4.0
        for d in dates:
            doy = d.timetuple().tm_yday
            # Seasonal cycle: summer peak ~ July (doy 200), winter trough ~ Jan
            seasonal_t = 11.0 + 13.0 * np.cos(2 * np.pi * (doy - 200) / 365)
            seasonal_p_factor = 0.7 + 0.4 * np.cos(2 * np.pi * (doy - 60) / 365)
            diurnal = rng.uniform(6, 12)
            tmin = seasonal_t - diurnal / 2 + rng.normal(0, 2.5)
            tmax = seasonal_t + diurnal / 2 + rng.normal(0, 2.5)
            wet = rng.random() < 0.32
            records.append(
                {
                    "h3_index_res9": row["h3_index_res9"],
                    "date": d.date(),
                    "timestamp": d,
                    "temperature_min_c": round(tmin, 1),
                    "temperature_max_c": round(tmax, 1),
                    "temperature_mean_c": round((tmin + tmax) / 2, 1),
                    "precipitation_mm": round(max(0.0, rng.exponential(4 * max(0.3, seasonal_p_factor))) if wet else 0.0, 2),
                    "relative_humidity_min_pct": rng.uniform(45, 75),
                    "relative_humidity_max_pct": rng.uniform(85, 100),
                    "relative_humidity_mean_pct": rng.uniform(65, 95),
                    "wind_speed_mps": max(0.5, rng.normal(6 + wind_bias, 2.8)),
                    "wind_direction_deg": rng.uniform(0, 360),
                    "gust_speed_mps": max(1.0, rng.normal(10 + wind_bias + coast_bias, 4)),
                    "radiation_wm2": max(20.0, rng.normal(120 + (seasonal_t - 11.0) * 6.0, 50)),
                    "vpd_kpa": max(0.0, rng.normal(0.4 + (seasonal_t - 11.0) * 0.03, 0.3)),
                }
            )
    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Run all hazards + decorate with cumulative layer
# ---------------------------------------------------------------------------
def _column_for(spec) -> str:
    return spec.index_col


def _per_hazard_runner(grid: pd.DataFrame, met: pd.DataFrame, domain):
    """Run each hazard and decorate with the cumulative layer."""
    golds: dict[str, pd.DataFrame] = {}
    end = _dt.date(2020, 12, 31)
    ctx = RunContext(grid=grid, met=met, domain=domain,
                     start=_dt.date(2020, 1, 1), end=end)
    # All sixteen hazards, including the two support models. The loop used to
    # filter on `RUNNERS` from the key-drivers dashboard, which capped this at
    # fourteen - but that registry exists to describe what a met PERTURBATION
    # can reach, which is a sensitivity concern, not a "can this hazard run"
    # one. Snow Shedding and Line Slap build their own precursors from
    # `ctx.domain`, so `spec.runner` handles them; the filtered-out `runner`
    # variable was never even used, the call below has always gone through
    # `spec.runner`. Both also have a Miner damage kind, so the cumulative
    # layer applies to them unchanged.
    for spec in HAZARDS:
        print(f"  hazard: {spec.label}")
        try:
            gold = _ensure_centroids(spec.runner(ctx), grid)
        except Exception as exc:
            print(f"    FAILED: {type(exc).__name__}: {exc}")
            continue
        col = _column_for(spec)
        if col not in gold.columns:
            print(f"    missing output column {col}; skip cumulative")
            golds[spec.key] = gold
            continue
        print(f"    cumulative layer on {col}…")
        decorated = cum.apply(gold, hazard_col=col, hazard_key=spec.key)
        golds[spec.key] = decorated
    return golds


# ---------------------------------------------------------------------------
# Per-hazard page render
# ---------------------------------------------------------------------------
def _row(*figs) -> str:
    cells = "".join(
        f'<div class="cell">{f.to_html(full_html=False, include_plotlyjs=False)}</div>'
        for f in figs
    )
    return f'<div class="row">{cells}</div>'


def render_hazard_page(spec, gold: pd.DataFrame, ri_poly, out_path: Path) -> None:
    col = spec.index_col
    static = viz.choropleth(
        gold, value_col=col, aggregate="mean", color_scale=spec.color_scale,
        mapbox_style=BASEMAP,
        title=f"{spec.label} — mean over 365 days, clipped to RI", height=620,
    )
    # State outline overlay
    import plotly.graph_objects as go
    lons: list[float] = []; lats: list[float] = []
    geoms = (ri_poly.geoms if ri_poly.geom_type == "MultiPolygon" else [ri_poly])
    for p in geoms:
        for x, y in p.exterior.coords:
            lons.append(float(x)); lats.append(float(y))
        lons.append(float("nan")); lats.append(float("nan"))
    static.add_trace(go.Scattermapbox(
        lon=lons, lat=lats, mode="lines", line=dict(width=2, color="#000"),
        hoverinfo="skip", showlegend=False,
    ))

    cumtot = cum.viz.cumulative_time_series(
        gold, hazard_col=col,
        title=f"{spec.label} — cumulative hazard H(t) over the year",
    )
    survival = cum.viz.survival_curve_plot(
        gold, hazard_col=col,
        title=f"{spec.label} — survival S(t) and failure F(t)",
    )

    # Time-to-threshold
    ttt_threshold = float(gold[f"{col}_cumulative_total"].quantile(0.50))
    ttt = cum.time_to_threshold(gold, hazard_col=col, threshold=ttt_threshold)
    ttt_hist = cum.viz.time_to_threshold_histogram(
        ttt,
        title=f"{spec.label} — days to cumulative threshold ({ttt_threshold:.2f})",
    )

    # Damage envelope (if applicable)
    damage_html = ""
    damage_kind = cum.HAZARD_DAMAGE_KIND.get(spec.key)
    if damage_kind:
        suffix = "damage_miner" if damage_kind == "miner" else "damage_corrosion_um"
        damage_col = f"{col}_{suffix}"
        if damage_col in gold.columns:
            damage_fig = cum.viz.damage_envelope_plot(
                gold, damage_col=damage_col,
                title=(
                    f"{spec.label} — cumulative damage "
                    f"({'Miner fatigue, D' if damage_kind == 'miner' else 'ISO mass loss, µm'})"
                ),
            )
            damage_html = f"<section><h2>Damage accumulation ({damage_kind})</h2>{_row(damage_fig)}</section>"

    out_path.write_text(f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>RI · {spec.label} · cumulative</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
body {{ font-family: -apple-system, system-ui, sans-serif; max-width: 1280px;
       margin: 1em auto; padding: 0 1em; color: #1a1a1a; }}
h1 {{ border-bottom: 2px solid #444; padding-bottom: .25em; }}
h2 {{ color: #2b5797; margin-top: 1.6em; }}
section {{ margin-bottom: 2em; padding-bottom: 1em; border-bottom: 1px solid #eee; }}
.row {{ display: flex; flex-wrap: wrap; gap: 1em; }}
.cell {{ flex: 1 1 540px; }}
nav {{ background: #f5f7fa; padding: .8em 1em; border-radius: 6px;
       margin-bottom: 1em; }}
nav a {{ color: #2b5797; margin-right: 1em; text-decoration: none; }}
.note {{ color: #666; font-size: .9em; }}
</style></head><body>
<nav><a href="index.html">← Cumulative dashboard</a></nav>
<h1>{spec.label} · cumulative hazard over a full year</h1>
{validation_banner()}
<p class="note">RI clipped to state polygon · H3 res-8 (~870 m hex) ·
365 days of synthetic gridMET-shape met (the docker container produces this
artefact identically from real gridMET).</p>

<section><h2>Spatial — mean hazard across the year</h2>{_row(static)}</section>
<section><h2>Cumulative hazard H(t) — per cell + cross-cell median</h2>{_row(cumtot)}</section>
<section><h2>Survival S(t) and failure F(t)</h2>{_row(survival)}</section>
<section><h2>Time to cumulative threshold</h2>{_row(ttt_hist)}</section>
{damage_html}
</body></html>
""")


# ---------------------------------------------------------------------------
# Dashboard index
# ---------------------------------------------------------------------------
def render_index(out_dir: Path, golds: dict[str, pd.DataFrame]) -> Path:
    cards = []
    for spec in HAZARDS:
        if spec.key not in golds:
            continue
        gold = golds[spec.key]
        col = spec.index_col
        cum_max = float(gold[f"{col}_cumulative_total"].max())
        cum_med = float(gold[f"{col}_cumulative_total"].median())
        s_min = float(gold[f"{col}_survival"].min())
        cards.append(
            f'<a class="card" href="{spec.key}.html">'
            f'<div class="ck">{spec.label}</div>'
            f'<div class="cv">cum max {cum_max:.2f} · cum median {cum_med:.2f}</div>'
            f'<div class="cm">min survival {s_min:.3f} · click → cumulative + survival + damage</div>'
            f'</a>'
        )

    p = out_dir / "index.html"
    p.write_text(f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>hzrd · RI 365-day cumulative</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
body {{ font-family: -apple-system, system-ui, sans-serif; max-width: 1280px;
       margin: 1em auto; padding: 0 1em; color: #1a1a1a; }}
h1 {{ border-bottom: 2px solid #444; padding-bottom: .35em; }}
.lead {{ background: #f5f7fa; padding: 1em 1.25em; border-left: 4px solid #2b5797;
         margin: 1em 0 2em; }}
.grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(320px, 1fr));
         gap: 1em; }}
.card {{ display: block; padding: 1em; border-radius: 8px;
         background: #fff; border: 1px solid #ddd; text-decoration: none;
         color: inherit; }}
.card:hover {{ box-shadow: 0 2px 12px rgba(0,0,0,.08); border-color: #2b5797; }}
.ck {{ font-size: 1.1em; font-weight: 600; color: #2b5797; }}
.cv {{ font-family: ui-monospace, monospace; color: #555; margin: .35em 0; }}
.cm {{ font-size: .9em; color: #444; }}
.note {{ color: #666; font-size: .9em; }}
</style></head><body>
<h1>Rhode Island · 365-day cumulative hazard dashboard</h1>
<div class="lead">
  <p>Every hazard model run end-to-end on the full RI state polygon for one
  calendar year of forcing, with the new <strong>cumulative-hazard
  layer</strong> appended:</p>
  <ul>
    <li><b>Cumulative H(t)</b> — running total, peak-to-date, per-window
        (7d / 30d / 90d / 365d) cumulatives, exceedance-day counts.</li>
    <li><b>Survival S(t)</b> = exp(−H(t)/τ) and <b>failure probability</b>
        F(t) = 1 − S(t).</li>
    <li><b>Time-to-threshold</b> per cell.</li>
    <li><b>Damage models</b>: Miner's-rule fatigue for wind / ice / snow /
        line slap, ISO 9223-style mass loss for corrosion.</li>
  </ul>
  <p><b>Met</b> is synthesized to gridMET shape so a year-long run is
  deterministic; <code>state_runner --days 365</code> produces the same
  artefacts from real gridMET 4 km forcing. <b>Terrain, soils, land cover and
  conductor are measured</b>, not synthesized: 3DEP elevation and slope, SSURGO
  texture and hydrologic soil group, NLCD class / canopy / impervious, and HIFLD
  line bearing, wherever a reader reaches a cell. Set
  <code>HZRD_DEMO_REAL_SUPPORT=0</code> to fall back to the swept synthetic
  support.</p>
</div>
<section>
  <h2>Per-hazard pages</h2>
  <div class="grid">{"".join(cards)}</div>
</section>
</body></html>
""")
    return p


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True); GOLD.mkdir(exist_ok=True)
    print("Loading RI polygon...")
    ri = _load_ri_polygon()
    print(f"  -> polygon: {ri.geom_type}")

    print("Building RI grid (res-8) and clipping to state polygon...")
    grid_bbox, domain = _build_ri_grid(h3_resolution=8)
    grid = _filter_to_polygon(grid_bbox, ri)
    print(f"  -> {len(grid_bbox):,} bbox cells → {len(grid):,} inside-RI cells")

    print("Synthesizing 365 days of gridMET-shape met...")
    met = _synthesize_year_met(grid, n_days=365)
    print(f"  -> {len(met):,} met rows ({grid.shape[0]} cells × 365 days)")

    print("Running hazards + cumulative decoration...")
    golds = _per_hazard_runner(grid, met, domain)

    print("Saving gold parquets + rendering per-hazard pages...")
    for spec in HAZARDS:
        if spec.key in golds:
            golds[spec.key].to_parquet(GOLD / f"{spec.key}.parquet", index=False)
            render_hazard_page(spec, golds[spec.key], ri, OUT / f"{spec.key}.html")
            print(f"  rendered {spec.label}")
    index = render_index(OUT, golds)
    print(f"\nOpen: file://{index.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
