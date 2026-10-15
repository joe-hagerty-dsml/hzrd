"""The unified RI demo dashboard — every capability in one place.

Every section opens with a business-user **synthesis panel** written in
the voice of an actuary briefing a non-technical audience: KPI tiles
plus 2 paragraphs of plain-English narrative calling out *where* and
*when* the hazard is concentrating into risk. Below the synthesis is the
deeper technical material (charts, formulas, indices).

Survival-modeling outputs (S(t), F(t), time-to-threshold, Miner-rule and
ISO mass-loss damage envelopes) are intentionally **NOT** surfaced in
this dashboard — those are asset-condition outputs that belong with the
asset-condition modeling stack (out of scope here). The cumulative
layer's *exposure-tracking* outputs (running totals, per-window
cumulatives, exceedance counts, peak-to-date, monthly accumulation,
cell-level concentration) are surfaced.

This is the canonical demo going forward. Any new capability added to
the platform must land a section here so the demo stays current.
"""

from __future__ import annotations

import calendar
import json
import os
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import shapely
import shapely.geometry as sg

import hazard_platform.cumulative as cum
from hazard_platform.sensitivity import (
    ALL_MANIFESTS,
    ANALYTICAL_MODELS,
    KeyDriverAnalysis,
    KeyDriverConfig,
    SobolConfig,
    StructuralConfig,
    UQConfig,
    build_cross_hazard_matrix,
    exact_models_for,
    monte_carlo,
    response_curves_for_top_drivers,
    response_surface,
    run_structural_ensemble,
    sobol_indices,
    summarize_ensemble,
    variance_shares,
    variants_for,
)
from hazard_platform.sensitivity import (
    viz as sviz,
)
from hazard_platform.viz import interactive as viz
from hazard_platform.viz import offline
from hazard_platform.viz.hydrography_layers import add_hydrography_traces

sys.path.insert(0, str(Path(__file__).parent))
from generate_all_hazards import (
    HAZARDS,
    VALIDATION_BADGES,
    HazardSpec,
    build_h3_grid,
    synthesize_met,
    validation_banner,
)
from render_key_drivers_dashboard import RUNNERS
from render_ri_full_dashboard import space_time_cube
from terrain_overlays import (
    WATER_HAZARDS,
    build_hydrography,
    build_surveyed_hydrography,
    build_terrain,
    terrain_section,
)

GOLD_SRC = Path(__file__).parent / "demo_outputs" / "ri_year_cumulative_dashboard" / "gold"
CACHE = Path(__file__).parent / "demo_outputs" / "cache"
OUT = Path(__file__).parent / "demo_outputs" / "ri_unified_dashboard"
#: Basemap style. ``white-bg`` requests no tiles; every other style in the
#: mapbox family fetches raster tiles from CARTO at render time, which is a
#: blank map wherever that host is blocked. The domain outline is drawn instead
#: - see ``viz.offline``.
BASEMAP = offline.OFFLINE_BASEMAP

#: No typesetter. The formula cards emit presentation MathML generated from
#: the sympy expressions (``AnalyticalModel.formula_mathml``), which browsers
#: render natively.
#:
#: This replaced a MathJax tag from ``cdn.jsdelivr.net``, which used to be the
#: one external dependency on the page. Making the dashboards self-contained
#: removed it, and the cards then showed their own LaTeX source under a
#: "MathJax not loaded offline" label - honest, but the mathematics was no
#: longer rendering, which is the whole point of the section. MathML costs
#: 14.9 KB across all 14 models against roughly a megabyte for the MathJax
#: bundle, needs no network in either mode, and is generated from the
#: expression rather than parsed back out of LaTeX. The LaTeX is kept as each
#: element's ``title`` for copying, and as the fallback a browser without
#: MathML shows.

#: Set ``HZRD_DASHBOARD_OFFLINE=0`` to go back to the CDN tags and the tiled
#: basemap - smaller pages, and they only work with network access.
OFFLINE = os.environ.get("HZRD_DASHBOARD_OFFLINE", "1") != "0"

US_STATES_URL = (
    "https://raw.githubusercontent.com/PublicaMundi/MappingAPI/master/"
    "data/geojson/us-states.json"
)

# Hazard-plain-language descriptions used by the actuary synthesis.
HAZARD_PLAIN: dict[str, dict[str, str]] = {
    "wind":      {"noun": "wind loading",         "verb": "battered", "season": "spring storms"},
    "drought":   {"noun": "drought stress",        "verb": "dried out", "season": "summer dry spells"},
    "ice":       {"noun": "ice accretion risk",   "verb": "iced over", "season": "winter freezing-rain events"},
    "snow":      {"noun": "wet-snow loading",     "verb": "weighted down", "season": "near-freezing snowfalls"},
    "soil":      {"noun": "soil-saturation risk", "verb": "saturated", "season": "wet-season recharge"},
    "thermal":   {"noun": "thermal stress",        "verb": "thermally cycled", "season": "summer heat + winter freezes"},
    "corrosion": {"noun": "atmospheric corrosion", "verb": "corroded", "season": "humid coastal months"},
}


# ---------------------------------------------------------------------------
# RI polygon + outline overlay
# ---------------------------------------------------------------------------
def load_ri_polygon():
    CACHE.mkdir(parents=True, exist_ok=True)
    cache = CACHE / "us-states.geojson"
    if not cache.exists():
        urllib.request.urlretrieve(US_STATES_URL, cache)
    raw = json.loads(cache.read_text())
    ri = next(f for f in raw["features"]
              if f["properties"]["name"].lower() == "rhode island")
    return sg.shape(ri["geometry"])


def add_state_outline(fig, geom) -> None:
    lons: list[float] = []; lats: list[float] = []
    geoms = (geom.geoms if geom.geom_type == "MultiPolygon" else [geom])
    for p in geoms:
        for x, y in p.exterior.coords:
            lons.append(float(x)); lats.append(float(y))
        lons.append(float("nan")); lats.append(float("nan"))
    fig.add_trace(go.Scattermapbox(
        lon=lons, lat=lats, mode="lines",
        line=dict(width=2, color="#000"),
        hoverinfo="skip", showlegend=False,
    ))


def filter_to_polygon(df, poly):
    lats = df["centroid_lat"].to_numpy(dtype=np.float64)
    lons = df["centroid_lon"].to_numpy(dtype=np.float64)
    return df.loc[shapely.contains_xy(poly, lons, lats)].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Per-hazard business insights (drives the synthesis prose + KPI tiles)
# ---------------------------------------------------------------------------
def compute_insights(spec, gold: pd.DataFrame) -> dict:
    col = spec.index_col
    cum_col = f"{col}_cumulative_total"
    g = gold.copy()
    g["date"] = pd.to_datetime(g["date"])
    g["month"] = g["date"].dt.month

    # Spatial
    per_cell_mean = g.groupby("h3_index_res9")[col].mean()
    per_cell_max = g.groupby("h3_index_res9")[col].max()
    per_cell_cum = (
        g.groupby("h3_index_res9")[cum_col].max()
        if cum_col in g.columns else per_cell_mean * 0
    )
    n_cells = int(per_cell_mean.size)
    # Top decile share — "hot-zone concentration".
    p90 = float(per_cell_cum.quantile(0.9))
    p50 = float(per_cell_cum.quantile(0.5))
    hot_cells = per_cell_cum[per_cell_cum >= p90]
    hot_share = float(hot_cells.sum() / per_cell_cum.sum()) if per_cell_cum.sum() > 0 else 0.0
    hot_fraction_cells = float(len(hot_cells) / n_cells) if n_cells else 0.0
    concentration_ratio = float(p90 / p50) if p50 > 0 else float("nan")

    # Geographic concentration (north vs south, east vs west) — useful for
    # the actuary to say "concentrated in the coastal SE" etc.
    centroids = (
        g.drop_duplicates("h3_index_res9").set_index("h3_index_res9")
        [["centroid_lat", "centroid_lon"]]
    )
    mean_by_cell = per_cell_mean.copy()
    mid_lat = float(centroids["centroid_lat"].median())
    mid_lon = float(centroids["centroid_lon"].median())
    north_mask = centroids["centroid_lat"] >= mid_lat
    east_mask = centroids["centroid_lon"] >= mid_lon
    # A side can be empty - a single-cell domain puts every cell north of its
    # own median - and the mean of nothing is NaN, which then flows into the
    # orientation sentence and both exposure ratios. An empty side carries no
    # contrast, so it reports the overall mean.
    overall = float(mean_by_cell.mean())

    def _side_mean(mask: np.ndarray) -> float:
        side = mean_by_cell[mask]
        return float(side.mean()) if len(side) else overall

    north_mean = _side_mean(north_mask.values)
    south_mean = _side_mean(~north_mask.values)
    east_mean = _side_mean(east_mask.values)
    west_mean = _side_mean(~east_mask.values)

    # Temporal
    daily_mean = g.groupby("date")[col].mean()
    peak_day = daily_mean.idxmax()
    peak_intensity = float(daily_mean.max())
    monthly_mean = g.groupby("month")[col].mean()
    peak_month = int(monthly_mean.idxmax())
    monthly_sum = g.groupby("month")[col].sum()
    season_map = {12: "winter", 1: "winter", 2: "winter",
                  3: "spring", 4: "spring", 5: "spring",
                  6: "summer", 7: "summer", 8: "summer",
                  9: "fall",  10: "fall",  11: "fall"}
    season_share = (
        g.assign(season=g["month"].map(season_map))
         .groupby("season")[col].sum()
    )
    season_share = (season_share / season_share.sum()) if season_share.sum() else season_share
    season_share = season_share.to_dict()
    # Elevated-day count: cross-cell-mean H above 0.5 (configurable per hazard).
    elevated_days = int((daily_mean > 0.5).sum())

    # Cumulative
    total_burden = float(per_cell_cum.sum())
    cum_max = float(per_cell_cum.max())
    cum_med = float(per_cell_cum.median())
    monthly_growth = g.groupby("month")[col].sum()

    return dict(
        n_cells=n_cells,
        daily_mean=float(g[col].mean()),
        daily_peak=float(g[col].max()),
        per_cell_mean=mean_by_cell,
        per_cell_cum=per_cell_cum,
        north_mean=north_mean, south_mean=south_mean,
        east_mean=east_mean,   west_mean=west_mean,
        hot_share=hot_share, hot_fraction_cells=hot_fraction_cells,
        concentration_ratio=concentration_ratio,
        peak_day=peak_day, peak_intensity=peak_intensity,
        peak_month=peak_month,
        monthly_mean=monthly_mean,
        monthly_sum=monthly_sum,
        monthly_growth=monthly_growth,
        season_share=season_share,
        elevated_days=elevated_days,
        total_burden=total_burden,
        cum_max=cum_max, cum_med=cum_med,
        centroids=centroids,
    )


# ---------------------------------------------------------------------------
# Synthesis prose (actuary voice) per section
# ---------------------------------------------------------------------------
def _safe_ratio(numerator: float, denominator: float) -> float:
    """``numerator / denominator``, NaN when that is not a number.

    The previous form divided by ``max(denominator, 1e-9)``, which turns a
    zero denominator into a ratio of order 1e9 and then prints it as a
    confident "1000000000.00" rather than admitting it is undefined.
    """
    if not np.isfinite(numerator) or not np.isfinite(denominator):
        return float("nan")
    if denominator == 0.0:
        return float("nan")
    return float(numerator / denominator)


def _ratio(value: float, *, digits: int = 2, suffix: str = "") -> str:
    """A ratio for a KPI tile, or an em dash when it is undefined.

    The shipped code returned NaN whenever the median hex carried no burden
    and then formatted it, so such a domain printed "nan x" at the reader. An
    em dash says "not defined here"; "nan" says the page is broken, and a
    fabricated 0 or 1 would be worse than either.
    """
    if value is None or not np.isfinite(value):
        return "&mdash;"
    return f"{value:.{digits}f}{suffix}"


def _orient(north: float, south: float, east: float, west: float) -> str:
    """Plain-English compass direction of the heaviest exposure."""
    parts = []
    if abs(north - south) / max(north + south, 1e-12) > 0.06:
        parts.append("northern" if north > south else "southern")
    if abs(east - west) / max(east + west, 1e-12) > 0.06:
        parts.append("eastern" if east > west else "western")
    if not parts:
        return "evenly across the state"
    return " ".join(parts) + " RI"


def _month_name(m: int) -> str:
    return calendar.month_name[m]


def _synthesis_panel(title: str, kpis: list[tuple[str, str]], prose: str) -> str:
    """Render the actuary-voice synthesis card: KPI tiles + 1-2 paragraphs."""
    tiles = "\n".join(
        f'<div class="kpi"><div class="kpi-label">{k}</div>'
        f'<div class="kpi-value">{v}</div></div>'
        for k, v in kpis
    )
    return f"""<div class="synthesis">
  <div class="synthesis-head">📋 {title}</div>
  <div class="kpi-row">{tiles}</div>
  <div class="synthesis-prose">{prose}</div>
</div>"""


def _overview_synthesis(spec, ins) -> str:
    plain = HAZARD_PLAIN.get(spec.key, {"noun": spec.label.lower(), "verb": "exposed", "season": "the year"})
    burden_ratio = _safe_ratio(ins["cum_max"], ins["cum_med"])
    kpis = [
        ("Hexes inside RI", f"{ins['n_cells']:,}"),
        ("Daily H peak", f"{ins['daily_peak']:.3f}"),
        ("Daily H mean", f"{ins['daily_mean']:.3f}"),
        ("Cum. burden — worst hex / median",
         _ratio(burden_ratio, digits=1, suffix="×")),
        ("Hot-zone share", f"{ins['hot_share']*100:.0f}%"),
        ("Elevated-day count", f"{ins['elevated_days']} days"),
    ]
    prose = (
        f"<p>Across 2020 the <b>{plain['noun']}</b> footprint covered "
        f"{ins['n_cells']:,} hexes inside the Rhode Island state polygon. "
        f"Peak daily intensity of {ins['daily_peak']:.2f} occurred on "
        f"<b>{ins['peak_day'].strftime('%b %d')}</b>; the cross-state daily "
        f"mean settled at {ins['daily_mean']:.2f}. {ins['elevated_days']} of "
        f"365 days carried an elevated cross-state signal "
        f"(daily mean above the 0.5 marker), giving a working sense of how "
        f"often this hazard pushed the state into a watch posture.</p>"
        f"<p>Cumulative exposure is materially <i>not</i> uniform: "
        + (
            f"the worst hex accumulated {burden_ratio:.1f}× the median "
            f"cell's burden"
            if np.isfinite(burden_ratio) else
            "the median hex accumulated nothing at all, so a worst-to-median "
            "ratio does not exist"
        )
        + f", and the top 10% of hexes shouldered {ins['hot_share']*100:.0f}% of the "
        f"state's total cumulative exposure. <b>Action focus</b>: the spatial "
        f"and temporal panels below identify <i>which</i> hexes are in that hot "
        f"decile and <i>when</i> in the year the heaviest accumulation arrived, "
        f"so the exposure can be paired downstream with the asset data to "
        f"identify lines and structures sitting under the heaviest forcing.</p>"
    )
    return _synthesis_panel("Year-in-review for business users", kpis, prose)


def _spatial_synthesis(spec, ins) -> str:
    orient = _orient(ins["north_mean"], ins["south_mean"],
                     ins["east_mean"], ins["west_mean"])
    spread = max(abs(ins["north_mean"] - ins["south_mean"]),
                 abs(ins["east_mean"] - ins["west_mean"]))
    contrast = _safe_ratio(spread, ins["daily_mean"])
    if not np.isfinite(contrast):
        contrast = 0.0
    kpis = [
        ("Hot-zone share of total exposure", f"{ins['hot_share']*100:.0f}%"),
        ("Hot-zone hex count", f"{int(ins['hot_fraction_cells']*ins['n_cells'])}"),
        ("N/S exposure ratio",
         _ratio(_safe_ratio(ins["north_mean"], ins["south_mean"]))),
        ("E/W exposure ratio",
         _ratio(_safe_ratio(ins["east_mean"], ins["west_mean"]))),
        ("90/50 percentile ratio",
         _ratio(ins["concentration_ratio"], suffix="×")),
    ]
    prose = (
        f"<p>Spatially, the heaviest <b>{HAZARD_PLAIN.get(spec.key, {'noun': spec.label})['noun']}</b> "
        f"is concentrated in <b>{orient}</b>. "
        + (
            f"The 90th-percentile hex carried "
            f"{ins['concentration_ratio']:.2f}× the cumulative exposure of "
            f"the median hex"
            if np.isfinite(ins["concentration_ratio"]) else
            "The median hex carried no cumulative exposure at all, so the "
            "90/50 ratio is undefined rather than large"
        )
        + f" — a {contrast*100:.0f}% relative gradient between the cleanest and "
        f"dirtiest quadrants of the state.</p>"
        f"<p><b>Where risk is propagating</b>: the {int(ins['hot_fraction_cells']*100)}% of hexes that fall "
        f"into the top decile of cumulative exposure are the spatial corridors "
        f"to prioritise for an asset overlay. The choropleth below colours the "
        f"state by mean daily H over the year; the 3D space-time cube layers "
        f"the same data with day-of-year on Z, so the user can pick out hexes "
        f"that stayed bad <i>day after day</i> (tall coloured columns) versus "
        f"single-event spikes (isolated points).</p>"
    )
    return _synthesis_panel("Where the hazard concentrates", kpis, prose)


def _temporal_synthesis(spec, ins) -> str:
    peak_m = _month_name(ins["peak_month"])
    season_pct = ins["season_share"]
    top_season = max(season_pct, key=lambda s: season_pct[s]) if season_pct else "n/a"
    top_share = float(season_pct.get(top_season, 0.0)) * 100 if season_pct else 0.0
    plain = HAZARD_PLAIN.get(spec.key, {"noun": spec.label, "season": "the year"})
    kpis = [
        ("Peak month", peak_m),
        ("Peak day", ins["peak_day"].strftime("%b %d")),
        ("Peak intensity (cross-state mean)", f"{ins['peak_intensity']:.3f}"),
        ("Dominant season", f"{top_season.title()} ({top_share:.0f}%)"),
        ("Elevated days (cross-state)", f"{ins['elevated_days']} / 365"),
    ]
    prose = (
        f"<p>Temporally, the {plain['noun']} signal peaks in <b>{peak_m}</b> and "
        f"is dominated by the <b>{top_season}</b> season, which accounted for "
        f"{top_share:.0f}% of the state's total exposure for the year. "
        f"Cross-state daily mean H reached {ins['peak_intensity']:.2f} on "
        f"{ins['peak_day'].strftime('%b %d')}.</p>"
        f"<p><b>When risk is propagating</b>: the time series below traces the "
        f"daily cross-state mean and confidence band so the user can see "
        f"whether peaks are isolated events or sustained pressure. The "
        f"cumulative trajectory and per-window cumulatives in the next section "
        f"answer the follow-up — \"how does this build up day by day, and "
        f"which weeks add the most burden?\".</p>"
    )
    return _synthesis_panel("When risk is propagating through the year", kpis, prose)


def _cumulative_synthesis(spec, ins) -> str:
    monthly_growth = ins["monthly_growth"]
    top_month = int(monthly_growth.idxmax()) if len(monthly_growth) else 1
    top_growth_pct = (
        float(monthly_growth.max() / monthly_growth.sum()) * 100
        if monthly_growth.sum() > 0 else 0.0
    )
    kpis = [
        ("Total state-cumulative exposure", f"{ins['total_burden']:.0f}"),
        ("Worst-hex cumulative", f"{ins['cum_max']:.1f}"),
        ("Median-hex cumulative", f"{ins['cum_med']:.1f}"),
        ("Top-decile share of state cum.", f"{ins['hot_share']*100:.0f}%"),
        ("Month adding most cumulative", f"{_month_name(top_month)} ({top_growth_pct:.0f}%)"),
    ]
    prose = (
        f"<p>Cumulative exposure measures the <i>accumulated</i> burden over "
        f"the year — not survival or failure, just how much hazard has been "
        f"absorbed by each hex. State-total cumulative exposure for the year "
        f"came to {ins['total_burden']:.0f} index-days; the worst-affected hex "
        f"accumulated {ins['cum_max']:.1f}, while the median hex saw "
        f"{ins['cum_med']:.1f}. <b>{_month_name(top_month)}</b> alone added "
        f"{top_growth_pct:.0f}% of the year's total cumulative — a clearly "
        f"temporally-clustered build.</p>"
        f"<p><b>Concentration of risk</b>: the top 10% of hexes carry "
        f"{ins['hot_share']*100:.0f}% of total state cumulative. The "
        f"per-window cumulative chart shows the 7/30/90-day envelopes "
        f"side-by-side so the user can pick the appropriate planning horizon; "
        f"the cell-level concentration plot below ranks every hex by year-end "
        f"cumulative — the steep right-tail is where an asset overlay would "
        f"surface the highest-priority lines.</p>"
    )
    return _synthesis_panel("How exposure builds up over the year", kpis, prose)


def _drivers_synthesis(spec, ins, sens_ctx) -> str:
    sens = sens_ctx["sens"]
    top1 = sens.iloc[0] if not sens.empty else None
    top2 = sens.iloc[1] if len(sens) > 1 else None
    if top1 is None:
        return _synthesis_panel("Key drivers", [], "<p>No active drivers identified.</p>")
    line1 = f"{top1['parameter']} ({top1['source']}) · elasticity {top1['elasticity']:.2f}"
    line2 = (
        f"{top2['parameter']} ({top2['source']}) · elasticity {top2['elasticity']:.2f}"
        if top2 is not None else "—"
    )
    kpis = [
        ("Baseline H", f"{sens_ctx['H0']:.3f}"),
        ("#1 driver", line1),
        ("#2 driver", line2),
        ("Parameters tracked", f"{len(sens)}"),
    ]
    direction1 = "raise" if top1["elasticity"] > 0 else "reduce"
    pct = abs(float(top1["elasticity"])) * 10
    prose = (
        f"<p>Elasticities answer the question \"if input <i>x</i> moves by 10%, "
        f"how much does the hazard index move?\". For this hazard the largest "
        f"lever is <b>{top1['parameter']}</b>: a 10% rise in it would "
        f"<b>{direction1}</b> H by roughly {pct:.1f}% (sign + magnitude both "
        f"matter — the table below carries the full ∂H/∂x). The number is "
        f"derived end-to-end <i>through the foundation engines</i>, so it "
        f"captures whatever physics those engines add on top of the raw input.</p>"
        f"<p><b>What the canonical formula adds</b>: the LaTeX expression below "
        f"is the symbolic model behind the headline elasticity. Where the "
        f"analytical and numerical derivatives agree, you can take the formula "
        f"at face value and reason about the hazard with the math. Where they "
        f"disagree, the production kernel has added something (threshold "
        f"effects, lookup tables, rolling-window memory) the symbolic form "
        f"omits — that gap itself is useful intel.</p>"
    )
    return _synthesis_panel("What is driving this hazard", kpis, prose)


def _uq_synthesis(spec, sens_ctx) -> str:
    if sens_ctx["mc"] is None or sens_ctx["mc"].empty:
        return _synthesis_panel("Uncertainty", [], "<p>No UQ samples available.</p>")
    h = sens_ctx["mc"]["H"]
    h_mean = float(h.mean()); h_std = float(h.std())
    h_p05, h_p95 = float(h.quantile(0.05)), float(h.quantile(0.95))
    sobol = sens_ctx["sobol"]
    top_st = sobol.iloc[0] if not sobol.empty else None
    structural = sens_ctx["structural"]
    structural_spread = ""
    structural_kpi = ("Structural variants", "—")
    if structural is not None and not structural["summary"].empty:
        summ = structural["summary"]
        mn, mx = float(summ["mean"].min()), float(summ["mean"].max())
        structural_spread = (
            f" The structural ensemble — same parameters under "
            f"{len(summ)} alternative kernel formulations (Hargreaves vs "
            f"Priestley-Taylor PET, logistic vs Gaussian phase, etc.) — "
            f"spans means from {mn:.3f} to {mx:.3f}, telling you how much "
            f"the answer would move just by choosing a different but equally "
            f"plausible model formulation."
        )
        structural_kpi = (
            "Structural mean spread",
            f"{mn:.3f} → {mx:.3f}",
        )

    kpis = [
        ("Output H — mean ± std (parametric)", f"{h_mean:.3f} ± {h_std:.3f}"),
        ("Output H — 5-95 % band", f"{h_p05:.3f} → {h_p95:.3f}"),
        ("Top Sobol total-order driver",
         f"{top_st['parameter']} (Sₜ = {top_st['ST']:.2f})" if top_st is not None else "—"),
        structural_kpi,
    ]
    prose = (
        f"<p><b>How confident should we be in this hazard estimate?</b> Under "
        f"parametric uncertainty (±10 % log-normal multiplicative noise on every "
        f"driver), H lands in the {h_p05:.3f}–{h_p95:.3f} range (5-95 %); the "
        f"middle 90 % of plausible scenarios sit inside that band. The Sobol "
        f"decomposition below names <b>{top_st['parameter'] if top_st is not None else '—'}</b> "
        f"as the single biggest contributor to that uncertainty after correctly "
        f"accounting for parameter interactions.</p>"
        f"<p>{structural_spread} <b>Why this matters for business decisions</b>: "
        f"narrow bands + low structural spread = you can act on the headline "
        f"number. Wide bands or wide structural spread = the number deserves a "
        f"qualifying footnote, and the right next step is usually pinning down "
        f"better data on the top driver before committing to capital plans "
        f"keyed off it.</p>"
    )
    return _synthesis_panel("How confident is the estimate", kpis, prose)


# ---------------------------------------------------------------------------
# Exposure-tracking figures that replace the survival/damage block
# ---------------------------------------------------------------------------
def monthly_accumulation_chart(spec, gold: pd.DataFrame) -> go.Figure:
    g = gold.copy(); g["date"] = pd.to_datetime(g["date"])
    g["month"] = g["date"].dt.month
    monthly = g.groupby("month")[spec.index_col].sum()
    fig = go.Figure(go.Bar(
        x=[calendar.month_abbr[m] for m in monthly.index],
        y=monthly.values, marker_color="#2b5797",
        hovertemplate="<b>%{x}</b><br>monthly sum-H = %{y:.0f}<extra></extra>",
    ))
    fig.update_layout(
        title=f"{spec.label} — monthly contribution to state cumulative exposure",
        xaxis_title="Month", yaxis_title="Σ daily H across all hexes",
        height=380, template="plotly_white",
        margin=dict(l=60, r=20, t=60, b=40),
    )
    return fig


def per_window_cumulative_chart(spec, gold: pd.DataFrame) -> go.Figure:
    g = gold.copy(); g["date"] = pd.to_datetime(g["date"])
    daily_mean = g.groupby("date")[spec.index_col].mean()
    fig = go.Figure()
    palette = ["#2b5797", "#117a3a", "#aa4d00", "#5a2a82"]
    for i, w in enumerate((7, 30, 90, 365)):
        col_name = f"{spec.index_col}_cumulative_{w}d"
        if col_name in g.columns:
            sub = g.groupby("date")[col_name].mean()
        else:
            sub = daily_mean.rolling(w, min_periods=1).sum()
        fig.add_trace(go.Scatter(
            x=sub.index, y=sub.values, mode="lines",
            line=dict(width=2, color=palette[i % len(palette)]),
            name=f"{w}-day cumulative",
            hovertemplate=f"{w}d cum = %{{y:.2f}} on %{{x|%b %d}}<extra></extra>",
        ))
    fig.update_layout(
        title=f"{spec.label} — rolling-window cumulative envelopes (state mean)",
        xaxis_title="Date", yaxis_title="Rolling-window cumulative H",
        height=420, template="plotly_white",
        legend=dict(orientation="h", y=1.08),
        margin=dict(l=60, r=20, t=70, b=40),
    )
    return fig


def cell_concentration_chart(spec, gold: pd.DataFrame) -> go.Figure:
    cum_col = f"{spec.index_col}_cumulative_total"
    if cum_col not in gold.columns:
        return go.Figure(layout={"title": "no cumulative column"})
    per_cell = gold.groupby("h3_index_res9")[cum_col].max().sort_values()
    cum_share = per_cell.cumsum() / per_cell.sum()
    rank_frac = np.arange(1, len(per_cell) + 1) / len(per_cell)
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=rank_frac, y=cum_share, mode="lines",
        line=dict(width=3, color="#2b5797"), name="Actual concentration",
    ))
    fig.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1], mode="lines",
        line=dict(width=1, dash="dot", color="#888"), name="Even distribution",
    ))
    fig.update_layout(
        title=f"{spec.label} — concentration of cumulative across hexes (Lorenz-style)",
        xaxis_title="Hex rank fraction (least → most exposed)",
        yaxis_title="Cumulative share of state burden",
        height=380, template="plotly_white",
        legend=dict(orientation="h", y=1.08),
        margin=dict(l=60, r=20, t=70, b=40),
    )
    return fig


def exceedance_by_month_chart(spec, gold: pd.DataFrame) -> go.Figure:
    g = gold.copy(); g["date"] = pd.to_datetime(g["date"])
    g["month"] = g["date"].dt.month
    flag = (g[spec.index_col] > 0.5).astype(int)
    g = g.assign(_flag=flag)
    monthly_pct = (g.groupby("month")["_flag"].mean() * 100)
    fig = go.Figure(go.Bar(
        x=[calendar.month_abbr[m] for m in monthly_pct.index],
        y=monthly_pct.values, marker_color="#aa4d00",
        hovertemplate="<b>%{x}</b><br>exceedance share %{y:.1f}%<extra></extra>",
    ))
    fig.update_layout(
        title=f"{spec.label} — % of cell-days above the 0.5 marker by month",
        xaxis_title="Month", yaxis_title="% of cell-days exceeding",
        yaxis=dict(range=[0, 100]),
        height=380, template="plotly_white",
        margin=dict(l=60, r=20, t=60, b=40),
    )
    return fig


# ---------------------------------------------------------------------------
# Sensitivity (small synth grid)
# ---------------------------------------------------------------------------
def _summer_met(grid: pd.DataFrame, n_days: int = 14) -> pd.DataFrame:
    """Summer-shape gridMET-like met fixture for hazards whose active regime
    is warm and dry (drought). Same column set as :func:`synthesize_met` but
    Tmax ~ 28 °C, RH lower, VPD higher, precip sparser.
    """
    rng = np.random.default_rng(43)
    dates = pd.date_range("2020-07-01", periods=n_days, freq="D")
    records = []
    for _, row in grid.iterrows():
        for d in dates:
            tmin = 18.0 + rng.normal(0, 2)
            tmax = 28.0 + rng.normal(0, 3)
            wet = rng.random() < 0.18
            records.append({
                "h3_index_res9": row["h3_index_res9"],
                "date": d.date(), "timestamp": d,
                "temperature_min_c": round(tmin, 1),
                "temperature_max_c": round(tmax, 1),
                "temperature_mean_c": round((tmin + tmax) / 2, 1),
                "precipitation_mm": round(max(0.0, rng.exponential(1.0)) if wet else 0.0, 2),
                "relative_humidity_min_pct": rng.uniform(40, 65),
                "relative_humidity_max_pct": rng.uniform(75, 95),
                "relative_humidity_mean_pct": rng.uniform(55, 80),
                "wind_speed_mps": max(0.5, rng.normal(5, 2.0)),
                "wind_direction_deg": rng.uniform(0, 360),
                "gust_speed_mps": max(1.0, rng.normal(8, 3)),
                "radiation_wm2": max(20.0, rng.normal(260, 60)),
                "vpd_kpa": max(0.0, rng.normal(1.8, 0.5)),
            })
    return pd.DataFrame(records)


# Hazards whose active regime is summer rather than winter — drought is the
# obvious case (PET > P only in warm/dry weather). Running drought sensitivity
# on the cold-winter fixture made both analytical H ≈ 0 and the numerical
# pipeline regime-flat, producing meaningless elasticities and zero UQ
# variance. Per-hazard met selection fixes both.
_SUMMER_REGIME = {"drought"}

# Per-hazard sensitivity-window length. Most hazards respond at 14 days; the
# drought pipeline needs a window long enough for foundation.hydrology's CWD
# and the 90-day SPEI z-score to populate — without that the index defaults
# to a fixed value and finite-difference / MC perturbations produce zero
# variance regardless of the input.
_SENS_DAYS = {"drought": 120}


def _run_sensitivity(spec):
    runner, sup_builder = RUNNERS[spec.key]
    grid = build_h3_grid(20)
    n_days = _SENS_DAYS.get(spec.key, 14)
    met = (
        _summer_met(grid, n_days=n_days)
        if spec.key in _SUMMER_REGIME
        else synthesize_met(grid, n_days=n_days)
    )
    support = sup_builder(grid)
    manifest = ALL_MANIFESTS[spec.key]

    sens, H0 = KeyDriverAnalysis(
        manifest, runner, KeyDriverConfig(perturbation_frac=0.05),
    ).run(met, support)
    curves = response_curves_for_top_drivers(
        manifest, sens, runner, met, support, top_k=3, n_points=9,
    ) if not sens.empty else {}
    by_name = {p.name: p for p in manifest.parameters}
    active = [by_name[r["parameter"]] for _, r in sens.head(2).iterrows()
              if r["parameter"] in by_name] if not sens.empty else []
    surface = (
        response_surface(active[0], active[1], runner, manifest.output_col,
                         met, support, n_grid=7)
        if len(active) == 2 else pd.DataFrame()
    )
    mc = monte_carlo(manifest, runner, met, support,
                     config=UQConfig(n_samples=25, sigma_frac=0.10, seed=7))
    shares = variance_shares(mc, manifest)
    sobol = sobol_indices(manifest, runner, met, support,
                          config=SobolConfig(n_base=12, seed=11))
    variants = variants_for(spec.key)
    structural = None
    if variants:
        ens = run_structural_ensemble(
            manifest, variants, config=StructuralConfig(n_samples=60, seed=23),
        )
        structural = {"samples": ens, "summary": summarize_ensemble(ens)}
    return dict(sens=sens, H0=H0, curves=curves, surface=surface,
                mc=mc, shares=shares, sobol=sobol, structural=structural,
                analytical=ANALYTICAL_MODELS.get(spec.key),
                baseline={p.name: float(p.baseline) for p in manifest.parameters})


# ---------------------------------------------------------------------------
# Page styles
# ---------------------------------------------------------------------------
#: Styling for the MathML formula cards. No longer mode-dependent: the same
#: markup renders with or without network, so there is nothing to apologise
#: for and no monospace "this is source, not maths" treatment.
#:
#: ``overflow-x`` matters - galloping's formula is the widest at 3.1 KB of
#: MathML and will not fit a narrow column, and a formula clipped at the page
#: edge is worse than one a reader can scroll.
_FORMULA_CSS = """
 .formula { background: #f4f6f9; padding: 10px 12px; border-radius: 4px;
   overflow-x: auto; }
 .formula math { font-size: 1.05em; }
 .dt td math { font-size: 0.95em; }
 math { font-family: "Latin Modern Math", "STIX Two Math", "Cambria Math",
   serif; }
"""


def _styles() -> str:
    return """<style>
:root { --blue: #2b5797; --orange: #aa4d00; --green: #117a3a;
        --bg: #fff; --muted: #666; --line: #e5e7eb; }
body { font-family: -apple-system, system-ui, sans-serif; max-width: 1320px;
       margin: 0 auto; padding: 0 1em; color: #1a1a1a; }
header.page { padding: 1em 0; border-bottom: 2px solid #444; }
header.page h1 { margin: 0 0 .2em; }
nav.toc { background: #f5f7fa; padding: .8em 1em; border-radius: 6px;
          position: sticky; top: 0; z-index: 50;
          border: 1px solid var(--line); margin: 1em 0 1.6em; }
nav.toc a { color: var(--blue); margin-right: 1em; text-decoration: none;
            font-weight: 500; font-size: .95em; }
nav.toc a:hover { text-decoration: underline; }
section { margin-bottom: 2.4em; padding-bottom: 1.2em;
          border-bottom: 1px solid var(--line); }
section h2 { color: var(--blue); margin-top: .2em; }
section h3 { color: #444; margin-top: 1em; }
.lead { background: #f5f7fa; padding: 1em 1.25em; border-left: 4px solid var(--blue);
        margin: 1em 0 2em; border-radius: 4px; }
.synthesis { background: linear-gradient(135deg, #fffaf0 0%, #fff8e8 100%);
             border-left: 4px solid var(--orange); border-radius: 6px;
             padding: 1.1em 1.3em; margin: 0 0 1.5em; }
.synthesis-head { font-weight: 600; color: var(--orange); font-size: 1.05em;
                   margin-bottom: .8em; letter-spacing: .02em; }
.synthesis-prose p { margin: .6em 0; }
.kpi-row { display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
           gap: .6em; margin-bottom: .8em; }
.kpi { background: white; border: 1px solid #f0e3c8; padding: .6em .8em;
       border-radius: 4px; }
.kpi-label { font-size: .82em; color: var(--muted); margin-bottom: .15em; }
.kpi-value { font-family: ui-monospace, monospace; font-weight: 600;
             color: #222; font-size: 1.05em; }
.deeper { color: var(--muted); font-size: .9em; text-transform: uppercase;
          letter-spacing: .08em; margin: 1.4em 0 .6em; font-weight: 500; }
.row { display: flex; flex-wrap: wrap; gap: 1em; align-items: stretch; }
.cell { flex: 1 1 480px; min-width: 0; }
.hero { display: grid; grid-template-columns: 1fr 1fr; gap: 1em;
        align-items: stretch; }
.grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(300px, 1fr));
        gap: 1em; }
.card { display: block; padding: 1em; border-radius: 8px; background: #fff;
        border: 1px solid #ddd; text-decoration: none; color: inherit; }
.card:hover { box-shadow: 0 2px 12px rgba(0,0,0,.08); border-color: var(--blue); }
.ck { font-size: 1.1em; font-weight: 600; color: var(--blue); }
.cv { font-family: ui-monospace, monospace; color: #555; margin: .35em 0; }
.cm { font-size: .9em; color: #444; }
table.dt { border-collapse: collapse; font-family: ui-monospace, monospace;
           font-size: .9em; margin-top: .5em; max-width: 100%; }
table.dt th, table.dt td { padding: .25em .8em; border-bottom: 1px solid #eee; }
table.dt th { background: #f5f7fa; text-align: left; }
.formula-card { background: #fbfbfd; border-left: 4px solid var(--blue);
                padding: 1em 1.4em; border-radius: 4px; margin: 1em 0; }
.formula-card .formula { font-size: 1.05em; }
.formula-card .muted { color: var(--muted); font-size: .92em; }
.note { color: var(--muted); font-size: .9em; }
.banner { background: linear-gradient(135deg, #2b5797 0%, #5a2a82 100%);
          color: white; padding: 1.5em 1.4em; border-radius: 8px;
          margin: 1em 0 2em; }
.banner h2 { color: white; margin-top: 0; }
.banner p { margin: .5em 0; }
.badge { display: inline-block; padding: .15em .55em; border-radius: 4px;
         background: #eef2ff; color: var(--blue); font-size: .82em;
         font-family: ui-monospace, monospace; margin-right: .35em; }
</style>"""


# ---------------------------------------------------------------------------
# Per-hazard page render
# ---------------------------------------------------------------------------
def _row(*figs) -> str:
    cells = "".join(
        f'<div class="cell">{f.to_html(full_html=False, include_plotlyjs=False)}</div>'
        for f in figs if f is not None
    )
    return f'<div class="row">{cells}</div>'


# ---------------------------------------------------------------------------
# Section 7 — spatio-temporal advanced modelling (NEW)
# ---------------------------------------------------------------------------
_DRIVER_ALIASES = {
    "temperature_min_c":  ["temperature_min_c", "min_temperature"],
    "temperature_max_c":  ["temperature_max_c", "max_temperature"],
    "temperature_mean_c": ["temperature_mean_c", "mean_temperature"],
    "precipitation_mm":   ["precipitation_mm", "precipitation"],
    "relative_humidity_mean_pct": ["relative_humidity_mean_pct", "humidity",
                                    "relative_humidity_mean"],
    "wind_speed_mps":     ["wind_speed_mps", "wind_speed_raw_mps",
                            "wind_speed_terrain_adj_mps", "wind_speed"],
    "gust_speed_mps":     ["gust_speed_mps", "wind_speed_gust_mps"],
    "vpd_kpa":            ["vpd_kpa", "vpd"],
    "radiation_wm2":      ["radiation_wm2", "radiation"],
    "clay_fraction":      ["clay_fraction", "clay_pct"],
    "gust_factor":        ["gust_factor"],
    "z0_m":               ["z0_m"],
    "marine_exposure":    ["marine_exposure", "marine_exposure_index"],
    "marine_exposure_index": ["marine_exposure_index", "marine_exposure"],
    "slope_deg":          ["slope_deg"],
}


def _resolve_driver_columns(drivers: list[str], gold: pd.DataFrame) -> list[tuple[str, str]]:
    """Map manifest driver names to the actual column on the gold frame.

    Returns ``[(manifest_name, gold_col), …]`` pairs where the gold column
    actually exists. Drivers without a match are dropped.
    """
    out: list[tuple[str, str]] = []
    for d in drivers:
        candidates = _DRIVER_ALIASES.get(d, [d])
        for c in candidates:
            if c in gold.columns:
                out.append((d, c))
                break
    return out


def _section7_spatiotemporal(spec, gold, ins, sens_ctx) -> str:
    """Build the new advanced-modelling section: spatial sensitivity, monthly
    elasticity heatmap, conditional regime sensitivity, return-period analysis,
    persistence, and variance decomposition. Each subsection has a synthesis
    panel + the deeper chart.
    """
    from hazard_platform.sensitivity import (
        conditional_elasticity_by_regime,
        lag_autocorrelation,
        monthly_elasticity_matrix,
        per_cell_pearson_sensitivity,
        return_level_curve,
        spatiotemporal_variance_decomposition,
    )
    from hazard_platform.sensitivity import (
        viz as sviz,
    )

    col = spec.index_col
    sens = sens_ctx["sens"]
    manifest_drivers = sens["parameter"].tolist()[:5] if not sens.empty else []
    # Drivers paired with the actual gold-frame column (some have different
    # names there — e.g. drought "precipitation_mm" -> "precipitation").
    driver_pairs = _resolve_driver_columns(manifest_drivers, gold)
    top_drivers = [c for _, c in driver_pairs][:3]

    # --- 7a: per-cell spatial sensitivity map for the #1 driver
    spatial_html = "<p class='note'>No top driver / not on the gold frame.</p>"
    if top_drivers:
        d0 = top_drivers[0]
        per_cell = per_cell_pearson_sensitivity(
            gold, driver_col=d0, hazard_col=col,
        )
        spatial_fig = sviz.spatial_sensitivity_choropleth(
            per_cell, driver=d0,
            title=f"{spec.label} — per-hex sensitivity (Pearson r) to {d0}",
        )
        finite_r = per_cell["r"].dropna()
        pos_share = float((finite_r > 0.2).sum() / len(finite_r)) * 100 if len(finite_r) else 0.0
        neg_share = float((finite_r < -0.2).sum() / len(finite_r)) * 100 if len(finite_r) else 0.0
        kpis_7a = [
            ("Top driver", d0),
            ("Hexes with positive coupling (r > 0.2)", f"{pos_share:.0f}%"),
            ("Hexes with negative coupling (r < −0.2)", f"{neg_share:.0f}%"),
            ("Median |r| across hexes", f"{float(finite_r.abs().median()):.2f}" if len(finite_r) else "—"),
        ]
        prose_7a = (
            "<p>This map answers the data-scientist question \"<i>does the same "
            "driver matter equally in every hex?</i>\". For each hex we compute "
            "the Pearson correlation between the driver's daily series and the "
            "hazard's daily series. <b>Dark colours</b> = the driver moves H strongly "
            "in that hex; <b>pale</b> = the driver is locally irrelevant. This is a "
            "regression-based proxy for ∂H/∂x — fast and reliable but "
            "non-causal.</p>"
            "<p><b>For EP / asset-condition work</b>: hexes that show "
            "strong, consistent coupling are the ones where improvements in "
            "the driver (e.g. shelter, soil amendment, microclimate change) "
            "would most-reliably change the hazard. Hexes with near-zero r "
            "have hazard dynamics decoupled from this driver — they're "
            "driven by something else and need a different lever.</p>"
        )
        spatial_html = (
            _synthesis_panel(
                f"7a. Spatial sensitivity to the top driver ({d0})", kpis_7a, prose_7a,
            )
            + '<div class="deeper">Deeper — per-hex Pearson r choropleth</div>'
            + _row(spatial_fig)
        )

    # --- 7b: monthly elasticity heatmap
    monthly_html = "<p class='note'>No top drivers available.</p>"
    if top_drivers:
        monthly_df = monthly_elasticity_matrix(
            gold, drivers=top_drivers, hazard_col=col,
        )
        monthly_fig = sviz.monthly_elasticity_heatmap(
            monthly_df,
            title=f"{spec.label} — monthly elasticity by driver",
        )
        kpis_7b: list[tuple[str, str]] = []
        month_names = {1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "May", 6: "Jun",
                        7: "Jul", 8: "Aug", 9: "Sep", 10: "Oct", 11: "Nov", 12: "Dec"}
        if not monthly_df.empty:
            for drv, sub in monthly_df.groupby("driver"):
                clean = sub.dropna(subset=["elasticity"])
                if clean.empty:
                    continue
                row = clean.loc[clean["elasticity"].abs().idxmax()]
                kpis_7b.append((
                    f"{drv} peak month",
                    f"{month_names.get(int(row['month']), '?')} "
                    f"(elast {row['elasticity']:.2f})",
                ))
                if len(kpis_7b) >= 4:
                    break
        prose_7b = (
            "<p>The same driver does <b>not</b> always matter at the same "
            "magnitude across the calendar — and often <i>flips sign</i> "
            "between summer and winter. This heatmap shows the within-month "
            "linear elasticity (slope × x/y) of H w.r.t. each top driver, "
            "signed so red = positive coupling and blue = negative.</p>"
            "<p><b>For hazard specialists</b>: a driver that swings from red "
            "to blue across the year is a regime-shifter — the hazard's "
            "physics is fundamentally different in those months. Don't "
            "average across the year if you're sizing a seasonal mitigation; "
            "plan from the dominant-month elasticity instead.</p>"
        )
        monthly_html = (
            _synthesis_panel("7b. Temporal sensitivity by month", kpis_7b, prose_7b)
            + '<div class="deeper">Deeper — drivers × month elasticity heatmap</div>'
            + _row(monthly_fig)
        )

    # --- 7c: conditional sensitivity by driver-quartile regime
    cond_html = "<p class='note'>No drivers available.</p>"
    if top_drivers:
        cond_df = conditional_elasticity_by_regime(
            gold, drivers=top_drivers, hazard_col=col, n_bins=4,
        )
        cond_fig = sviz.conditional_sensitivity_bars(
            cond_df,
            title=f"{spec.label} — elasticity by driver-quartile regime",
        )
        if not cond_df.empty:
            kpis_7c = []
            for drv in top_drivers[:2]:
                sub = cond_df[cond_df["driver"] == drv]
                if not sub.empty:
                    sw = sub["elasticity"].max() - sub["elasticity"].min()
                    kpis_7c.append((f"{drv} regime sensitivity swing", f"Δ {sw:.2f}"))
        else:
            kpis_7c = []
        prose_7c = (
            "<p>A linear elasticity hides regime changes. This block splits each "
            "driver into four quartile buckets (Q1 = lowest values, Q4 = highest) "
            "and computes the elasticity <i>within</i> each bucket separately. "
            "A driver that has a flat bar pattern is genuinely linear; one with "
            "a steeply rising or sign-flipping pattern hits a saturation or "
            "threshold effect (e.g. corrosion responds non-linearly to RH only "
            "after the time-of-wetness threshold is crossed).</p>"
            "<p><b>For asset-condition modelling</b>: regime-conditional "
            "elasticity is the right input to non-linear failure curves. "
            "Picking a single \"representative\" elasticity collapses the "
            "crucial high-quartile tail where most asset damage actually "
            "accumulates.</p>"
        )
        cond_html = (
            _synthesis_panel("7c. Conditional / regime-dependent sensitivity",
                              kpis_7c, prose_7c)
            + '<div class="deeper">Deeper — driver quartile × elasticity</div>'
            + _row(cond_fig)
        )

    # --- 7d: peaks-over-threshold + GPD + return levels
    daily_state = gold.groupby("date")[col].max()
    fit, rl = return_level_curve(daily_state.values, threshold_quantile=0.95)
    rl_fig = sviz.return_level_plot(fit, rl, title=f"{spec.label} — return-level curve")
    kpis_7d = [
        ("POT threshold (state daily max)", f"{fit.threshold:.3f}"),
        ("GPD shape ξ", f"{fit.shape:.3f}"),
        ("GPD scale σ", f"{fit.scale:.3f}"),
        ("Exceedance rate ζ_u", f"{fit.rate:.2%}"),
    ]
    if not rl.empty and np.isfinite(rl["return_level"]).any():
        v10 = float(rl[rl["return_period_years"] == 10]["return_level"].iloc[0])
        v50 = float(rl[rl["return_period_years"] == 50]["return_level"].iloc[0])
        kpis_7d += [("10-year return level", f"{v10:.3f}"),
                     ("50-year return level", f"{v50:.3f}")]
    prose_7d = (
        "<p>Peaks-Over-Threshold + Generalised Pareto is the canonical "
        "extreme-value estimator used in catastrophe-risk and capacity-"
        "sizing work. We take the state-wide daily maximum H series, "
        "cut at the 95th percentile, fit a GPD to the exceedances, and "
        "convert return periods (years) into return levels (H values) via "
        "x_T = u + (σ/ξ)·[(T·n_y·ζ_u)<sup>ξ</sup> − 1].</p>"
        "<p><b>How to use this</b>: the 10-yr and 50-yr return levels are "
        "the canonical hazard inputs to EP capacity planning and "
        "asset-condition stress tests — they say \"plan against an "
        "intensity at least this high\" without requiring any asset-"
        "condition data. Note: with a single year of synthetic forcing "
        "the GPD has high parameter uncertainty; production runs over "
        "multi-year gridMET histories tighten it considerably.</p>"
    )
    rl_html = (
        _synthesis_panel("7d. Return-period analysis (POT + GPD)",
                          kpis_7d, prose_7d)
        + '<div class="deeper">Deeper — log-x return-level curve</div>'
        + _row(rl_fig)
    )

    # --- 7e: persistence (ACF)
    acf, e_fold = lag_autocorrelation(gold, hazard_col=col, max_lag=30)
    acf_fig = sviz.acf_plot(acf, e_fold, title=f"{spec.label} — temporal persistence")
    kpis_7e = [
        ("Lag-1 ACF", f"{float(acf[1]):.2f}" if len(acf) > 1 else "—"),
        ("Lag-7 ACF", f"{float(acf[7]):.2f}" if len(acf) > 7 else "—"),
        ("Lag-30 ACF", f"{float(acf[30]):.2f}" if len(acf) > 30 else "—"),
        ("e-folding timescale", f"{e_fold:.0f} d" if np.isfinite(e_fold) else "> 30 d"),
    ]
    prose_7e = (
        "<p>How long does a bad day stay bad? The autocorrelation function "
        "of the per-cell hazard series, averaged across all hexes, gives "
        "the answer. Fast decay (e-folding ≲ 3 d) = each day is roughly "
        "independent; the hazard is event-driven. Slow decay (e-folding "
        "≳ 10 d) = the hazard has memory; today's reading is a strong "
        "predictor of next week's.</p>"
        "<p><b>Why it matters for EP</b>: persistence sets the "
        "<i>warning horizon</i>. A hazard with a 14-day e-folding gives "
        "you 2 weeks of useful lead time on operational mobilisation; one "
        "with a 1-day e-folding can only be planned at the climatological "
        "level. The lag-7 and lag-30 ACFs above directly map to the "
        "weekly and monthly forecast skill ceilings.</p>"
    )
    acf_html = (
        _synthesis_panel("7e. Temporal persistence (autocorrelation)",
                          kpis_7e, prose_7e)
        + '<div class="deeper">Deeper — autocorrelation function up to lag 30 d</div>'
        + _row(acf_fig)
    )

    # --- 7f: variance decomposition
    decomp = spatiotemporal_variance_decomposition(gold, hazard_col=col)
    decomp_fig = sviz.st_variance_donut(
        decomp,
        title=f"{spec.label} — V(H) split into spatial, temporal, residual",
    )
    kpis_7f = [
        ("Spatial share", f"{decomp['spatial']*100:.0f}%"),
        ("Temporal share", f"{decomp['temporal']*100:.0f}%"),
        ("Residual (space-time interaction)", f"{decomp['residual']*100:.0f}%"),
    ]
    if decomp["spatial"] > 0.5:
        verdict = (
            "The hazard is <b>spatially-locked</b>: some hexes are simply "
            "exposed and others aren't; managing the few worst hexes "
            "captures most of the risk."
        )
    elif decomp["temporal"] > 0.5:
        verdict = (
            "The hazard is <b>temporally-locked</b>: every hex sees the same "
            "story day-by-day; mitigation is timing-driven (when to act), "
            "not site-driven (where to act)."
        )
    else:
        verdict = (
            "The hazard is <b>interaction-driven</b>: which hexes are bad on "
            "which days depends on coupled physics — the right approach is "
            "spatio-temporal joint planning rather than spatial-only or "
            "temporal-only triage."
        )
    prose_7f = (
        f"<p>V(H) = V(spatial) + V(temporal) + V(residual) where the "
        f"residual carries the space-time interaction. The donut on the "
        f"right names which dimension is doing the work.</p>"
        f"<p><b>Diagnosis</b>: {verdict} <b>For the data scientist</b>: a "
        f"large residual is the signal that a separable additive model "
        f"(spatial-fixed + temporal-fixed) under-fits this hazard — you "
        f"want a tensor / multivariate Gaussian Process / convolutional "
        f"approach for the asset-condition layer.</p>"
    )
    decomp_html = (
        _synthesis_panel("7f. Spatio-temporal variance decomposition",
                          kpis_7f, prose_7f)
        + '<div class="deeper">Deeper — variance share donut</div>'
        + _row(decomp_fig)
    )

    return spatial_html + monthly_html + cond_html + rl_html + acf_html + decomp_html


#: Stands in for sections 5-7 on the two hazards that cannot be swept.
_NO_SENSITIVITY_PANEL = (
    '<p class="note"><b>No driver or uncertainty analysis for this hazard.</b> '
    "Snow Shedding and Line Slap are driven by <i>precursor builders</i> that "
    "synthesize their own forcing from the domain rather than reading the "
    "shared meteorology frame. Perturbing a met column therefore cannot reach "
    "them, so elasticities, response curves, Sobol indices and the "
    "Monte-Carlo ensemble would all be measuring nothing. The spatial, "
    "temporal and cumulative sections above are unaffected — they read the "
    "gold output directly. These two are also the only hazards without an "
    "analytical model to compare against.</p>"
)


def _validation_artifacts() -> dict[str, object]:
    """Read the measured validation results, or return what is missing.

    These files are written by the validation scripts and read here unchanged,
    so the figures on this dashboard are the figures that were measured rather
    than a re-run that might differ.
    """
    demo = Path(__file__).parent / "demo_outputs"
    out: dict[str, object] = {}
    for key, path in (
        ("drought_scores", demo / "drought_validation" / "scores.csv"),
        ("ice_scores", demo / "ice_validation" / "scores.csv"),
        ("corrosion_conformance", demo / "corrosion_validation" / "conformance.csv"),
    ):
        out[key] = pd.read_csv(path) if path.exists() else None
    for key, path in (
        ("drought_weights", demo / "drought_validation" / "fitted_weights.json"),
        ("corrosion_span", demo / "corrosion_validation" / "reachable_range.json"),
    ):
        out[key] = json.loads(path.read_text()) if path.exists() else None
    return out


def _skill_chart(scores: pd.DataFrame, label: str) -> go.Figure:
    """Model predictors against the trivial baselines they must beat."""
    frame = scores.sort_values("auc_pooled")
    figure = go.Figure()
    figure.add_bar(
        y=frame["predictor"], x=frame["auc_pooled"], orientation="h",
        marker_color=[
            "#c0663a" if bool(b) else "#2b5797" for b in frame["is_baseline"]
        ],
        text=[f"{v:.3f}" for v in frame["auc_pooled"]], textposition="outside",
    )
    figure.add_vline(x=0.5, line_dash="dash", line_color="#999",
                     annotation_text="no skill")
    figure.update_layout(
        title=f"{label} — measured skill<br><sub>orange = a trivial baseline "
              f"the model has to beat</sub>",
        xaxis_title="ROC-AUC", xaxis_range=[0.35, 1.02], height=380,
        margin={"l": 230, "r": 60, "t": 80}, template="plotly_white",
        showlegend=False,
    )
    return figure


def _weights_chart(fitted: dict) -> go.Figure:
    """Drought's hand-chosen weights against the ones fitted to outcomes."""
    hand = {"w_cwd_medium": 0.25, "w_spei_long": 0.20,
            "w_dryness_persistence": 0.20, "w_chronic": 0.15,
            "w_shrink_swell": 0.20}
    got = fitted["fitted_weights"]
    names = [k.replace("w_", "") for k in hand]
    figure = go.Figure()
    figure.add_bar(x=names, y=[hand[k] for k in hand], name="hand-chosen",
                   marker_color="#b0b7c3")
    figure.add_bar(x=names, y=[got[k] for k in hand], name="fitted to outcomes",
                   marker_color="#2b5797")
    figure.update_layout(
        title="Composite weights: hand-chosen against fitted"
              "<br><sub>fitted against observed D2+ onset; SPEI carries roughly "
              "double the hand weight. Out-of-fold gain +0.023 by year, "
              "+0.032 by state</sub>",
        yaxis_title="weight (sums to 1)", barmode="group", height=380,
        template="plotly_white", margin={"t": 95},
    )
    return figure


def _absolute_chart(
    spec: HazardSpec, gold: pd.DataFrame, column: str, unit: str,
) -> go.Figure:
    """One absolute quantity over time - a measurement, not a ranking."""
    values = pd.to_numeric(gold[column], errors="coerce")
    frame = gold.assign(_v=values).groupby("date")["_v"].mean().reset_index()
    figure = go.Figure()
    figure.add_scatter(x=frame["date"], y=frame["_v"], mode="lines",
                       line={"color": "#4c7a34"}, name=column)
    figure.update_layout(
        title=f"{column} ({unit}) — all-cell mean"
              f"<br><sub>ABSOLUTE: in physical units, comparable across runs, "
              f"unlike the index above</sub>",
        yaxis_title=unit, height=340, template="plotly_white",
        margin={"t": 85}, showlegend=False,
    )
    return figure


def _section8_validation(
    spec: HazardSpec, gold: pd.DataFrame, artifacts: dict,
) -> str:
    """Section 8: what this model has been shown to predict.

    Placed on every hazard page, including those with nothing to show,
    because the absence is the finding for those. A page that carried skill
    metrics only where they were flattering would be advertising.
    """
    badge = VALIDATION_BADGES[spec.validation]
    kpis: list[tuple[str, str]] = [("status", badge["text"])]
    figures: list[go.Figure] = []
    extra = ""

    if spec.key == "drought" and artifacts.get("drought_scores") is not None:
        scores = artifacts["drought_scores"]
        best = scores[~scores["is_baseline"]].iloc[0]
        kpis += [
            ("best AUC", f"{best['auc_pooled']:.3f}"),
            ("average precision", f"{best['ap_pooled']:.4f}"),
            ("events", "169 onsets"),
        ]
        figures.append(_skill_chart(scores, spec.label))
        if artifacts.get("drought_weights"):
            figures.append(_weights_chart(artifacts["drought_weights"]))
        extra = (
            "<p>Validated against US Drought Monitor D2+ <b>onset</b> - not "
            "presence, because the USDM is revised from the prior week's map so "
            "persistence would predict presence almost perfectly while carrying "
            "no physics. Folds held out by year AND by state, which is how the "
            "<b>California failure (AUC 0.551 against 0.78-0.88 elsewhere)</b> "
            "became visible: Californian drought is snowpack and water-supply "
            "driven across a wet season, which this model does not represent. "
            "It is also weakest in <b>2012, the largest drought in the "
            "sample</b>, because when everything goes dry at once there is less "
            "to discriminate.</p>"
        )
    elif spec.key == "ice" and artifacts.get("ice_scores") is not None:
        scores = artifacts["ice_scores"]
        kpis += [("best model AUC", "0.919"), ("baseline AUC", "0.934"),
                 ("events", "63 ice storms")]
        figures.append(_skill_chart(scores, spec.label))
        extra = (
            "<p>The absolute ice load out-discriminates the index, which is why "
            "exposing it was worth doing. But <code>precipitation x "
            "exp(-T^2/2s^2)</code> - two lines of arithmetic - scores 0.934 "
            "against the accretion model's 0.919, so <b>the physics is not "
            "earning its complexity for event detection</b>. Magnitude runs "
            "2-10x below reported accretion because daily surface met cannot "
            "see the warm nose aloft that defines freezing rain. Treat the load "
            "as ranking-quality, not design-quality.</p>"
        )
    elif spec.key == "corrosion":
        kpis += [("ISO 9223 conformance", "passes"),
                 ("expressible span", "8.1%"),
                 ("outcome validation", "none available")]
        span = artifacts.get("corrosion_span")
        if span:
            extra = (
                "<p>Conforms to ISO 9223:2012 exactly - all five of the "
                "standard's described environments land in its own category - "
                "which is agreement with a document, not with nature. Measured "
                "NADP deposition raised the expressible corrosivity span from "
                f"{span['pinned_fraction_of_span']:.1%} to "
                f"{span['measured_fraction_of_span']:.1%}, but NTN is "
                "<b>wet-deposition only</b> while sea salt and industrial SO2 "
                "arrive largely dry, so every category here is a <b>floor</b>. "
                "Public mass-loss data is not machine-readable at scale, so the "
                "rate has never been compared with an observed corrosion "
                "rate.</p>"
            )
    else:
        kpis += [("measured skill", "none"), ("events", "n/a")]
        extra = f"<p>{spec.validation_note}</p>"

    # The EXACT mathematics, where it exists. Every other equation on this
    # dashboard is a surrogate - the composite indices normalize against the
    # whole panel, which has no closed form - so these two standards-based
    # formulas are the only place the rendered equation IS the equation that
    # ran. Tests evaluate them against the production kernels to 1e-9.
    exact_cards = ""
    for model, baseline in exact_models_for(spec.key):
        exact_cards += (
            '<p class="note"><b>EXACT formula</b> — this is the production '
            'mathematics, not a simplification of it.</p>'
            + sviz.analytical_formula_card_html(model, baseline)
        )

    # Absolute quantities, wherever the model produces any.
    for column, unit in spec.absolute_cols:
        if column in gold.columns and pd.to_numeric(
            gold[column], errors="coerce",
        ).notna().any():
            figures.append(_absolute_chart(spec, gold, column, unit))

    panel = _synthesis_panel(
        "Validation — what this model has been shown to predict",
        kpis,
        "Every index on this page is a domain-relative min-max composite: it "
        "ranks cells within this run and is not a probability. "
        + (extra or f"<p>{spec.validation_note}</p>"),
    )
    rows = "".join(_row(f) for f in figures)
    return panel + exact_cards + rows


def add_surveyed_water(
    fig: go.Figure, surveyed: dict | None, hazard_key: str,
) -> bool:
    """Draw the surveyed hydrography on a map, for the hazards it bears on.

    Section 9 is where the terrain is explained; the section-2 choropleth is
    where a reader looks first, and "is the index high where the water
    actually is" is the question they bring to it. Rivers and NWI wetlands
    start hidden here as they do there, so the map is not buried under 110 000
    vertices on load.

    Gated on :data:`WATER_HAZARDS` rather than drawn everywhere: a lake on the
    galloping page would imply a relevance that is not there.

    Returns whether anything was drawn, so a caller can say so.
    """
    if not surveyed or hazard_key not in WATER_HAZARDS:
        return False
    add_hydrography_traces(fig, surveyed)
    return True


def render_hazard_page(
    spec, gold, ri, sens_ctx, ins, out_path: Path,
    terrain: pd.DataFrame | None = None,
    hydrography: pd.DataFrame | None = None,
    surveyed: dict | None = None,
) -> None:
    col = spec.index_col
    # Spatial figures
    chor = viz.choropleth(
        gold, value_col=col, aggregate="mean", color_scale=spec.color_scale,
        mapbox_style=BASEMAP,
        title=f"{spec.label} — mean over 365 days, clipped to RI", height=520,
    )
    add_state_outline(chor, ri)
    add_surveyed_water(chor, surveyed, spec.key)
    cube = space_time_cube(
        gold, value_col=col, color_scale=spec.color_scale,
        title=f"{spec.label} space-time cube (lon, lat, day → H)",
    )
    # Temporal figures
    conf = "confidence_score" if "confidence_score" in gold.columns else None
    ts = viz.time_series(
        gold, value_cols=[col], confidence_col=conf,
        title=f"{spec.label} — daily H ± uncertainty (all-cell mean)",
    )
    cumtot = cum.viz.cumulative_time_series(
        gold, hazard_col=col,
        title=f"{spec.label} — cumulative H(t) per-cell + median",
    )
    # Cumulative-exposure figures (no survival/damage)
    monthly_fig = monthly_accumulation_chart(spec, gold)
    window_fig = per_window_cumulative_chart(spec, gold)
    concentration_fig = cell_concentration_chart(spec, gold)
    exceedance_fig = exceedance_by_month_chart(spec, gold)
    dist = viz.distribution(
        gold, value_col=col, kind="hist",
        title=f"{spec.label} — distribution of daily H across hexes × days",
    )
    # Sensitivity figures. `sens_ctx` is None for the two support models -
    # Snow Shedding and Line Slap - whose precursor builders synthesize their
    # own forcing instead of consuming a met frame, so a met perturbation
    # cannot reach them and no driver sweep is meaningful. Sections 1-4 need
    # only the gold, so those hazards still get spatial, temporal and
    # cumulative pages; sections 5-7 are replaced by a panel saying why.
    s = sens_ctx
    has_sens = s is not None
    analytical_overlay_rows = []
    if not has_sens:
        tornado = sobol_fig = structural_fig = None
        curve_fig = surface_fig = violin = donut = None
        formula_html = ""
    if has_sens and s["analytical"] is not None:
        H0 = s["analytical"].evaluate(s["baseline"]) or 1e-12
        for p in s["analytical"].symbols:
            if p in s["baseline"]:
                try:
                    d = s["analytical"].evaluate_partial(p, s["baseline"])
                    analytical_overlay_rows.append({
                        "parameter": p,
                        "analytical_elasticity": (s["baseline"][p] / H0) * d,
                    })
                except Exception:
                    pass
    if has_sens:
        tornado = sviz.tornado_with_analytical_overlay(
            s["sens"], analytical_overlay_rows,
            title=f"{spec.label} — numerical vs analytical elasticities",
        )
        sobol_fig = sviz.sobol_bar_plot(
            s["sobol"], title=f"{spec.label} — Sobol indices",
        )
        structural_fig = (
            sviz.structural_ensemble_plot(
                s["structural"]["samples"],
                title=f"{spec.label} — structural-uncertainty ensemble",
            ) if s["structural"] else None
        )
        curve_fig = sviz.response_curve_plot(
            s["curves"], baseline_H=s["H0"],
            title=f"{spec.label} — response curves (top 3 drivers)",
        )
        surface_fig = sviz.response_surface_plot(
            s["surface"], color_scale=spec.color_scale,
            title=f"{spec.label} — H over top-2 drivers",
        )
        violin = sviz.uq_violin(
            s["mc"], baseline_H=s["H0"],
            title=f"{spec.label} — Monte-Carlo H distribution",
        )
        donut = sviz.variance_share_donut(
            s["shares"], title=f"{spec.label} — variance share",
        )
        formula_html = (
            sviz.analytical_formula_card_html(s["analytical"], s["baseline"], s["sens"])
            if s["analytical"] else "<p class='muted'>no analytical model for this hazard.</p>"
        )

    sec1 = (
        _overview_synthesis(spec, ins)
        + '<div class="deeper">Deeper — at-a-glance map</div>'
        + _row(chor)
    )
    sec2 = (
        _spatial_synthesis(spec, ins)
        + '<div class="deeper">Deeper — choropleth + space-time cube</div>'
        + _row(chor, cube)
    )
    sec3 = (
        _temporal_synthesis(spec, ins)
        + '<div class="deeper">Deeper — daily series + cumulative trajectory</div>'
        + _row(ts, cumtot)
    )
    sec4 = (
        _cumulative_synthesis(spec, ins)
        + '<div class="deeper">Deeper — monthly accumulation, per-window cumulatives, cell concentration, exceedance frequency</div>'
        + _row(monthly_fig, window_fig)
        + _row(concentration_fig, exceedance_fig)
        + _row(dist)
    )
    if has_sens:
        sec5 = (
            _drivers_synthesis(spec, ins, s)
            + '<div class="deeper">Deeper — canonical formula + symbolic ∂H/∂x + tornado</div>'
            + formula_html
            + _row(tornado)
        )
        sec6 = (
            _uq_synthesis(spec, s)
            + '<div class="deeper">Deeper — Sobol, response curves, response surface, MC, structural ensemble</div>'
            + _row(sobol_fig)
            + _row(curve_fig)
            + _row(surface_fig)
            + _row(violin, donut)
            + (_row(structural_fig) if structural_fig is not None else "")
        )
        sec7 = _section7_spatiotemporal(spec, gold, ins, s)
    else:
        sec5 = sec6 = sec7 = _NO_SENSITIVITY_PANEL

    # Section 8 does not depend on the sensitivity context, so it is built for
    # every hazard including the ones with no sensitivity run - and especially
    # for those with no measured skill, where the absence IS the finding.
    sec8 = _section8_validation(spec, gold, _validation_artifacts())
    # Section 9 — hazard draped over the measured DEM, with the hydrographic
    # classes as toggleable traces. Skipped rather than faked when the terrain
    # has not been built, because an empty 3D panel reads as "flat terrain".
    sec9 = (
        terrain_section(
            spec, gold, terrain, hydrography, row_html=_row, basemap=BASEMAP,
            outline=ri, surveyed=surveyed,
        )
        if terrain is not None and not terrain.empty
        else (
            '<div class="synth"><p>No 3D terrain panel: the measured terrain '
            "has not been built. Run <code>python -c \"import sys; "
            "sys.path.insert(0,'examples'); import terrain_overlays as t; "
            't.build_terrain(); t.build_hydrography()"</code> first.</p></div>'
        )
    )

    out_path.write_text(f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>RI year · {spec.label} · unified</title>
{offline.plotly_script_tag(offline=OFFLINE)}
{_styles()}<style>{_FORMULA_CSS}</style>
</head><body>
<header class="page">
  <p><a href="index.html">← Unified dashboard</a></p>
  <h1>{spec.label} · full-year unified view</h1>
{validation_banner()}
  <p class="note">
    <span class="badge">RI clipped</span>
    <span class="badge">H3 res-8 (~870 m hex)</span>
    <span class="badge">365 days</span>
    <span class="badge">exposure tracking (no survival)</span>
    <span class="badge">analytical ∂H/∂x</span>
    <span class="badge">Sobol</span>
    <span class="badge">structural UQ</span>
  </p>
</header>

<nav class="toc">
  <a href="#overview">1. Overview</a>
  <a href="#spatial">2. Spatial — where</a>
  <a href="#temporal">3. Temporal — when</a>
  <a href="#cumulative">4. Cumulative exposure</a>
  <a href="#drivers">5. Key drivers</a>
  <a href="#uq">6. Uncertainty</a>
  <a href="#advanced">7. Spatio-temporal advanced</a>
  <a href="#validation">8. Validation</a>
  <a href="#terrain3d">9. 3D terrain &amp; hydrography</a>
</nav>

<section id="overview"><h2>1. Overview</h2>{sec1}</section>
<section id="spatial"><h2>2. Spatial — where the hazard concentrates</h2>{sec2}</section>
<section id="temporal"><h2>3. Temporal — when risk propagates through the year</h2>{sec3}</section>
<section id="cumulative"><h2>4. Cumulative exposure (no survival or damage modelling)</h2>{sec4}</section>
<section id="drivers"><h2>5. Key drivers — analytical ∂H/∂x</h2>{sec5}</section>
<section id="uq"><h2>6. Uncertainty quantification</h2>{sec6}</section>
<section id="advanced"><h2>7. Spatio-temporal advanced modelling — for data scientists &amp; hazard specialists</h2>{sec7}</section>
<section id="validation"><h2>8. Validation — measured skill against observed outcomes</h2>{sec8}</section>
<section id="terrain3d">
  <h2>9. 3D terrain &amp; hydrography — the hazard on the ground it sits on</h2>
  {sec9}
</section>

</body></html>
""")


# ---------------------------------------------------------------------------
# Index
# ---------------------------------------------------------------------------
def render_index(out_dir: Path, golds, sens_per_hazard, all_ins) -> Path:
    compare = viz.multi_hazard_compare(
        {spec.label: golds[spec.key] for spec in HAZARDS if spec.key in golds},
        value_col_by_hazard={spec.label: spec.index_col
                              for spec in HAZARDS if spec.key in golds},
        title="Cross-hazard daily index across the year (all-cell mean)",
        height=520,
    )
    long_df = build_cross_hazard_matrix(
        {h: ctx["sens"] for h, ctx in sens_per_hazard.items() if not ctx["sens"].empty},
    )
    elast_heat = sviz.cross_hazard_heatmap(
        long_df, value="elasticity",
        title="Cross-hazard elasticity heatmap (numerical, RdBu)",
    )
    sobol_rows = []
    for hk, ctx in sens_per_hazard.items():
        for _, r in ctx["sobol"].iterrows():
            sobol_rows.append({"hazard": hk, "parameter": r["parameter"],
                               "source": r["source"], "elasticity": float(r["ST"]),
                               "share_pct": 0.0})
    sobol_heat = sviz.cross_hazard_heatmap(
        pd.DataFrame(sobol_rows), value="elasticity",
        title="Cross-hazard total-order Sobol Sₜ heatmap",
    )

    cards = []
    for spec in HAZARDS:
        if spec.key not in golds:
            continue
        gold = golds[spec.key]; col = spec.index_col
        cum_col = f"{col}_cumulative_total"
        # The two support models have no driver sweep - see the panel in
        # render_hazard_page - so the card shows what it can instead of
        # indexing a block that was never built.
        sens_ctx = sens_per_hazard.get(spec.key)
        sens = sens_ctx["sens"] if sens_ctx is not None else None
        ins = all_ins[spec.key]
        top = sens.iloc[0] if sens is not None and not sens.empty else None
        if top is not None:
            line = (
                f"top driver: {top['parameter']} · "
                f"elasticity {top['elasticity']:.2f}"
            )
        elif sens_ctx is None:
            line = "precursor-driven · no met driver sweep"
        else:
            line = "—"
        cards.append(
            f'<a class="card" href="{spec.key}.html">'
            f'<div class="ck">{spec.label}</div>'
            f'<div class="cv">peak H {ins["daily_peak"]:.2f} · '
            f'cum max {float(gold[cum_col].max()):.2f} · '
            f'hot zone {ins["hot_share"]*100:.0f}%</div>'
            f'<div class="cm">{line}</div>'
            f'</a>'
        )

    p = out_dir / "index.html"
    p.write_text(f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>hzrd · RI · unified year dashboard</title>
{offline.plotly_script_tag(offline=OFFLINE)}
{_styles()}<style>{_FORMULA_CSS}</style>
</head><body>
<header class="page">
  <h1>Rhode Island · unified hazard dashboard</h1>
  <p class="note">365 days · full state · 16 hazard models · cumulative exposure ·
  analytical ∂H/∂x · Sobol · structural UQ. Every section opens with an
  actuary-voice synthesis written for business users, followed by deeper
  technical material.</p>
  {validation_banner()}
</header>

<div class="banner">
  <h2>What's in this dashboard</h2>
  <p>Each per-hazard page has 6 sections, each opening with a business-user
  synthesis (KPI tiles + 2 paragraphs) followed by deeper charts:
    <span class="badge">Overview</span>
    <span class="badge">Spatial — where</span>
    <span class="badge">Temporal — when</span>
    <span class="badge">Cumulative exposure</span>
    <span class="badge">Key drivers (∂H/∂x)</span>
    <span class="badge">Uncertainty (Sobol + structural)</span>
  </p>
  <p>Survival modelling (S(t), F(t), time-to-threshold, Miner / ISO damage)
  is intentionally <i>not</i> surfaced here — those belong with asset-
  condition modelling (out of scope for this dashboard).</p>
  <p>This is the canonical demo. <code>state_runner --days 365</code> produces
  the same gold parquets from real gridMET 4 km daily met. Met here is
  synthesized to gridMET shape for determinism, but <b>terrain, soils, land
  cover and conductor are measured</b> - 3DEP elevation and slope, SSURGO
  texture and hydrologic soil group, NLCD class / canopy / impervious, HIFLD
  line bearing - wherever a reader reaches a cell.</p>
</div>

<section><h2>Cross-hazard daily comparison</h2>
{compare.to_html(full_html=False, include_plotlyjs=False)}</section>
<section><h2>Cross-hazard elasticity heatmap</h2>
{elast_heat.to_html(full_html=False, include_plotlyjs=False)}</section>
<section><h2>Cross-hazard total-order Sobol Sₜ heatmap</h2>
{sobol_heat.to_html(full_html=False, include_plotlyjs=False)}</section>
<section><h2>Per-hazard unified pages</h2>
<div class="grid">{"".join(cards)}</div></section>
</body></html>
""")
    return p


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> int:
    if not GOLD_SRC.exists():
        print(f"ERROR: gold parquets not found at {GOLD_SRC}.")
        print("Run examples/render_ri_year_cumulative_dashboard.py first.")
        return 1
    OUT.mkdir(parents=True, exist_ok=True)
    print("Loading RI polygon..."); ri = load_ri_polygon()
    print("Loading year-long gold parquets..."); golds = {}; all_ins = {}
    for spec in HAZARDS:
        src = GOLD_SRC / f"{spec.key}.parquet"
        if not src.exists(): continue
        gold = filter_to_polygon(pd.read_parquet(src), ri)
        golds[spec.key] = gold
        all_ins[spec.key] = compute_insights(spec, gold)
        print(f"  {spec.label}: {len(gold):,} rows, {gold['h3_index_res9'].nunique()} cells")
    print("\nRunning sensitivity blocks..."); sens_per_hazard = {}
    for spec in HAZARDS:
        if spec.key not in RUNNERS or spec.key not in golds: continue
        print(f"  {spec.label}...")
        sens_per_hazard[spec.key] = _run_sensitivity(spec)
    # Built once for every page: the DEM read is the expensive part and the
    # terrain does not change between hazards.
    print("\nMeasuring terrain and hydrography (cached after the first run)...")
    try:
        terrain = build_terrain()
        hydrography = build_hydrography()
        surveyed = build_surveyed_hydrography()
        print(
            f"  terrain {len(terrain)} cells, hydrography {len(hydrography)} "
            f"cells, surveyed {sum(len(v.get('features', [])) for v in surveyed.values())} "
            f"features in {len(surveyed)} themes",
        )
    except Exception as exc:
        # Never fatal, for the same reason the terrain layer in state_runner is
        # not: a run with no cache and no network must still produce the other
        # eight sections.
        print(f"  terrain unavailable ({type(exc).__name__}: {exc}); "
              "section 9 will say so")
        terrain = hydrography = pd.DataFrame()
        surveyed = {}
    print("\nRendering per-hazard unified pages...")
    for spec in HAZARDS:
        if spec.key not in golds: continue
        render_hazard_page(
            spec, golds[spec.key], ri, sens_per_hazard.get(spec.key),
            all_ins[spec.key], OUT / f"{spec.key}.html",
            terrain=terrain, hydrography=hydrography, surveyed=surveyed,
        )
        print(f"  rendered {spec.label}")
    print("\nRendering unified index...")
    index = render_index(OUT, golds, sens_per_hazard, all_ins)
    print(f"\nOpen: file://{index.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
