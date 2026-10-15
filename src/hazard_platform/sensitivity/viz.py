"""Plotly visualizations for the Key Drivers analysis."""

from __future__ import annotations

import html as _html

import numpy as np
import pandas as pd
import plotly.graph_objects as go


def _source_color(source: str) -> str:
    return {
        "met": "#2b5797",
        "support": "#117a3a",
        "chem": "#aa4d00",
        "foundation.hydrology": "#1f7a8c",
        "foundation.energy_balance": "#aa4d00",
        "foundation.moisture": "#117a3a",
        "foundation.phase": "#5a2a82",
        "foundation.terrain": "#7a4a00",
        "foundation.soil_state": "#3d5a80",
    }.get(source, "#444")


# ---------------------------------------------------------------------------
# Tornado plot — elasticities ranked
# ---------------------------------------------------------------------------
def tornado_plot(
    sens: pd.DataFrame, *, title: str | None = None, height: int = 480,
) -> go.Figure:
    """Horizontal bar chart of elasticities, sorted by absolute magnitude."""
    if sens.empty:
        return go.Figure(layout={"title": title or "No drivers"})
    d = sens.sort_values("elasticity", key=lambda s: s.abs())
    colors = [_source_color(s) for s in d["source"]]
    customdata = np.column_stack(
        [
            d["share_pct"].astype(float).round(1).to_numpy(),
            d["dH_dx"].astype(float).round(4).to_numpy(),
            d["source"].astype(str).to_numpy(),
            d["units"].astype(str).to_numpy(),
        ]
    )
    fig = go.Figure(
        go.Bar(
            y=d["parameter"], x=d["elasticity"],
            orientation="h",
            marker_color=colors,
            customdata=customdata,
            hovertemplate=(
                "<b>%{y}</b><br>"
                "elasticity: %{x:.3f}<br>"
                "share: %{customdata[0]:.1f}%<br>"
                "dH/dx: %{customdata[1]:.4f}<br>"
                "source: %{customdata[2]}<br>"
                "units: %{customdata[3]}"
                "<extra></extra>"
            ),
        )
    )
    fig.add_vline(x=0, line_width=1, line_color="#888")
    fig.update_layout(
        title=title or "Key drivers — elasticity",
        xaxis_title="Elasticity  ( ∂H/∂x · x/H )",
        yaxis_title="",
        height=height,
        margin=dict(l=160, r=20, t=60, b=40),
        template="plotly_white",
    )
    return fig


# ---------------------------------------------------------------------------
# Response curves — 1D sweep
# ---------------------------------------------------------------------------
def response_curve_plot(
    curves: dict[str, pd.DataFrame], *, baseline_H: float | None = None,
    title: str | None = None, height: int = 460,
) -> go.Figure:
    """Overlay multiple parameter sweeps on a single H axis."""
    fig = go.Figure()
    for name, df in curves.items():
        units = df["units"].iloc[0] if "units" in df.columns and len(df) else ""
        fig.add_trace(
            go.Scatter(
                x=df["x"], y=df["H"], mode="lines+markers",
                name=f"{name} ({units})",
                hovertemplate=f"{name} = %{{x:.3g}} {units}<br>H = %{{y:.3g}}<extra></extra>",
            )
        )
    if baseline_H is not None:
        fig.add_hline(
            y=baseline_H, line_dash="dot", line_color="#888",
            annotation_text=f"baseline H = {baseline_H:.3g}",
            annotation_position="bottom right",
        )
    fig.update_layout(
        title=title or "Response curves — H vs parameter",
        xaxis_title="Parameter value",
        yaxis_title="Hazard output H",
        height=height, template="plotly_white",
        margin=dict(l=60, r=20, t=60, b=50),
    )
    return fig


# ---------------------------------------------------------------------------
# Response surface — 2D contour
# ---------------------------------------------------------------------------
def response_surface_plot(
    surface: pd.DataFrame, *, color_scale: str = "Viridis",
    title: str | None = None, height: int = 520,
) -> go.Figure:
    """2D contour of H over (p1, p2)."""
    if surface.empty:
        return go.Figure(layout={"title": title or "no surface"})
    p1_name = surface["p1_name"].iloc[0]
    p2_name = surface["p2_name"].iloc[0]
    pivot = surface.pivot(index="p2", columns="p1", values="H")
    fig = go.Figure(
        go.Contour(
            x=pivot.columns.to_numpy(),
            y=pivot.index.to_numpy(),
            z=pivot.values,
            colorscale=color_scale,
            colorbar=dict(title="H"),
            contours=dict(showlabels=True),
        )
    )
    fig.update_layout(
        title=title or f"H vs ({p1_name}, {p2_name})",
        xaxis_title=p1_name,
        yaxis_title=p2_name,
        height=height, template="plotly_white",
        margin=dict(l=60, r=20, t=60, b=50),
    )
    return fig


# ---------------------------------------------------------------------------
# UQ — output distribution
# ---------------------------------------------------------------------------
def uq_violin(
    samples: pd.DataFrame, *, baseline_H: float | None = None,
    title: str | None = None, height: int = 380,
) -> go.Figure:
    """Violin / box / histogram for the Monte-Carlo H distribution."""
    if samples.empty or "H" not in samples.columns:
        return go.Figure(layout={"title": title or "no samples"})
    fig = go.Figure()
    fig.add_trace(
        go.Violin(
            y=samples["H"], box_visible=True, meanline_visible=True,
            line_color="#2b5797", fillcolor="rgba(43,87,151,.25)",
            name="H samples", points="outliers",
        )
    )
    if baseline_H is not None:
        fig.add_hline(
            y=baseline_H, line_dash="dot", line_color="#aa4d00",
            annotation_text=f"baseline H = {baseline_H:.3g}",
            annotation_position="top right",
        )
    fig.update_layout(
        title=title or "Uncertainty distribution of H",
        yaxis_title="H",
        height=height, template="plotly_white",
        showlegend=False,
        margin=dict(l=60, r=20, t=60, b=40),
    )
    return fig


# ---------------------------------------------------------------------------
# Variance share donut
# ---------------------------------------------------------------------------
def variance_share_donut(
    shares: pd.DataFrame, *, title: str | None = None, height: int = 380,
) -> go.Figure:
    """Donut chart of one-at-a-time variance shares."""
    if shares.empty:
        return go.Figure(layout={"title": title or "no shares"})
    colors = [_source_color(s) for s in shares["source"]]
    fig = go.Figure(
        go.Pie(
            labels=shares["parameter"], values=shares["share_pct"],
            hole=0.55, marker_colors=colors,
            hovertemplate="<b>%{label}</b><br>variance share: %{value:.1f}%<extra></extra>",
            textinfo="label+percent",
        )
    )
    fig.update_layout(
        title=title or "Variance share — output uncertainty",
        height=height, template="plotly_white",
        margin=dict(l=20, r=20, t=60, b=20),
    )
    return fig


# ---------------------------------------------------------------------------
# Cross-hazard sensitivity heatmap
# ---------------------------------------------------------------------------
def cross_hazard_heatmap(
    long_df: pd.DataFrame, *, value: str = "elasticity",
    title: str | None = None, height: int = 520,
) -> go.Figure:
    """Hazards × parameters heatmap of elasticity or share_pct."""
    if long_df.empty:
        return go.Figure(layout={"title": title or "no data"})
    pivot = long_df.pivot_table(
        index="parameter", columns="hazard", values=value, aggfunc="mean",
    ).fillna(0.0)
    cmax = float(np.nanmax(np.abs(pivot.values))) or 1.0
    fig = go.Figure(
        go.Heatmap(
            z=pivot.values, x=pivot.columns, y=pivot.index,
            colorscale="RdBu", zmid=0, zmin=-cmax, zmax=cmax,
            colorbar=dict(title=value),
            hovertemplate=(
                "hazard %{x}<br>parameter %{y}<br>"
                + value + " %{z:.3f}<extra></extra>"
            ),
        )
    )
    fig.update_layout(
        title=title or f"Cross-hazard {value} heatmap",
        height=height, template="plotly_white",
        margin=dict(l=200, r=20, t=60, b=80),
    )
    return fig


# ---------------------------------------------------------------------------
# Analytical formula card (LaTeX panel + numerical comparison table)
# ---------------------------------------------------------------------------
def analytical_formula_card_html(
    model, baseline: dict, numerical_sens: pd.DataFrame | None = None,
) -> str:
    """A dedicated HTML panel rendering the canonical sympy formula in LaTeX,
    a tidy table of symbolic partials and their analytical vs numerical
    derivative values, and a model description.

    Returned as an HTML string for embedding inside the dashboard page.

    The equations are **presentation MathML**, generated from the sympy
    expressions. They were ``$$...$$`` LaTeX typeset by MathJax from a CDN
    until the dashboards were made self-contained, at which point the CDN
    went away and the cards rendered their own source instead. MathML needs
    no typesetter, so the page carries no script for this at all.

    The LaTeX is kept as each element's ``title``, so it is still one hover
    away for anyone copying a formula into a paper, and it is what a browser
    without MathML support falls back to showing.
    """
    H0 = model.evaluate({k: float(v) for k, v in baseline.items()
                         if k in model.symbols})
    rows_html = []
    num_by_param = (
        numerical_sens.set_index("parameter")[["dH_dx", "elasticity"]]
        if numerical_sens is not None and not numerical_sens.empty else None
    )
    for pname in model.symbols:
        if pname not in baseline:
            continue
        try:
            d_ana = model.evaluate_partial(pname, baseline)
            partial_tex = model.partial_latex(pname)
            partial_html = model.partial_mathml(pname)
        except Exception:
            d_ana, partial_tex, partial_html = float("nan"), "", ""
        if num_by_param is not None and pname in num_by_param.index:
            d_num = float(num_by_param.loc[pname, "dH_dx"])
            elast = float(num_by_param.loc[pname, "elasticity"])
        else:
            d_num, elast = float("nan"), float("nan")
        rows_html.append(
            "<tr>"
            f"<td>{_html.escape(pname)}</td>"
            f"<td title=\"{_html.escape(partial_tex)}\">{partial_html}</td>"
            f"<td class='num'>{d_ana: .4f}</td>"
            f"<td class='num'>{d_num: .4f}</td>"
            f"<td class='num'>{elast: .4f}</td>"
            "</tr>"
        )
    table_rows = "\n".join(rows_html)
    formula_tex = model.formula_latex()
    formula_html = model.formula_mathml()
    return f"""
<div class="formula-card">
  <h3>Canonical formulation</h3>
  <div class="formula" title="{_html.escape(formula_tex)}">{formula_html}</div>
  <p class="muted">{_html.escape(model.description)}</p>
  <p>Baseline H = <b>{H0:.4f}</b> · derivatives evaluated at the baseline parameter values.</p>
  <table class="dt">
    <thead><tr>
      <th>Parameter</th><th>∂H/∂x (symbolic)</th>
      <th>Analytical ∂H/∂x</th><th>Numerical ∂H/∂x</th>
      <th>Numerical elasticity</th>
    </tr></thead>
    <tbody>{table_rows}</tbody>
  </table>
</div>
"""


# ---------------------------------------------------------------------------
# Sobol bar plot — first-order vs total-order indices
# ---------------------------------------------------------------------------
def sobol_bar_plot(
    sobol_df: pd.DataFrame, *, title: str | None = None, height: int = 520,
) -> go.Figure:
    """Side-by-side S₁ and Sₜ bars per parameter; the gap is interaction strength."""
    if sobol_df.empty:
        return go.Figure(layout={"title": title or "no Sobol data"})
    d = sobol_df.sort_values("ST")
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            y=d["parameter"], x=d["S1"], orientation="h",
            name="First-order S₁  (main effect alone)",
            marker_color="#2b5797",
            hovertemplate="<b>%{y}</b><br>S₁ = %{x:.3f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            y=d["parameter"], x=d["interaction"], orientation="h",
            name="Interaction (Sₜ − S₁)",
            marker_color="#aa4d00", base=d["S1"],
            hovertemplate="<b>%{y}</b><br>interaction = %{x:.3f}<extra></extra>",
        )
    )
    fig.add_vline(x=0, line_width=1, line_color="#888")
    fig.update_layout(
        title=title or "Sobol indices — variance decomposition",
        xaxis_title="Variance share (0 → 1)",
        yaxis_title="",
        barmode="stack",
        height=height, template="plotly_white",
        legend=dict(orientation="h", y=1.08),
        margin=dict(l=180, r=20, t=80, b=50),
    )
    return fig


# ---------------------------------------------------------------------------
# Structural-uncertainty ensemble — overlaid distributions per variant
# ---------------------------------------------------------------------------
def structural_ensemble_plot(
    samples: pd.DataFrame, *, title: str | None = None, height: int = 460,
) -> go.Figure:
    """Per-variant violin distributions overlaid for direct visual comparison."""
    if samples.empty:
        return go.Figure(layout={"title": title or "no ensemble"})
    fig = go.Figure()
    palette = ["#2b5797", "#aa4d00", "#117a3a", "#5a2a82", "#7a4a00"]
    for i, (variant, sub) in enumerate(samples.groupby("variant")):
        fig.add_trace(
            go.Violin(
                y=sub["H"].dropna(),
                name=variant,
                box_visible=True, meanline_visible=True,
                line_color=palette[i % len(palette)],
                fillcolor=palette[i % len(palette)],
                opacity=0.45, points=False,
            )
        )
    fig.update_layout(
        title=title or "Structural-uncertainty ensemble (per kernel variant)",
        yaxis_title="H",
        height=height, template="plotly_white",
        margin=dict(l=60, r=20, t=60, b=80),
    )
    return fig


def structural_summary_table_html(summary: pd.DataFrame) -> str:
    """Tidy HTML for the per-variant mean/std/percentiles."""
    if summary.empty:
        return "<p class='muted'>no structural ensemble data.</p>"
    df = summary.round(4)
    return df.to_html(index=False, classes="dt", border=0, justify="left")


# ---------------------------------------------------------------------------
# Tornado with analytical overlay (numerical bars + analytical markers)
# ---------------------------------------------------------------------------
def tornado_with_analytical_overlay(
    sens: pd.DataFrame, analytical_rows: list[dict],
    *, title: str | None = None, height: int = 520,
) -> go.Figure:
    """Numerical-elasticity bars plus analytical-elasticity dot markers."""
    if sens.empty:
        return go.Figure(layout={"title": title or "no drivers"})
    d = sens.sort_values("elasticity", key=lambda s: s.abs())
    colors = [_source_color(s) for s in d["source"]]
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            y=d["parameter"], x=d["elasticity"], orientation="h",
            marker_color=colors, opacity=0.85,
            name="Numerical elasticity",
            hovertemplate="<b>%{y}</b><br>num elasticity %{x:.3f}<extra></extra>",
        )
    )
    by_param = {r["parameter"]: r for r in analytical_rows}
    ana_xs, ana_ys = [], []
    for pname in d["parameter"]:
        r = by_param.get(pname)
        if r is not None and np.isfinite(r.get("analytical_elasticity", float("nan"))):
            ana_xs.append(r["analytical_elasticity"]); ana_ys.append(pname)
    if ana_xs:
        fig.add_trace(
            go.Scatter(
                x=ana_xs, y=ana_ys, mode="markers",
                marker=dict(symbol="diamond", size=14,
                            color="#fff", line=dict(width=2, color="#222")),
                name="Analytical elasticity (symbolic)",
                hovertemplate="<b>%{y}</b><br>analytical elasticity %{x:.3f}<extra></extra>",
            )
        )
    fig.add_vline(x=0, line_width=1, line_color="#888")
    fig.update_layout(
        title=title or "Numerical vs analytical elasticity",
        xaxis_title="Elasticity  ( ∂H/∂x · x/H )",
        yaxis_title="",
        height=height, template="plotly_white",
        legend=dict(orientation="h", y=1.05),
        margin=dict(l=180, r=20, t=80, b=50),
    )
    return fig


# ---------------------------------------------------------------------------
# Section 7 — Advanced spatio-temporal viz
# ---------------------------------------------------------------------------

def spatial_sensitivity_choropleth(
    sens_df: pd.DataFrame,
    *,
    driver: str,
    title: str | None = None,
    color_scale: str = "RdBu",
    height: int = 480,
) -> go.Figure:
    """Per-cell sensitivity (Pearson r) of one driver, rendered as an H3 choropleth.

    ``sens_df`` must come from :func:`spatiotemporal.per_cell_pearson_sensitivity`
    (columns: cell, r, centroid_lat, centroid_lon).
    """
    if sens_df.empty:
        return go.Figure(layout={"title": title or "no spatial sensitivity"})
    # Build a GeoJSON of the H3 cells.
    try:
        from hazard_platform.viz.interactive import h3_cells_to_geojson
        geojson = h3_cells_to_geojson(sens_df["h3_index_res9"].tolist())
        fig = go.Figure(
            go.Choroplethmapbox(
                geojson=geojson,
                locations=sens_df["h3_index_res9"],
                z=sens_df["r"], zmin=-1, zmax=1,
                colorscale=color_scale,
                colorbar=dict(title="Pearson r"),
                marker_opacity=0.75, marker_line_width=0,
            )
        )
        center = dict(
            lat=float(sens_df["centroid_lat"].mean()),
            lon=float(sens_df["centroid_lon"].mean()),
        )
        fig.update_layout(
            mapbox=dict(style="carto-positron", center=center, zoom=8),
            title=title or f"Per-cell sensitivity (Pearson r) for {driver}",
            height=height,
            margin=dict(l=0, r=0, t=50, b=0),
        )
        return fig
    except Exception:
        # Fall back to a scatter map if the geojson conversion fails.
        return go.Figure(
            go.Scattermapbox(
                lat=sens_df["centroid_lat"], lon=sens_df["centroid_lon"],
                mode="markers",
                marker=dict(size=10, color=sens_df["r"], colorscale=color_scale,
                            cmin=-1, cmax=1, colorbar=dict(title="Pearson r")),
                hovertemplate="r = %{marker.color:.3f}<extra></extra>",
            ),
            layout=dict(
                mapbox=dict(style="carto-positron", zoom=8,
                            center=dict(lat=float(sens_df['centroid_lat'].mean()),
                                        lon=float(sens_df['centroid_lon'].mean()))),
                title=title or f"Per-cell sensitivity for {driver}",
                height=height,
                margin=dict(l=0, r=0, t=50, b=0),
            ),
        )


def monthly_elasticity_heatmap(
    monthly: pd.DataFrame,
    *,
    title: str | None = None,
    height: int = 460,
) -> go.Figure:
    """Drivers × month heatmap of elasticity (diverging at 0)."""
    if monthly.empty:
        return go.Figure(layout={"title": title or "no monthly data"})
    pivot = monthly.pivot_table(
        index="driver", columns="month", values="elasticity", aggfunc="mean",
    )
    if pivot.size == 0 or pivot.isna().all().all():
        return go.Figure(layout={"title": title or "no monthly elasticity"})
    months_int = sorted(pivot.columns.tolist())
    pivot = pivot.reindex(columns=months_int)
    import calendar
    month_labels = [calendar.month_abbr[m] for m in months_int]
    arr = np.asarray(pivot.values, dtype=np.float64)
    finite = arr[np.isfinite(arr)]
    cmax = float(np.max(np.abs(finite))) if finite.size else 1.0
    if cmax <= 0:
        cmax = 1.0
    fig = go.Figure(
        go.Heatmap(
            z=pivot.values, x=month_labels, y=pivot.index,
            colorscale="RdBu", zmid=0, zmin=-cmax, zmax=cmax,
            colorbar=dict(title="Elasticity"),
            hovertemplate=(
                "month %{x}<br>driver %{y}<br>"
                "elasticity %{z:.3f}<extra></extra>"
            ),
        )
    )
    fig.update_layout(
        title=title or "Driver elasticity by calendar month",
        xaxis_title="Month", yaxis_title="Driver",
        height=height, template="plotly_white",
        margin=dict(l=180, r=20, t=60, b=50),
    )
    return fig


def conditional_sensitivity_bars(
    cond: pd.DataFrame,
    *,
    title: str | None = None,
    height: int = 440,
) -> go.Figure:
    """Grouped bars of elasticity per (driver, regime-quartile)."""
    if cond.empty:
        return go.Figure(layout={"title": title or "no conditional data"})
    drivers = cond["driver"].unique().tolist()
    fig = go.Figure()
    palette = ["#2b5797", "#117a3a", "#aa4d00", "#5a2a82"]
    for i, drv in enumerate(drivers):
        sub = cond[cond["driver"] == drv].sort_values("regime")
        fig.add_trace(
            go.Bar(
                x=sub["regime"], y=sub["elasticity"], name=drv,
                marker_color=palette[i % len(palette)],
                hovertemplate=(
                    f"<b>{drv}</b><br>"
                    "regime %{x}<br>elasticity %{y:.3f}"
                    "<extra></extra>"
                ),
            )
        )
    fig.update_layout(
        title=title or "Conditional elasticity by driver-quartile regime",
        xaxis_title="Driver quartile (Q1 = lowest values, Q4 = highest)",
        yaxis_title="Elasticity within regime",
        height=height, template="plotly_white",
        barmode="group",
        legend=dict(orientation="h", y=1.12),
        margin=dict(l=70, r=20, t=80, b=50),
    )
    fig.add_hline(y=0, line_width=1, line_color="#888")
    return fig


def return_level_plot(
    fit, levels: pd.DataFrame,
    *,
    title: str | None = None,
    height: int = 420,
) -> go.Figure:
    """Return-level curve x_T vs T on a log-x axis."""
    if levels.empty or not np.isfinite(levels["return_level"]).any():
        return go.Figure(layout={"title": title or "no GPD fit"})
    fig = go.Figure(
        go.Scatter(
            x=levels["return_period_years"], y=levels["return_level"],
            mode="lines+markers",
            line=dict(width=3, color="#aa4d00"),
            marker=dict(size=10),
            hovertemplate="<b>%{x:.0f}-yr return</b><br>level %{y:.3f}<extra></extra>",
        )
    )
    fig.add_hline(
        y=fit.threshold, line_dash="dot", line_color="#888",
        annotation_text=f"POT threshold u = {fit.threshold:.3f}",
        annotation_position="bottom right",
    )
    subtitle = (
        f"GPD fit: shape ξ = {fit.shape:.3f}, scale σ = {fit.scale:.3f}, "
        f"rate ζ_u = {fit.rate:.3f}  ({fit.n_exceedances} exceedances of {fit.n_total} obs)"
    )
    fig.update_layout(
        title=title or "Return-level curve (POT + GPD)",
        xaxis=dict(title="Return period (years)", type="log"),
        yaxis_title="Return level x_T",
        height=height, template="plotly_white",
        margin=dict(l=60, r=20, t=70, b=50),
        annotations=[dict(
            x=0.0, y=1.12, xref="paper", yref="paper",
            text=subtitle, showarrow=False, align="left",
            font=dict(size=11, color="#666"),
        )],
    )
    return fig


def acf_plot(
    acf: np.ndarray, e_fold: float,
    *,
    title: str | None = None,
    height: int = 360,
) -> go.Figure:
    """Bar plot of the autocorrelation function with the 1/e marker."""
    lags = np.arange(len(acf))
    fig = go.Figure(
        go.Bar(
            x=lags, y=acf, marker_color="#2b5797",
            hovertemplate="lag %{x} d<br>ACF %{y:.3f}<extra></extra>",
        )
    )
    fig.add_hline(y=1 / np.e, line_dash="dot", line_color="#aa4d00",
                  annotation_text="1/e ≈ 0.368", annotation_position="top right")
    if np.isfinite(e_fold):
        fig.add_vline(x=e_fold, line_dash="dot", line_color="#117a3a",
                      annotation_text=f"e-folding = {e_fold:.0f} d",
                      annotation_position="top right")
    fig.update_layout(
        title=title or "Autocorrelation function — temporal persistence",
        xaxis_title="Lag (days)", yaxis_title="ACF",
        yaxis=dict(range=[-0.1, 1.05]),
        height=height, template="plotly_white",
        margin=dict(l=60, r=20, t=60, b=50),
    )
    return fig


def st_variance_donut(
    decomp: dict,
    *,
    title: str | None = None,
    height: int = 360,
) -> go.Figure:
    """Donut of spatial / temporal / residual variance shares."""
    labels = ["Spatial (cell)", "Temporal (day)", "Residual"]
    vals = [decomp.get("spatial", 0.0),
            decomp.get("temporal", 0.0),
            decomp.get("residual", 0.0)]
    fig = go.Figure(
        go.Pie(
            labels=labels, values=vals, hole=0.55,
            marker_colors=["#2b5797", "#aa4d00", "#888"],
            textinfo="label+percent",
            hovertemplate="<b>%{label}</b><br>share %{value:.1%}<extra></extra>",
        )
    )
    fig.update_layout(
        title=title or "Spatio-temporal variance decomposition",
        height=height, template="plotly_white",
        margin=dict(l=20, r=20, t=60, b=20),
    )
    return fig
