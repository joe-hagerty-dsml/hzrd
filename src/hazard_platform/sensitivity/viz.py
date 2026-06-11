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
    MathJax is loaded by the dashboard <head> so the ``$$...$$`` blocks
    render as proper equations.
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
        except Exception:
            d_ana, partial_tex = float("nan"), ""
        if num_by_param is not None and pname in num_by_param.index:
            d_num = float(num_by_param.loc[pname, "dH_dx"])
            elast = float(num_by_param.loc[pname, "elasticity"])
        else:
            d_num, elast = float("nan"), float("nan")
        rows_html.append(
            "<tr>"
            f"<td>{_html.escape(pname)}</td>"
            f"<td>$$ {partial_tex} $$</td>"
            f"<td class='num'>{d_ana: .4f}</td>"
            f"<td class='num'>{d_num: .4f}</td>"
            f"<td class='num'>{elast: .4f}</td>"
            "</tr>"
        )
    table_rows = "\n".join(rows_html)
    formula_tex = model.formula_latex()
    return f"""
<div class="formula-card">
  <h3>Canonical formulation</h3>
  <div class="formula">$$ {formula_tex} $$</div>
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
