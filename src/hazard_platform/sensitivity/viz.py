"""Plotly visualizations for the Key Drivers analysis."""

from __future__ import annotations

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
