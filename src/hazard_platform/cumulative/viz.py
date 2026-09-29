"""Plotly viz tuned to the cumulative-hazard outputs."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go


def cumulative_time_series(
    gold: pd.DataFrame, *, hazard_col: str,
    cell_col: str = "h3_index_res9",
    date_col: str = "date",
    cumulative_total_col: str | None = None,
    title: str | None = None,
    height: int = 460,
    n_traces: int = 50,
) -> go.Figure:
    """One line per (sampled) cell of the cumulative hazard over time.

    Shows the within-state spread of cumulative accumulation. Light grey
    lines for every sampled cell + a heavy median line on top, so the
    user sees both the envelope and the central tendency.
    """
    cum_col = cumulative_total_col or f"{hazard_col}_cumulative_total"
    if cum_col not in gold.columns:
        return go.Figure(layout={"title": title or "cumulative column missing"})
    d = gold.copy()
    d[date_col] = pd.to_datetime(d[date_col])
    cells = d[cell_col].drop_duplicates()
    if len(cells) > n_traces:
        cells = cells.sample(n_traces, random_state=0)
    fig = go.Figure()
    for cell in cells:
        sub = d[d[cell_col] == cell].sort_values(date_col)
        fig.add_trace(
            go.Scatter(
                x=sub[date_col], y=sub[cum_col], mode="lines",
                line=dict(width=1, color="rgba(43,87,151,.18)"),
                hoverinfo="skip", showlegend=False,
            )
        )
    median = d.groupby(date_col)[cum_col].median()
    fig.add_trace(
        go.Scatter(
            x=median.index, y=median.values, mode="lines",
            line=dict(width=3, color="#aa4d00"),
            name="cross-cell median",
        )
    )
    fig.update_layout(
        title=title or f"{hazard_col} — cumulative hazard over time",
        xaxis_title="Date", yaxis_title="Cumulative H",
        height=height, template="plotly_white",
        margin=dict(l=60, r=20, t=60, b=50),
    )
    return fig


def survival_curve_plot(
    gold: pd.DataFrame, *, hazard_col: str,
    cell_col: str = "h3_index_res9",
    date_col: str = "date",
    title: str | None = None,
    height: int = 420,
) -> go.Figure:
    """Median survival and failure-probability bands as a function of date."""
    sc_col = f"{hazard_col}_survival"
    fp_col = f"{hazard_col}_failure_probability"
    if sc_col not in gold.columns or fp_col not in gold.columns:
        return go.Figure(layout={"title": title or "survival columns missing"})
    d = gold.copy()
    d[date_col] = pd.to_datetime(d[date_col])
    g = d.groupby(date_col)
    s_med = g[sc_col].median(); s_lo = g[sc_col].quantile(0.05); s_hi = g[sc_col].quantile(0.95)
    f_med = g[fp_col].median()

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=s_hi.index, y=s_hi.values, line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(
        x=s_lo.index, y=s_lo.values, fill="tonexty",
        fillcolor="rgba(43,87,151,.15)",
        line=dict(width=0), showlegend=False, hoverinfo="skip",
    ))
    fig.add_trace(go.Scatter(
        x=s_med.index, y=s_med.values, mode="lines",
        line=dict(width=3, color="#2b5797"), name="Survival S(t) (median)",
    ))
    fig.add_trace(go.Scatter(
        x=f_med.index, y=f_med.values, mode="lines",
        line=dict(width=3, color="#aa4d00", dash="dot"),
        name="Failure probability F(t) (median)",
    ))
    fig.update_layout(
        title=title or f"{hazard_col} — survival + failure-probability",
        xaxis_title="Date", yaxis_title="Probability",
        yaxis=dict(range=[0, 1]),
        height=height, template="plotly_white",
        legend=dict(orientation="h", y=1.08),
        margin=dict(l=60, r=20, t=70, b=50),
    )
    return fig


def time_to_threshold_histogram(
    ttt: pd.DataFrame, *, title: str | None = None, height: int = 380,
) -> go.Figure:
    """Histogram of per-cell days-to-threshold across the state."""
    if ttt.empty or "time_to_threshold_days" not in ttt.columns:
        return go.Figure(layout={"title": title or "no time-to-threshold data"})
    reached = ttt["time_to_threshold_days"].dropna()
    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=reached, nbinsx=40, marker_color="#aa4d00", opacity=0.85,
        name="cells that reached threshold",
    ))
    n_total = int(len(ttt)); n_reached = int(len(reached))
    fig.update_layout(
        title=(title or
               f"Days until cumulative threshold reached — "
               f"{n_reached}/{n_total} cells"),
        xaxis_title="Days from start of record",
        yaxis_title="Cells",
        height=height, template="plotly_white",
        margin=dict(l=60, r=20, t=60, b=50),
    )
    return fig


def damage_envelope_plot(
    gold: pd.DataFrame, *, damage_col: str,
    cell_col: str = "h3_index_res9", date_col: str = "date",
    title: str | None = None, height: int = 420,
) -> go.Figure:
    """Median + 5-95 % envelope of the cumulative damage measure."""
    if damage_col not in gold.columns:
        return go.Figure(layout={"title": title or "damage column missing"})
    d = gold.copy()
    d[date_col] = pd.to_datetime(d[date_col])
    g = d.groupby(date_col)[damage_col]
    med = g.median(); lo = g.quantile(0.05); hi = g.quantile(0.95)

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hi.index, y=hi.values, line=dict(width=0),
                             showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(
        x=lo.index, y=lo.values, fill="tonexty",
        fillcolor="rgba(170,77,0,.18)",
        line=dict(width=0), showlegend=False, hoverinfo="skip",
    ))
    fig.add_trace(go.Scatter(
        x=med.index, y=med.values, mode="lines",
        line=dict(width=3, color="#aa4d00"),
        name="Cross-cell median",
    ))
    fig.update_layout(
        title=title or f"{damage_col} — cumulative damage envelope",
        xaxis_title="Date", yaxis_title=damage_col,
        height=height, template="plotly_white",
        margin=dict(l=60, r=20, t=60, b=50),
        legend=dict(orientation="h", y=1.08),
    )
    return fig
