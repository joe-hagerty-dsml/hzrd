"""Interactive Plotly visualizations for hazard gold tables.

Every public function returns a :class:`plotly.graph_objects.Figure`. The
same return value works in three contexts without any additional code:

1. **Jupyter notebooks** — the figure auto-displays as a cell output::

       from hazard_platform.viz.interactive import choropleth
       choropleth(gold_df, value_col="wind_hazard_index")

2. **Reflex / Dash / any Python web app** — pass the figure straight into
   the framework's plotly component::

       fig = choropleth(gold_df, value_col="wind_hazard_index")
       return rx.plotly(data=fig)            # Reflex
       # or
       return dcc.Graph(figure=fig)          # Dash

3. **Standalone HTML files / iframe embedding in other apps** — serialize
   to HTML and write or stream it::

       html = fig.to_html(include_plotlyjs="cdn", full_html=False)
       fig.write_html("dashboard.html", include_plotlyjs="cdn")

All functions are stateless: they take a pandas DataFrame in the gold-
table shape (one row per ``(h3_index_res9, date)`` pair) and return a
new figure each call. No side effects, no global state.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import h3
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots


# ---------------------------------------------------------------------------
# H3 helpers
# ---------------------------------------------------------------------------


def h3_cells_to_geojson(cells: Iterable[str]) -> dict[str, Any]:
    """Convert an iterable of H3 cell ids into a GeoJSON FeatureCollection.

    Each feature is a Polygon with the H3 cell boundary; the feature's
    ``id`` is the H3 string so Plotly's ``locations`` parameter can join
    by it directly.
    """
    features: list[dict[str, Any]] = []
    for cell in cells:
        # h3.cell_to_boundary returns (lat, lon) tuples; GeoJSON wants
        # [lon, lat] and the polygon must close (first point repeated).
        boundary = list(h3.cell_to_boundary(cell))
        coords = [[lon, lat] for lat, lon in boundary]
        if coords and coords[0] != coords[-1]:
            coords.append(coords[0])
        features.append({
            "type": "Feature",
            "id": cell,
            "geometry": {"type": "Polygon", "coordinates": [coords]},
            "properties": {"h3_index": cell},
        })
    return {"type": "FeatureCollection", "features": features}


def _default_center(df: pd.DataFrame) -> dict[str, float]:
    """Use the centroid columns when present; else compute from H3 cells."""
    if {"centroid_lat", "centroid_lon"}.issubset(df.columns):
        return {
            "lat": float(df["centroid_lat"].mean()),
            "lon": float(df["centroid_lon"].mean()),
        }
    # Fall back to h3 cell centers
    cells = df["h3_index_res9"].drop_duplicates().tolist()
    if not cells:
        return {"lat": 0.0, "lon": 0.0}
    lats: list[float] = []
    lons: list[float] = []
    for c in cells:
        lat, lon = h3.cell_to_latlng(c)
        lats.append(lat)
        lons.append(lon)
    return {"lat": float(np.mean(lats)), "lon": float(np.mean(lons))}


# ---------------------------------------------------------------------------
# Choropleth map (with optional time slider)
# ---------------------------------------------------------------------------


def choropleth(
    df: pd.DataFrame,
    value_col: str,
    *,
    cell_col: str = "h3_index_res9",
    date_col: str = "date",
    animate: bool = False,
    aggregate: str = "mean",
    title: str | None = None,
    color_scale: str = "Viridis",
    range_color: tuple[float, float] | None = None,
    hover_cols: Sequence[str] | None = None,
    mapbox_style: str = "open-street-map",
    zoom: float = 8.0,
    height: int = 600,
) -> go.Figure:
    """H3 choropleth map of any hazard value.

    Args:
        df: Gold-table DataFrame.
        value_col: Column to colour cells by (e.g. ``wind_hazard_index``).
        cell_col: H3-cell column name. Default matches the platform's
            gold schema (``h3_index_res9``).
        date_col: Date column (used only when ``animate=True`` or for
            ``aggregate``).
        animate: When True, render a per-date frame with a built-in
            time slider. When False, ``aggregate`` is applied across
            dates per cell to produce a single map.
        aggregate: Pandas reducer (``"mean"``, ``"max"``, ``"sum"``, ...).
            Only used when ``animate=False``.
        title: Figure title.
        color_scale: Plotly continuous color scale name.
        range_color: ``(min, max)`` override; defaults to the data range.
        hover_cols: Extra columns to surface in the hover tooltip.
        mapbox_style: One of ``open-street-map``, ``carto-positron``,
            ``carto-darkmatter``, ``stamen-terrain``, ``stamen-toner``.
            All are token-free.
        zoom: Initial map zoom.
        height: Figure height in px.
    """
    if value_col not in df.columns:
        raise ValueError(f"value_col {value_col!r} not in df.columns")
    if cell_col not in df.columns:
        raise ValueError(f"cell_col {cell_col!r} not in df.columns")
    cells = df[cell_col].dropna().unique().tolist()
    if not cells:
        raise ValueError("no H3 cells in df")

    geojson = h3_cells_to_geojson(cells)
    center = _default_center(df)
    if range_color is None:
        finite = df[value_col].dropna()
        if len(finite):
            range_color = (float(finite.min()), float(finite.max()))
        else:
            range_color = (0.0, 1.0)

    hover_cols = list(hover_cols or [])
    if animate:
        if date_col not in df.columns:
            raise ValueError(f"date_col {date_col!r} required when animate=True")
        plot_df = df[[cell_col, date_col, value_col] + hover_cols].copy()
        plot_df[date_col] = pd.to_datetime(plot_df[date_col]).dt.strftime("%Y-%m-%d")
        fig = px.choropleth_map(
            plot_df,
            geojson=geojson,
            locations=cell_col,
            color=value_col,
            featureidkey="id",
            animation_frame=date_col,
            color_continuous_scale=color_scale,
            range_color=range_color,
            map_style=mapbox_style,
            zoom=zoom,
            center=center,
            opacity=0.75,
            hover_data=hover_cols or None,
        )
    else:
        agg_df = (
            df.groupby(cell_col, as_index=False)[value_col]
              .agg(aggregate)
        )
        if hover_cols:
            extra = (
                df.groupby(cell_col, as_index=False)[hover_cols]
                  .agg(aggregate, numeric_only=False)
            )
            agg_df = agg_df.merge(extra, on=cell_col, how="left")
        fig = px.choropleth_map(
            agg_df,
            geojson=geojson,
            locations=cell_col,
            color=value_col,
            featureidkey="id",
            color_continuous_scale=color_scale,
            range_color=range_color,
            map_style=mapbox_style,
            zoom=zoom,
            center=center,
            opacity=0.75,
            hover_data=hover_cols or None,
        )

    fig.update_layout(
        title=title or f"{value_col} (choropleth)",
        margin=dict(l=0, r=0, t=40 if title is None else 60, b=0),
        height=height,
    )
    return fig


# ---------------------------------------------------------------------------
# Time-series
# ---------------------------------------------------------------------------


def time_series(
    df: pd.DataFrame,
    *,
    value_cols: str | Sequence[str],
    cell: str | None = None,
    cell_col: str = "h3_index_res9",
    date_col: str = "date",
    title: str | None = None,
    confidence_col: str | None = None,
    height: int = 400,
) -> go.Figure:
    """Multi-line time series for one or many cells.

    Args:
        df: Gold-table DataFrame.
        value_cols: One column name or a list of columns; each becomes
            a line.
        cell: Filter to a single H3 cell. When ``None``, all cells are
            averaged per date.
        cell_col: H3-cell column name.
        date_col: Date column name.
        title: Figure title.
        confidence_col: Optional column in ``[0, 1]`` used to render a
            shaded band around the first value column. The band width
            scales with ``(1 - confidence_score)``.
        height: Figure height in px.
    """
    if isinstance(value_cols, str):
        value_cols = [value_cols]
    cols = list(value_cols)
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"missing value columns: {missing}")

    plot = df.copy()
    if cell is not None:
        plot = plot[plot[cell_col] == cell]
        subtitle = f"cell {cell}"
    else:
        plot = plot.groupby(date_col, as_index=False)[cols].mean()
        subtitle = "all cells (mean)"

    plot[date_col] = pd.to_datetime(plot[date_col])
    plot = plot.sort_values(date_col)

    fig = go.Figure()
    for col in cols:
        fig.add_trace(go.Scatter(
            x=plot[date_col], y=plot[col],
            mode="lines", name=col,
            hovertemplate=f"<b>{col}</b><br>%{{x|%Y-%m-%d}}: %{{y:.4f}}<extra></extra>",
        ))

    if (
        confidence_col is not None
        and confidence_col in plot.columns
        and len(cols) >= 1
    ):
        primary = cols[0]
        primary_vals = plot[primary].astype(float).values
        conf_vals = plot[confidence_col].astype(float).fillna(1.0).values
        spread = (1.0 - conf_vals) * np.nanmax(np.abs(primary_vals)) * 0.25
        fig.add_trace(go.Scatter(
            x=plot[date_col], y=primary_vals + spread,
            mode="lines", line=dict(width=0), showlegend=False,
            hoverinfo="skip",
        ))
        fig.add_trace(go.Scatter(
            x=plot[date_col], y=primary_vals - spread,
            mode="lines", line=dict(width=0),
            fill="tonexty", fillcolor="rgba(70, 130, 180, 0.15)",
            name=f"{primary} ± (1 - {confidence_col})", showlegend=True,
            hoverinfo="skip",
        ))

    fig.update_layout(
        title=title or f"{' · '.join(cols)} — {subtitle}",
        xaxis_title="date",
        yaxis_title=cols[0] if len(cols) == 1 else "value",
        hovermode="x unified",
        height=height,
        margin=dict(l=60, r=20, t=60, b=50),
    )
    return fig


# ---------------------------------------------------------------------------
# Component breakdown (stacked area)
# ---------------------------------------------------------------------------


def component_breakdown(
    df: pd.DataFrame,
    *,
    component_cols: Sequence[str],
    cell: str | None = None,
    cell_col: str = "h3_index_res9",
    date_col: str = "date",
    title: str | None = None,
    normalize: bool = False,
    height: int = 400,
) -> go.Figure:
    """Stacked-area breakdown of hazard sub-components over time.

    Args:
        df: Gold-table DataFrame.
        component_cols: Columns to stack (e.g. the four wind hazard
            sub-components ``["pressure_term", "exceedance_term", ...]``).
        cell: Single H3 cell. If ``None``, mean across cells.
        cell_col: H3-cell column.
        date_col: Date column.
        title: Figure title.
        normalize: When True, normalize each row so components sum to 1
            (proportional contribution view).
    """
    cols = list(component_cols)
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"missing component columns: {missing}")

    plot = df.copy()
    if cell is not None:
        plot = plot[plot[cell_col] == cell]
        subtitle = f"cell {cell}"
    else:
        plot = plot.groupby(date_col, as_index=False)[cols].mean()
        subtitle = "all cells (mean)"

    plot[date_col] = pd.to_datetime(plot[date_col])
    plot = plot.sort_values(date_col)

    if normalize:
        row_sum = plot[cols].abs().sum(axis=1).replace(0.0, np.nan)
        plot[cols] = plot[cols].div(row_sum, axis=0).fillna(0.0)

    fig = go.Figure()
    for col in cols:
        fig.add_trace(go.Scatter(
            x=plot[date_col], y=plot[col],
            mode="lines", stackgroup="components",
            name=col,
            hovertemplate=f"<b>{col}</b><br>%{{x|%Y-%m-%d}}: %{{y:.4f}}<extra></extra>",
        ))
    fig.update_layout(
        title=title or f"Component breakdown — {subtitle}",
        xaxis_title="date",
        yaxis_title="proportion" if normalize else "value",
        hovermode="x unified",
        height=height,
        margin=dict(l=60, r=20, t=60, b=50),
    )
    return fig


# ---------------------------------------------------------------------------
# Distribution
# ---------------------------------------------------------------------------


def distribution(
    df: pd.DataFrame,
    value_col: str,
    *,
    by: str | None = None,
    kind: str = "hist",
    nbins: int = 40,
    title: str | None = None,
    height: int = 400,
) -> go.Figure:
    """Distribution of a hazard value: histogram or box-plot.

    Args:
        df: Gold-table DataFrame.
        value_col: Column to summarize.
        by: Optional categorical column to group/color by.
        kind: ``"hist"`` or ``"box"``.
        nbins: Histogram bin count (ignored for ``"box"``).
        title: Figure title.
    """
    if value_col not in df.columns:
        raise ValueError(f"value_col {value_col!r} not in df.columns")
    if kind == "hist":
        fig = px.histogram(
            df, x=value_col, color=by, nbins=nbins,
            opacity=0.7, barmode="overlay" if by else "relative",
        )
    elif kind == "box":
        fig = px.box(df, y=value_col, color=by, points="outliers")
    else:
        raise ValueError(f"kind must be 'hist' or 'box', got {kind!r}")
    fig.update_layout(
        title=title or f"{value_col} distribution",
        height=height,
        margin=dict(l=60, r=20, t=60, b=50),
    )
    return fig


# ---------------------------------------------------------------------------
# Climatology overlay
# ---------------------------------------------------------------------------


def climatology_overlay(
    df: pd.DataFrame,
    *,
    value_col: str,
    cell: str | None = None,
    cell_col: str = "h3_index_res9",
    date_col: str = "date",
    title: str | None = None,
    height: int = 400,
) -> go.Figure:
    """Bar chart of monthly climatology with the observed series overlay.

    Computes the per-calendar-month mean of ``value_col`` (across all
    available years) and overlays the actual time-series of ``value_col``
    on the secondary axis. Useful for spotting anomalous months.
    """
    if value_col not in df.columns:
        raise ValueError(f"value_col {value_col!r} not in df.columns")

    plot = df.copy()
    if cell is not None:
        plot = plot[plot[cell_col] == cell]
        subtitle = f"cell {cell}"
    else:
        subtitle = "all cells"

    plot[date_col] = pd.to_datetime(plot[date_col])
    plot["month"] = plot[date_col].dt.month
    clim = plot.groupby("month", as_index=False)[value_col].mean()
    clim["month_name"] = pd.to_datetime(clim["month"], format="%m").dt.strftime("%b")

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Bar(
            x=clim["month_name"], y=clim[value_col],
            name=f"climatology({value_col})",
            marker_color="rgba(99, 110, 250, 0.35)",
            hovertemplate="<b>%{x}</b><br>climatology: %{y:.4f}<extra></extra>",
        ),
        secondary_y=False,
    )
    if cell is not None:
        ts = plot.sort_values(date_col)
        fig.add_trace(
            go.Scatter(
                x=ts[date_col], y=ts[value_col],
                mode="lines", name=f"{value_col} (observed)",
                line=dict(color="firebrick", width=1.5),
            ),
            secondary_y=True,
        )

    fig.update_layout(
        title=title or f"{value_col} — monthly climatology — {subtitle}",
        height=height,
        margin=dict(l=60, r=60, t=60, b=50),
        bargap=0.15,
    )
    fig.update_yaxes(title_text="climatology", secondary_y=False)
    fig.update_yaxes(title_text="observed", secondary_y=True)
    return fig


# ---------------------------------------------------------------------------
# Multi-hazard comparison
# ---------------------------------------------------------------------------


def multi_hazard_compare(
    dataframes: Mapping[str, pd.DataFrame],
    *,
    value_col_by_hazard: Mapping[str, str],
    cell: str | None = None,
    cell_col: str = "h3_index_res9",
    date_col: str = "date",
    title: str | None = None,
    height: int = 450,
) -> go.Figure:
    """Overlay multiple hazards' indices on a single time axis.

    Args:
        dataframes: ``{hazard_name: gold_df}`` mapping.
        value_col_by_hazard: ``{hazard_name: column_name}`` to pull from
            each frame (e.g. ``{"wind": "hazard_index", "drought":
            "drought_hazard_index"}``).
        cell: Optional H3 cell filter (applied to every frame).
        cell_col, date_col: Column names common to every frame.
        title: Figure title.
    """
    fig = go.Figure()
    for name, df in dataframes.items():
        col = value_col_by_hazard.get(name)
        if col is None or col not in df.columns:
            continue
        plot = df.copy()
        if cell is not None and cell_col in plot.columns:
            plot = plot[plot[cell_col] == cell]
        if date_col not in plot.columns:
            continue
        plot[date_col] = pd.to_datetime(plot[date_col])
        agg = plot.groupby(date_col, as_index=False)[col].mean().sort_values(date_col)
        fig.add_trace(go.Scatter(
            x=agg[date_col], y=agg[col],
            mode="lines", name=f"{name} · {col}",
            hovertemplate=f"<b>{name}</b><br>%{{x|%Y-%m-%d}}: %{{y:.4f}}<extra></extra>",
        ))
    fig.update_layout(
        title=title or "Multi-hazard comparison",
        xaxis_title="date",
        yaxis_title="hazard index",
        hovermode="x unified",
        height=height,
        margin=dict(l=60, r=20, t=60, b=50),
    )
    return fig


# ---------------------------------------------------------------------------
# Dashboard composer
# ---------------------------------------------------------------------------


def hazard_dashboard(
    df: pd.DataFrame,
    *,
    value_col: str,
    component_cols: Sequence[str] | None = None,
    cell: str | None = None,
    cell_col: str = "h3_index_res9",
    date_col: str = "date",
    confidence_col: str | None = "confidence_score",
    title: str | None = None,
    color_scale: str = "Viridis",
    mapbox_style: str = "open-street-map",
    height: int = 900,
) -> go.Figure:
    """Composite dashboard: map + time series + components + distribution.

    Layout::

        +---------------------------+-------------------------+
        |                           | time series (selected   |
        |   choropleth (mean over   | cell or all-cell mean)  |
        |   date range)             +-------------------------+
        |                           | component breakdown     |
        |                           | (stacked area)          |
        +---------------------------+-------------------------+
        |  distribution histogram across all cell-days        |
        +-----------------------------------------------------+

    All four panels share the same underlying ``df`` and respond to
    Plotly's built-in zoom / pan / legend-click interactions. The map
    is an aggregate; the time-series and breakdown panels can be
    pinned to a single ``cell``.
    """
    if value_col not in df.columns:
        raise ValueError(f"value_col {value_col!r} not in df.columns")

    cells = df[cell_col].dropna().unique().tolist()
    geojson = h3_cells_to_geojson(cells)
    center = _default_center(df)
    agg = (
        df.groupby(cell_col, as_index=False)[value_col].mean()
    )

    # Build the layout: 2 columns × 3 rows with the choropleth spanning
    # rows 1-2 of the first column.
    fig = make_subplots(
        rows=3, cols=2,
        specs=[
            [{"type": "choroplethmap", "rowspan": 2}, {"type": "xy"}],
            [None, {"type": "xy"}],
            [{"type": "xy", "colspan": 2}, None],
        ],
        subplot_titles=(
            f"{value_col} (mean per cell)",
            "time series",
            "components" if component_cols else "(no component_cols)",
            f"{value_col} distribution",
        ),
        vertical_spacing=0.08,
        horizontal_spacing=0.06,
        row_heights=[0.45, 0.25, 0.30],
    )

    # --- Choropleth ---
    z_min = float(agg[value_col].min()) if len(agg) else 0.0
    z_max = float(agg[value_col].max()) if len(agg) else 1.0
    fig.add_trace(
        go.Choroplethmap(
            geojson=geojson,
            locations=agg[cell_col].tolist(),
            z=agg[value_col].tolist(),
            featureidkey="id",
            colorscale=color_scale,
            zmin=z_min,
            zmax=z_max,
            marker_opacity=0.75,
            colorbar=dict(title=value_col, len=0.45, y=0.78),
            hovertemplate="<b>%{location}</b><br>" + value_col + ": %{z:.4f}<extra></extra>",
        ),
        row=1, col=1,
    )

    # --- Time series (col 2, row 1) ---
    plot_ts = df.copy()
    if cell is not None:
        plot_ts = plot_ts[plot_ts[cell_col] == cell]
    else:
        plot_ts = plot_ts.groupby(date_col, as_index=False)[value_col].mean()
    plot_ts[date_col] = pd.to_datetime(plot_ts[date_col])
    plot_ts = plot_ts.sort_values(date_col)
    fig.add_trace(
        go.Scatter(
            x=plot_ts[date_col], y=plot_ts[value_col],
            mode="lines", name=value_col,
            line=dict(color="#4682b4", width=1.5),
            hovertemplate="%{x|%Y-%m-%d}: %{y:.4f}<extra></extra>",
        ),
        row=1, col=2,
    )
    if confidence_col and confidence_col in df.columns and cell is not None:
        conf = (
            df[df[cell_col] == cell]
            .assign(date_=lambda d: pd.to_datetime(d[date_col]))
            .sort_values("date_")
        )
        primary = conf[value_col].astype(float).values
        cc = conf[confidence_col].astype(float).fillna(1.0).values
        spread = (1.0 - cc) * (np.nanmax(np.abs(primary)) if len(primary) else 1.0) * 0.25
        fig.add_trace(
            go.Scatter(
                x=conf["date_"], y=primary + spread,
                mode="lines", line=dict(width=0), showlegend=False,
                hoverinfo="skip",
            ),
            row=1, col=2,
        )
        fig.add_trace(
            go.Scatter(
                x=conf["date_"], y=primary - spread,
                mode="lines", line=dict(width=0),
                fill="tonexty", fillcolor="rgba(70, 130, 180, 0.18)",
                showlegend=False, hoverinfo="skip",
            ),
            row=1, col=2,
        )

    # --- Component breakdown (col 2, row 2) ---
    if component_cols:
        cb = df.copy()
        if cell is not None:
            cb = cb[cb[cell_col] == cell]
        else:
            cb = cb.groupby(date_col, as_index=False)[list(component_cols)].mean()
        cb[date_col] = pd.to_datetime(cb[date_col])
        cb = cb.sort_values(date_col)
        for col in component_cols:
            if col not in cb.columns:
                continue
            fig.add_trace(
                go.Scatter(
                    x=cb[date_col], y=cb[col],
                    mode="lines", stackgroup="components",
                    name=col,
                    hovertemplate=f"<b>{col}</b><br>%{{x|%Y-%m-%d}}: %{{y:.4f}}<extra></extra>",
                ),
                row=2, col=2,
            )

    # --- Distribution (full-width row 3) ---
    fig.add_trace(
        go.Histogram(
            x=df[value_col].dropna(),
            nbinsx=40,
            marker_color="rgba(99, 110, 250, 0.7)",
            showlegend=False,
            hovertemplate=value_col + ": %{x:.4f}<br>count: %{y}<extra></extra>",
        ),
        row=3, col=1,
    )

    fig.update_layout(
        title=title or f"{value_col} dashboard",
        height=height,
        margin=dict(l=10, r=10, t=80, b=40),
        showlegend=True,
        map=dict(style=mapbox_style, center=center, zoom=7),
    )
    fig.update_xaxes(title_text="date", row=1, col=2)
    fig.update_xaxes(title_text="date", row=2, col=2)
    fig.update_xaxes(title_text=value_col, row=3, col=1)
    fig.update_yaxes(title_text=value_col, row=1, col=2)
    fig.update_yaxes(title_text="component", row=2, col=2)
    fig.update_yaxes(title_text="count", row=3, col=1)
    return fig


# ---------------------------------------------------------------------------
# HTML serialization helpers
# ---------------------------------------------------------------------------


def figure_to_html(
    fig: go.Figure,
    *,
    include_plotlyjs: str | bool = "cdn",
    full_html: bool = False,
    div_id: str | None = None,
) -> str:
    """Return embeddable HTML for the figure.

    The default ``include_plotlyjs="cdn"`` produces a small payload that
    pulls Plotly from a CDN at view time. Use ``"inline"`` for a fully
    offline-capable single file (much larger payload). Use ``full_html=True``
    when writing a standalone ``.html`` file.
    """
    return fig.to_html(
        include_plotlyjs=include_plotlyjs,
        full_html=full_html,
        div_id=div_id,
    )


def figure_to_iframe_html(
    fig: go.Figure,
    *,
    height_px: int = 700,
    full_html_attrs: str = 'frameborder="0" allowfullscreen',
) -> str:
    """Wrap the figure in a self-contained ``<iframe srcdoc=...>`` block.

    Useful when embedding the figure in a host page that already loads
    its own Plotly (or wants total isolation). Each iframe carries its
    own Plotly bundle.
    """
    inner = fig.to_html(include_plotlyjs="cdn", full_html=True)
    safe = inner.replace('"', "&quot;")
    return (
        f'<iframe srcdoc="{safe}" '
        f'style="width:100%;height:{height_px}px;border:none" '
        f"{full_html_attrs}></iframe>"
    )


__all__ = [
    "h3_cells_to_geojson",
    "choropleth",
    "time_series",
    "component_breakdown",
    "distribution",
    "climatology_overlay",
    "multi_hazard_compare",
    "hazard_dashboard",
    "figure_to_html",
    "figure_to_iframe_html",
]
