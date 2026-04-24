"""Interactive spatio-temporal visualizations for hazard + utility data.

All functions accept standard hazard-platform DataFrames and return
Plotly ``Figure`` or Pydeck ``Deck`` objects that auto-render in notebooks.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

try:
    import plotly.express as px
    import plotly.graph_objects as go
    _HAS_PLOTLY = True
except ImportError:
    _HAS_PLOTLY = False

try:
    import pydeck as pdk
    _HAS_PYDECK = True
except ImportError:
    _HAS_PYDECK = False


# ───────────────────────────────────────────────────────────────────────────
# Helpers
# ───────────────────────────────────────────────────────────────────────────


def _resolve_col(df: pd.DataFrame, preferred: str, fallbacks: list[str]) -> str:
    """Return the first column that exists in *df*.

    Also checks for pandas merge suffixes (``_x``, ``_y``) on the preferred
    name so that ``centroid_lat_x`` matches ``centroid_lat``.
    """
    if preferred in df.columns:
        return preferred
    # Check merge suffixes
    for suffix in ("_x", "_y"):
        if preferred + suffix in df.columns:
            return preferred + suffix
    for alt in fallbacks:
        if alt in df.columns:
            return alt
        for suffix in ("_x", "_y"):
            if alt + suffix in df.columns:
                return alt + suffix
    raise KeyError(
        f"None of {[preferred] + fallbacks} found in columns {list(df.columns)}"
    )


def _conductor_lines(conductors: pd.DataFrame):
    """Build lat/lon/None triples for Scattermapbox line traces."""
    lats, lons = [], []
    for _, s in conductors.iterrows():
        lats.extend([s["lat_from"], s["lat_to"], None])
        lons.extend([s["lon_from"], s["lon_to"], None])
    return lats, lons


# ═══════════════════════════════════════════════════════════════════════════
# 1. Animated hex-bin map
# ═══════════════════════════════════════════════════════════════════════════


def animated_hex_map(
    hazard_df: pd.DataFrame,
    hazard_col: str = "hazard_index",
    conductors: pd.DataFrame | None = None,
    title: str = "Hazard Evolution",
    color_scale: str = "YlOrRd",
    height: int = 700,
    mapbox_style: str = "carto-positron",
    range_color: tuple[float, float] | None = None,
) -> "go.Figure":
    """Animated scatter-on-map with a date slider + conductor overlay.

    Args:
        range_color: Fixed (min, max) for the color scale. When ``None``,
            uses (0, global_max) so cumulative quantities show the
            gradient building from low to high over time.
    """
    if not _HAS_PLOTLY:
        raise RuntimeError("plotly required: pip install plotly")

    df = hazard_df.copy()
    lat_col = _resolve_col(df, "centroid_lat", ["latitude", "lat"])
    lon_col = _resolve_col(df, "centroid_lon", ["longitude", "lon"])
    date_col = _resolve_col(df, "date", ["timestamp"])
    df["_date_str"] = pd.to_datetime(df[date_col]).dt.strftime("%Y-%m-%d")

    fig = px.scatter_mapbox(
        df, lat=lat_col, lon=lon_col, color=hazard_col,
        animation_frame="_date_str",
        color_continuous_scale=color_scale,
        range_color=list(range_color) if range_color else [0, float(df[hazard_col].max())],
        size_max=12, size=[8] * len(df), opacity=0.8,
        hover_data={hazard_col: ":.3f", "h3_index_res9": True}
            if "h3_index_res9" in df.columns else {hazard_col: ":.3f"},
        title=title, mapbox_style=mapbox_style, height=height, zoom=10,
        center={"lat": float(df[lat_col].mean()),
                "lon": float(df[lon_col].mean())},
    )

    if conductors is not None and len(conductors) > 0:
        clats, clons = _conductor_lines(conductors)
        fig.add_trace(go.Scattermapbox(
            lat=clats, lon=clons, mode="lines",
            line=dict(width=1, color="#333"),
            name="Conductors", hoverinfo="skip", showlegend=True,
        ))

    fig.update_layout(margin=dict(l=0, r=0, t=40, b=0))
    return fig


# ═══════════════════════════════════════════════════════════════════════════
# 2. Animated raster / density map
# ═══════════════════════════════════════════════════════════════════════════


def animated_raster_map(
    hazard_df: pd.DataFrame,
    hazard_col: str = "hazard_index",
    title: str = "Hazard Raster Evolution",
    color_scale: str = "YlOrRd",
    height: int = 700,
    mapbox_style: str = "carto-positron",
    range_color: tuple[float, float] | None = None,
) -> "go.Figure":
    """Animated density heatmap on a map."""
    if not _HAS_PLOTLY:
        raise RuntimeError("plotly required")

    df = hazard_df.copy()
    lat_col = _resolve_col(df, "centroid_lat", ["latitude", "lat"])
    lon_col = _resolve_col(df, "centroid_lon", ["longitude", "lon"])
    date_col = _resolve_col(df, "date", ["timestamp"])
    df["_date_str"] = pd.to_datetime(df[date_col]).dt.strftime("%Y-%m-%d")

    fig = px.density_mapbox(
        df, lat=lat_col, lon=lon_col, z=hazard_col,
        animation_frame="_date_str", radius=20,
        color_continuous_scale=color_scale,
        range_color=list(range_color) if range_color else [0, float(df[hazard_col].max())],
        title=title, mapbox_style=mapbox_style, height=height, zoom=10,
        center={"lat": float(df[lat_col].mean()),
                "lon": float(df[lon_col].mean())},
    )
    fig.update_layout(margin=dict(l=0, r=0, t=40, b=0))
    return fig


# ═══════════════════════════════════════════════════════════════════════════
# 3. Wind vector animation
# ═══════════════════════════════════════════════════════════════════════════


def wind_vector_animation(
    wind_df: pd.DataFrame,
    speed_col: str = "wind_speed_mps",
    direction_col: str = "wind_direction_deg",
    conductors: pd.DataFrame | None = None,
    title: str = "Wind Vector Field",
    height: int = 700,
    max_arrow_size: float = 0.015,
) -> "go.Figure":
    """Animated wind vector field rendered as arrows on a map."""
    if not _HAS_PLOTLY:
        raise RuntimeError("plotly required")

    df = wind_df.copy()
    lat_col = _resolve_col(df, "centroid_lat", ["latitude", "lat"])
    lon_col = _resolve_col(df, "centroid_lon", ["longitude", "lon"])
    date_col = _resolve_col(df, "date", ["timestamp"])
    df["_date_str"] = pd.to_datetime(df[date_col]).dt.strftime("%Y-%m-%d")
    dates = sorted(df["_date_str"].unique())

    speed = df[speed_col].fillna(0).clip(lower=0).values
    direction_rad = np.deg2rad(df[direction_col].fillna(0).values)
    speed_norm = speed / max(float(speed.max()), 1e-6) * max_arrow_size
    df["_lat_end"] = df[lat_col].values + speed_norm * np.cos(direction_rad)
    df["_lon_end"] = df[lon_col].values + speed_norm * np.sin(direction_rad)

    frames = []
    for d in dates:
        day = df[df["_date_str"] == d]
        lats, lons = [], []
        for _, r in day.iterrows():
            lats.extend([r[lat_col], r["_lat_end"], None])
            lons.extend([r[lon_col], r["_lon_end"], None])

        traces = [
            go.Scattermapbox(
                lat=lats, lon=lons, mode="lines",
                line=dict(width=2, color="darkblue"), name="Wind vectors",
            ),
            go.Scattermapbox(
                lat=day["_lat_end"].tolist(), lon=day["_lon_end"].tolist(),
                mode="markers",
                marker=dict(
                    size=day[speed_col].clip(2, 20).tolist(),
                    color=day[speed_col].tolist(),
                    colorscale="Blues", cmin=0, cmax=25,
                    showscale=(d == dates[0]),
                    colorbar=dict(title="m/s") if d == dates[0] else None,
                ),
                text=[f"{s:.1f} m/s @ {dr:.0f}°"
                      for s, dr in zip(day[speed_col], day[direction_col])],
                hoverinfo="text", name="Speed",
            ),
        ]
        frames.append(go.Frame(data=traces, name=d))

    first = frames[0] if frames else go.Frame(data=[])
    fig = go.Figure(data=first.data, frames=frames)

    if conductors is not None and len(conductors) > 0:
        clats, clons = _conductor_lines(conductors)
        fig.add_trace(go.Scattermapbox(
            lat=clats, lon=clons, mode="lines",
            line=dict(width=1, color="#999"),
            name="Conductors", hoverinfo="skip",
        ))

    fig.update_layout(
        mapbox=dict(
            style="carto-positron",
            center=dict(lat=float(df[lat_col].mean()),
                        lon=float(df[lon_col].mean())),
            zoom=10,
        ),
        sliders=[dict(
            active=0,
            steps=[dict(args=[[f.name],
                               dict(frame=dict(duration=500, redraw=True),
                                    mode="immediate")],
                        label=f.name, method="animate") for f in frames],
            x=0.05, len=0.9,
            currentvalue=dict(prefix="Date: "),
        )],
        updatemenus=[dict(
            type="buttons", showactive=False, x=0.05, y=1.05,
            buttons=[
                dict(label="▶ Play", method="animate",
                     args=[None, dict(frame=dict(duration=500, redraw=True),
                                      fromcurrent=True)]),
                dict(label="⏸ Pause", method="animate",
                     args=[[None], dict(frame=dict(duration=0, redraw=False),
                                        mode="immediate")]),
            ],
        )],
        title=title, height=height,
        margin=dict(l=0, r=0, t=50, b=0),
    )
    return fig


# ═══════════════════════════════════════════════════════════════════════════
# 4. Space-time cube
# ═══════════════════════════════════════════════════════════════════════════


def spacetime_cube(
    hazard_df: pd.DataFrame,
    hazard_col: str = "hazard_index",
    conductors: pd.DataFrame | None = None,
    title: str = "Space-Time Cube",
    color_scale: str = "YlOrRd",
    height: int = 800,
) -> "go.Figure":
    """3D interactive scatter: X=lon, Y=lat, Z=time, color=hazard.

    Conductor spans are draped as 3D lines at sampled time steps.
    """
    if not _HAS_PLOTLY:
        raise RuntimeError("plotly required")

    df = hazard_df.copy()
    lat_col = _resolve_col(df, "centroid_lat", ["latitude", "lat"])
    lon_col = _resolve_col(df, "centroid_lon", ["longitude", "lon"])
    date_col = _resolve_col(df, "date", ["timestamp"])

    df["_date_ts"] = pd.to_datetime(df[date_col])
    date_min = df["_date_ts"].min()
    df["_day_idx"] = (df["_date_ts"] - date_min).dt.days

    fig = go.Figure()
    fig.add_trace(go.Scatter3d(
        x=df[lon_col], y=df[lat_col], z=df["_day_idx"],
        mode="markers",
        marker=dict(
            size=4, color=df[hazard_col],
            colorscale=color_scale, cmin=0,
            cmax=float(df[hazard_col].max()),
            colorbar=dict(title=hazard_col.replace("_", " ").title()),
            opacity=0.7,
        ),
        text=[f"Day {di}<br>{hazard_col}={v:.3f}"
              for di, v in zip(df["_day_idx"], df[hazard_col])],
        hoverinfo="text", name="Hazard",
    ))

    if conductors is not None and len(conductors) > 0:
        unique_days = sorted(df["_day_idx"].unique())
        sample_days = unique_days[::max(1, len(unique_days) // 8)]
        lx, ly, lz = [], [], []
        for day_idx in sample_days:
            for _, s in conductors.iterrows():
                lx.extend([s["lon_from"], s["lon_to"], None])
                ly.extend([s["lat_from"], s["lat_to"], None])
                lz.extend([day_idx, day_idx, None])
        fig.add_trace(go.Scatter3d(
            x=lx, y=ly, z=lz, mode="lines",
            line=dict(width=1.5, color="#666"),
            name="Conductors", hoverinfo="skip", opacity=0.3,
        ))

    fig.update_layout(
        scene=dict(
            xaxis_title="Longitude", yaxis_title="Latitude",
            zaxis_title=f"Day (from {date_min.strftime('%Y-%m-%d')})",
            aspectmode="manual", aspectratio=dict(x=1.5, y=1.5, z=1),
        ),
        title=title, height=height,
        margin=dict(l=0, r=0, t=50, b=0),
    )
    return fig


# ═══════════════════════════════════════════════════════════════════════════
# 5. Pydeck conductor hazard deck
# ═══════════════════════════════════════════════════════════════════════════


def conductor_hazard_deck(
    conductors: pd.DataFrame,
    hazard_col: str = "hazard_index",
    substations: pd.DataFrame | None = None,
    title: str = "Conductor Hazard Exposure",
    height: int = 700,
) -> "pdk.Deck":
    """Pydeck LineLayer with conductors colored by hazard intensity.

    Uses LineLayer (source/target positions as plain columns) instead of
    PathLayer to avoid pydeck JSON serialization issues with list-valued
    DataFrame cells.
    """
    if not _HAS_PYDECK:
        raise RuntimeError("pydeck required: pip install pydeck")

    df = conductors.copy()

    # Build separate R/G/B/A columns (plain ints, fully serializable)
    def _hazard_rgb(v: float) -> tuple[int, int, int, int]:
        if pd.isna(v):
            return (150, 150, 150, 120)
        v = max(0.0, min(1.0, float(v)))
        if v < 0.25:
            return (255, int(255 - v * 4 * 100), 100, 200)
        if v < 0.5:
            return (255, int(155 - (v - 0.25) * 4 * 100), 50, 200)
        if v < 0.75:
            return (255, int(55 - (v - 0.5) * 4 * 55), 0, 200)
        return (int(255 - (v - 0.75) * 4 * 128), 0, 0, 200)

    if hazard_col in df.columns:
        rgba = df[hazard_col].apply(_hazard_rgb)
        df["_r"] = rgba.apply(lambda t: t[0])
        df["_g"] = rgba.apply(lambda t: t[1])
        df["_b"] = rgba.apply(lambda t: t[2])
        df["_a"] = rgba.apply(lambda t: t[3])
    else:
        df["_r"] = 100; df["_g"] = 100; df["_b"] = 100; df["_a"] = 180

    # Convert everything to plain Python types for pydeck JSON serialization
    # (pydeck chokes on numpy.float64 / numpy.int64)
    keep_cols = [c for c in df.columns
                 if c not in ("_color", "_path")
                 and not isinstance(df[c].iloc[0] if len(df) > 0 else 0, (list, dict))]
    df = df[keep_cols]
    records = df.to_dict(orient="records")
    for rec in records:
        for k, v in rec.items():
            if isinstance(v, (np.integer,)):
                rec[k] = int(v)
            elif isinstance(v, (np.floating,)):
                rec[k] = float(v)

    layers = [pdk.Layer(
        "LineLayer",
        data=records,
        get_source_position=["lon_from", "lat_from"],
        get_target_position=["lon_to", "lat_to"],
        get_color=["_r", "_g", "_b", "_a"],
        get_width=4,
        width_min_pixels=2,
        pickable=True,
        auto_highlight=True,
    )]

    if substations is not None and len(substations) > 0:
        sub_df = substations.copy()
        sub_keep = [c for c in sub_df.columns
                    if not isinstance(sub_df[c].iloc[0] if len(sub_df) > 0 else 0,
                                      (list, dict))]
        sub_df = sub_df[sub_keep]
        sub_records = sub_df.to_dict(orient="records")
        for rec in sub_records:
            for k, v in rec.items():
                if isinstance(v, (np.integer,)):
                    rec[k] = int(v)
                elif isinstance(v, (np.floating,)):
                    rec[k] = float(v)
        layers.append(pdk.Layer(
            "ColumnLayer", data=sub_records,
            get_position=["longitude", "latitude"],
            get_elevation="capacity_mva", elevation_scale=50, radius=150,
            get_fill_color=[220, 30, 30, 200],
            pickable=True, auto_highlight=True,
        ))

    center_lat = float(df["lat_from"].mean())
    center_lon = float(df["lon_from"].mean())

    return pdk.Deck(
        layers=layers,
        initial_view_state=pdk.ViewState(
            latitude=center_lat, longitude=center_lon,
            zoom=11, pitch=45, bearing=0,
        ),
        tooltip={"html": "<b>{span_id}</b><br>Feeder: {feeder_id}<br>"
                         "{conductor_type}<br>{voltage_class}<br>"
                         "Span: {span_length_m}m",
                 "style": {"backgroundColor": "#333", "color": "white"}},
        map_style="mapbox://styles/mapbox/dark-v10",
    )


# ═══════════════════════════════════════════════════════════════════════════
# 6. MP4 generation
# ═══════════════════════════════════════════════════════════════════════════


def generate_mp4(
    hazard_df: pd.DataFrame,
    hazard_col: str = "hazard_index",
    conductors: pd.DataFrame | None = None,
    output_path: str | Path = "hazard_animation.mp4",
    title: str = "Hazard Animation",
    fps: int = 3,
    dpi: int = 120,
    figsize: tuple[int, int] = (12, 10),
) -> Path:
    """Render a frame-per-day MP4 using matplotlib + imageio-ffmpeg."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.animation as animation

    # Set ffmpeg path from imageio-ffmpeg
    try:
        import imageio_ffmpeg
        plt.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        pass  # hope system ffmpeg is available

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df = hazard_df.copy()
    lat_col = _resolve_col(df, "centroid_lat", ["latitude", "lat"])
    lon_col = _resolve_col(df, "centroid_lon", ["longitude", "lon"])
    date_col = _resolve_col(df, "date", ["timestamp"])
    df["_date_ts"] = pd.to_datetime(df[date_col])
    dates = sorted(df["_date_ts"].unique())

    fig, ax = plt.subplots(figsize=figsize)

    def _draw(frame_idx: int):
        ax.clear()
        d = dates[frame_idx]
        day = df[df["_date_ts"] == d]
        if conductors is not None:
            for _, s in conductors.iterrows():
                ax.plot([s["lon_from"], s["lon_to"]],
                        [s["lat_from"], s["lat_to"]],
                        color="#888", lw=0.5, alpha=0.5)
        ax.scatter(day[lon_col], day[lat_col], c=day[hazard_col],
                   cmap="YlOrRd", vmin=0, vmax=1, s=40,
                   edgecolors="black", lw=0.3)
        ax.set_title(f"{title} — {pd.Timestamp(d).strftime('%Y-%m-%d')}")
        ax.set_xlabel("Longitude")
        ax.set_ylabel("Latitude")

    ani = animation.FuncAnimation(fig, _draw, frames=len(dates),
                                  interval=1000 // fps, blit=False)
    writer = animation.FFMpegWriter(fps=fps)
    ani.save(str(output_path), writer=writer, dpi=dpi)
    plt.close(fig)
    return output_path
