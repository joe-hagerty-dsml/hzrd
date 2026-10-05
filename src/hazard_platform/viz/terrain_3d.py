"""3D hazard-over-terrain surfaces, with toggleable hydrographic overlays.

What this adds over ``viz.three_d``
-----------------------------------

``three_d.surface_plot`` renders a hazard field as a surface whose *height* is
the hazard. That answers "where is it high" and loses the terrain. Here the
height is the **real elevation** from the DEM and the hazard is draped over it
as colour, so the two can be read against each other: a flood index high on a
valley floor and a flood index high on a hilltop look completely different and
should.

The hydrographic overlays answer the question a hazard choropleth cannot. "High
flood hazard" means something different on a tidal shore, at a lake margin,
beside a stream and in a wetland - the first floods from the sea, the second
from a lake level, the third from its own catchment, and the fourth is already
wet. :mod:`hazard_platform.sources.hydrography` separates them; this draws them
as separate toggleable traces so a reader can switch each on and off.

Why traces rather than a blended raster
---------------------------------------

Each overlay is its own plotly trace, which makes it toggleable from the legend
with no callback and no server. Blending the classes into one coloured surface
would be prettier and would destroy the mixtures: a river mouth is both tidal
and stream-bearing, and a single colour has to pick one. The classes here are
deliberately not exclusive for the same reason.

Reading the vertical exaggeration
---------------------------------

Rhode Island spans 247 m of relief over 70 km, so a true-scale 3D surface is
visually flat - the terrain is a 0.35 % grade. Every surface here is therefore
vertically exaggerated, and :data:`DEFAULT_Z_EXAGGERATION` is stamped into the
axis title rather than left for the reader to infer, because an unlabelled
exaggerated surface invites reading cliffs into gentle slopes.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from scipy.interpolate import griddata

logger = logging.getLogger(__name__)

__all__ = [
    "DEFAULT_Z_EXAGGERATION",
    "HYDROGRAPHY_STYLE",
    "WIND_EXPOSURE_STYLE",
    "aggregate_to_resolution",
    "hazard_over_terrain",
    "hydrography_map",
]

#: Vertical exaggeration applied to every 3D terrain surface, and written into
#: the axis title. See the module docstring: at true scale Rhode Island's
#: 247 m of relief over 70 km is a 0.35 % grade and reads as a flat sheet.
DEFAULT_Z_EXAGGERATION = 30.0

#: Grid resolution for the interpolated surface. 120 x 120 over a state is
#: ~600 m a side - coarser than the H3 res-9 cells it interpolates from, which
#: is the point: the surface is a backdrop for the hazard colour, and a finer
#: mesh costs page weight without adding anything a reader can see.
DEFAULT_GRID = 120

#: Per-class marker styling for the hydrographic overlays. Colours follow the
#: NLCD convention closely enough to be familiar - open water blue, wetland
#: desaturated blue-green - while staying distinguishable from the hazard
#: colour scales they sit on top of.
HYDROGRAPHY_STYLE: dict[str, dict[str, object]] = {
    "tidal_coast": {
        "label": "Tidal shore (ocean / sea)",
        "color": "#1f4e79",
        "symbol": "circle",
        "size": 3.2,
        "note": "floods from the sea: surge and tide, not upstream rainfall",
    },
    "great_lake_coast": {
        "label": "Great-lake shore",
        "color": "#2b7bba",
        "symbol": "circle",
        "size": 3.2,
        "note": "large-fetch lake margin: seiche and wave setup",
    },
    "inland_lake_coast": {
        "label": "Inland-lake shore",
        "color": "#6baed6",
        "symbol": "diamond",
        "size": 3.0,
        "note": "floods with the lake level, which lags its own catchment",
    },
    "stream": {
        "label": "Modelled channel",
        "color": "#08519c",
        "symbol": "cross",
        "size": 2.6,
        "note": "D8 flow accumulation above threshold - the model's own "
                "channel network, not a surveyed one",
    },
    "wetland": {
        "label": "Wetland",
        "color": "#78c679",
        "symbol": "square",
        "size": 2.8,
        "note": "already saturated: little storage left to absorb rainfall",
    },
}

#: Per-class styling for the wind-exposure overlays - the terrain analogue of
#: hydrography, for the hazards where exposure rather than water is the story.
#:
#: Hydrography answers "what kind of water is this cell near". For wind the
#: equivalent question is "does this cell stand in the flow or out of it", and
#: the two parameters that answer it are both measured by
#: :mod:`hazard_platform.foundation.terrain.raster_kernels`:
#:
#: * ``shelter_sx_deg`` is Winstral's upwind horizon angle. **Negative means
#:   the cell stands above everything upwind** - a summit or a windward
#:   shoulder - and positive means terrain rises upwind of it. Clipping that at
#:   zero, which is the obvious thing to do to a "shelter" measure, would make
#:   a hilltop indistinguishable from a plain.
#: * ``sky_view_factor`` is the fraction of hemisphere visible, so a confined
#:   valley floor scores low and an open summit scores near 1.
#:
#: Unlike the hydrographic classes these two ARE close to complementary, so the
#: thresholds leave a deliberate gap: a cell that is neither clearly exposed
#: nor clearly sheltered is drawn as neither rather than forced into one.
WIND_EXPOSURE_STYLE: dict[str, dict[str, object]] = {
    "exposed_ridge": {
        "label": "Exposed (stands above its upwind terrain)",
        "color": "#d7301f",
        "symbol": "diamond",
        "size": 3.2,
        "note": "negative Winstral Sx: nothing upwind shelters it, so the "
                "gradient wind reaches the surface",
    },
    "sheltered_valley": {
        "label": "Sheltered (terrain rises upwind)",
        "color": "#4575b4",
        "symbol": "circle",
        "size": 3.0,
        "note": "positive Sx with a closed sky view: in the lee, and "
                "ventilated less",
    },
    "open_horizon": {
        "label": "Open horizon (high sky view)",
        "color": "#fdae61",
        "symbol": "square",
        "size": 2.8,
        "note": "little terrain in any direction - fetch is unobstructed",
    },
}

#: Column each overlay class is drawn from, and the fraction a cell needs
#: before it is drawn at all.
_OVERLAY_COLUMNS: dict[str, tuple[str, float]] = {
    "tidal_coast": ("tidal_coast_fraction", 0.02),
    "great_lake_coast": ("great_lake_coast_fraction", 0.02),
    "inland_lake_coast": ("inland_lake_coast_fraction", 0.02),
    "stream": ("stream_fraction", 0.01),
    "wetland": ("wetland_fraction", 0.10),
}

#: Thresholds for the wind-exposure classes, as ``(column, comparison, value)``.
#: The gap between the exposed and sheltered Sx cuts is deliberate; see
#: :data:`WIND_EXPOSURE_STYLE`.
_EXPOSURE_RULES: dict[str, tuple[str, str, float]] = {
    "exposed_ridge": ("shelter_sx_deg", "<=", 0.0),
    "sheltered_valley": ("shelter_sx_deg", ">=", 3.0),
    "open_horizon": ("sky_view_factor", ">=", 0.99),
}


#: Columns aggregated by area-weighted mean rather than plain mean when a cell
#: frame is coarsened. Everything else is a plain mean.
_PIXEL_WEIGHT_COLUMNS = ("land_pixels", "hydrography_pixels", "flow_pixels")


def aggregate_to_resolution(
    frame: pd.DataFrame,
    target_resolution: int,
    *,
    cell_col: str = "h3_index",
) -> pd.DataFrame:
    """Roll a per-cell frame up to a coarser H3 resolution.

    Needed because the resolution a frame is *named* for is not always the
    resolution it holds. The cumulative dashboard's gold carries a column
    called ``h3_index_res9`` whose values are res-**8** cells, so joining a
    genuine res-9 terrain frame to it on cell id matches **zero rows** - and
    silently, since a merge on disjoint keys is an empty frame rather than an
    error.

    So the resolution is read off the cells themselves with
    ``h3.get_resolution`` and the finer frame is rolled up to the coarser one,
    rather than either side being trusted to be what its column name says.
    ``examples/real_support.grid_resolution`` had already reached the same
    conclusion for the same reason - "every builder renames its index column to
    ``h3_index_res9`` whatever the actual resolution is" - so this is a known
    hazard of these frames rather than a one-off.

    Pixel-count columns are summed; everything else is weighted by
    ``land_pixels`` where present and plain-averaged otherwise, so a cell
    holding a sliver of shoreline does not count as much as a full one.
    """
    import h3

    if frame.empty or cell_col not in frame.columns:
        return frame
    present = int(h3.get_resolution(str(frame[cell_col].iloc[0])))
    if present == target_resolution:
        return frame
    if present < target_resolution:
        raise ValueError(
            f"cannot refine res {present} up to res {target_resolution}; "
            "aggregate the coarser side instead",
        )
    out = frame.copy()
    out[cell_col] = [
        h3.cell_to_parent(str(c), target_resolution) for c in out[cell_col]
    ]
    numeric = [
        c for c in out.columns
        if c != cell_col and pd.api.types.is_numeric_dtype(out[c])
    ]
    weight = "land_pixels" if "land_pixels" in out.columns else None
    grouped: list[pd.DataFrame] = []
    sums = [c for c in _PIXEL_WEIGHT_COLUMNS if c in numeric]
    if sums:
        grouped.append(out.groupby(cell_col)[sums].sum())
    plain = [c for c in numeric if c not in sums]
    if plain:
        if weight is not None:
            def _weighted(part: pd.DataFrame) -> pd.Series:
                # NaN-aware per COLUMN, not per row. `dem.cell_terrain` is an
                # outer join of a fine surface pass and a coarse flow pass, so
                # 2 149 of 46 427 cells legitimately have an elevation and no
                # routed hydrology or the reverse. Weighting with the NaNs left
                # in let ONE unmeasured child void its whole parent - 45 of
                # 3 544 res-8 cells came back NaN - and a NaN elevation is a
                # hole in the rendered surface rather than an error anyone sees.
                raw_weight = part[weight].to_numpy(dtype=float)
                values: dict[str, float] = {}
                for column in plain:
                    series = part[column].to_numpy(dtype=float)
                    good = np.isfinite(series)
                    if not good.any():
                        values[column] = float("nan")
                        continue
                    w = np.where(
                        good & np.isfinite(raw_weight), raw_weight, 0.0,
                    )
                    total = w.sum()
                    values[column] = (
                        float(np.sum(series[good] * w[good]) / total)
                        if total > 0 else float(np.mean(series[good]))
                    )
                return pd.Series(values)
            grouped.append(
                out.groupby(cell_col)[[*plain, weight]].apply(_weighted),
            )
        else:
            grouped.append(out.groupby(cell_col)[plain].mean())
    merged = pd.concat(grouped, axis=1).reset_index()
    logger.info(
        "aggregated %d res-%d cells to %d res-%d cells",
        len(frame), present, len(merged), target_resolution,
    )
    return merged


def _interpolate(
    frame: pd.DataFrame, column: str, *, n_grid: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Scattered cell values onto a regular lon/lat mesh."""
    lon = frame["centroid_lon"].to_numpy(dtype=float)
    lat = frame["centroid_lat"].to_numpy(dtype=float)
    value = frame[column].to_numpy(dtype=float)
    keep = np.isfinite(lon) & np.isfinite(lat) & np.isfinite(value)
    if keep.sum() < 4:
        raise ValueError(
            f"only {int(keep.sum())} finite rows for {column}; need at least 4 "
            "to interpolate a surface",
        )
    grid_lon = np.linspace(lon[keep].min(), lon[keep].max(), n_grid)
    grid_lat = np.linspace(lat[keep].min(), lat[keep].max(), n_grid)
    mesh_lon, mesh_lat = np.meshgrid(grid_lon, grid_lat)
    # Linear first, then nearest only to fill the convex-hull gaps, so the
    # interior is interpolated and the edges are not invented.
    surface = griddata(
        (lon[keep], lat[keep]), value[keep], (mesh_lon, mesh_lat),
        method="linear",
    )
    holes = ~np.isfinite(surface)
    if holes.any():
        surface[holes] = griddata(
            (lon[keep], lat[keep]), value[keep],
            (mesh_lon[holes], mesh_lat[holes]), method="nearest",
        )
    return mesh_lon, mesh_lat, surface


def hazard_over_terrain(
    frame: pd.DataFrame,
    *,
    hazard_col: str,
    elevation_col: str = "elevation_m",
    hydrography: pd.DataFrame | None = None,
    overlays: tuple[str, ...] = tuple(_OVERLAY_COLUMNS),
    exposure_overlays: tuple[str, ...] = (),
    surveyed: dict[str, dict] | None = None,
    color_scale: str = "YlOrRd",
    z_exaggeration: float = DEFAULT_Z_EXAGGERATION,
    n_grid: int = DEFAULT_GRID,
    title: str | None = None,
    height: int = 620,
) -> object:
    """A 3D terrain surface with the hazard draped on it as colour.

    ``frame`` needs ``centroid_lat``, ``centroid_lon``, ``elevation_col`` and
    ``hazard_col``, one row per cell. ``hydrography`` is the per-cell frame from
    :func:`hazard_platform.sources.hydrography.cell_hydrography`, joined on
    ``h3_index``; each requested class becomes its own toggleable trace.

    Height is elevation and colour is hazard, never the other way round. The
    alternative - height as hazard - is what ``viz.three_d`` already does, and
    it cannot show that the same index value means different things on a valley
    floor and on a ridge.
    """
    import plotly.graph_objects as go

    for column in ("centroid_lat", "centroid_lon", elevation_col, hazard_col):
        if column not in frame.columns:
            raise KeyError(f"frame is missing {column!r}")
    usable = frame[
        frame[elevation_col].notna() & frame[hazard_col].notna()
    ].copy()
    if usable.empty:
        raise ValueError("no rows with both an elevation and a hazard value")

    mesh_lon, mesh_lat, elevation = _interpolate(
        usable, elevation_col, n_grid=n_grid,
    )
    _, _, hazard = _interpolate(usable, hazard_col, n_grid=n_grid)

    figure = go.Figure()
    figure.add_trace(go.Surface(
        x=mesh_lon, y=mesh_lat, z=elevation * z_exaggeration,
        surfacecolor=hazard,
        colorscale=color_scale,
        name="hazard over terrain",
        colorbar={"title": {"text": hazard_col, "side": "right"}, "len": 0.6},
        hovertemplate=(
            "lon %{x:.3f}<br>lat %{y:.3f}"
            f"<br>{elevation_col} %{{customdata:.0f}} m"
            f"<br>{hazard_col} %{{surfacecolor:.3f}}<extra></extra>"
        ),
        customdata=elevation,
        lighting={"ambient": 0.75, "diffuse": 0.5, "specular": 0.1},
        contours={"z": {"show": False}},
    ))

    drawn: list[str] = []
    if hydrography is not None and not hydrography.empty:
        joined = usable.merge(
            hydrography, on="h3_index", how="left", suffixes=("", "_hyd"),
        )
        for name in overlays:
            column, floor = _OVERLAY_COLUMNS[name]
            if column not in joined.columns:
                continue
            hit = joined[joined[column].fillna(0.0) >= floor]
            if hit.empty:
                continue
            style = HYDROGRAPHY_STYLE[name]
            figure.add_trace(go.Scatter3d(
                x=hit["centroid_lon"], y=hit["centroid_lat"],
                # Lifted clear of the surface so the markers are not buried in
                # it at grazing camera angles.
                z=hit[elevation_col] * z_exaggeration + 220.0,
                mode="markers",
                marker={
                    "size": style["size"], "color": style["color"],
                    "symbol": style["symbol"], "opacity": 0.85,
                },
                name=f"{style['label']} ({len(hit)})",
                legendgroup="hydrography",
                hovertemplate=(
                    f"{style['label']}<br>%{{text}}<extra></extra>"
                ),
                text=[
                    f"{column} {v:.0%}" for v in hit[column].fillna(0.0)
                ],
            ))
            drawn.append(name)
        logger.info(
            "terrain 3D: %d hydrography overlays drawn (%s)",
            len(drawn), ", ".join(drawn) or "none",
        )

    # Wind-exposure overlays come off the terrain frame itself rather than a
    # separate hydrography frame, because Sx and sky view are terrain
    # parameters the DEM reader already produces per cell.
    for name in exposure_overlays:
        column, comparison, threshold = _EXPOSURE_RULES[name]
        if column not in usable.columns:
            logger.info(
                "exposure overlay %s skipped: no %s column", name, column,
            )
            continue
        values = usable[column]
        hit = usable[
            values <= threshold if comparison == "<=" else values >= threshold
        ]
        if hit.empty:
            continue
        style = WIND_EXPOSURE_STYLE[name]
        figure.add_trace(go.Scatter3d(
            x=hit["centroid_lon"], y=hit["centroid_lat"],
            z=hit[elevation_col] * z_exaggeration + 220.0,
            mode="markers",
            marker={
                "size": style["size"], "color": style["color"],
                "symbol": style["symbol"], "opacity": 0.8,
            },
            name=f"{style['label']} ({len(hit)})",
            legendgroup="exposure",
            hovertemplate=f"{style['label']}<br>%{{text}}<extra></extra>",
            text=[f"{column} {v:.2f}" for v in hit[column]],
        ))
        drawn.append(name)

    # Surveyed hydrography draped onto the same surface. Sampled from this
    # figure's own mesh so a river sits on its valley floor rather than a few
    # metres off the surface it is meant to follow.
    if surveyed:
        from hazard_platform.viz import hydrography_layers as _hydro

        for trace in _hydro.hydrography_3d_traces(
            surveyed, mesh_lon=mesh_lon, mesh_lat=mesh_lat,
            elevation=elevation, z_exaggeration=z_exaggeration,
        ):
            figure.add_trace(trace)
            drawn.append(trace.name)

    figure.update_layout(
        title=title or f"{hazard_col} draped over terrain",
        height=height,
        margin={"l": 0, "r": 0, "t": 48, "b": 0},
        scene={
            "xaxis_title": "longitude",
            "yaxis_title": "latitude",
            "zaxis_title": f"elevation (m) x{z_exaggeration:g} exaggerated",
            # Pinned to the SURFACE, not auto-ranged. An overlay trace with one
            # stray vertex otherwise stretches the whole scene and flattens the
            # terrain to a sheet - which is how the hydrography extrapolation
            # defect destroyed the view rather than merely drawing a bad line.
            "zaxis_range": _z_range(elevation, z_exaggeration),
            "aspectmode": "manual",
            "aspectratio": {"x": 1.0, "y": 1.0, "z": 0.42},
            "camera": {"eye": {"x": 1.5, "y": -1.5, "z": 0.9}},
        },
        legend={
            "orientation": "h", "yanchor": "bottom", "y": -0.08,
            "title": {"text": "Click a class to toggle it"},
        },
    )
    return figure


def _z_range(elevation: object, z_exaggeration: float) -> list[float] | None:
    """The plotted z extent of the surface, with a little headroom.

    Headroom covers the lift that keeps draped lines clear of the surface; a
    range clipped exactly to the surface would hide the highest of them.
    """
    import numpy as np

    low = float(np.nanmin(elevation)) * z_exaggeration
    high = float(np.nanmax(elevation)) * z_exaggeration
    if not np.isfinite(low) or not np.isfinite(high) or high <= low:
        return None  # nothing to pin to; let plotly decide
    pad = 0.06 * (high - low)
    return [low - pad, high + pad]


def hydrography_map(
    frame: pd.DataFrame,
    hydrography: pd.DataFrame,
    *,
    overlays: tuple[str, ...] = tuple(_OVERLAY_COLUMNS),
    mapbox_style: str | None = None,
    outline: object = None,
    title: str | None = None,
    height: int = 560,
    zoom: float = 7.4,
) -> object:
    """A 2D hydrographic class map, one toggleable trace per class.

    The flat companion to :func:`hazard_over_terrain`: the same classes laid
    out geographically, where distances are readable and the 3D camera is not
    in the way.

    ``mapbox_style`` defaults to :data:`~hazard_platform.viz.offline.OFFLINE_BASEMAP`,
    which requests no tiles. A tiled style makes the page fetch raster imagery
    at render time and show nothing wherever that host is blocked. With no
    basemap there is no coastline under the markers, so pass ``outline`` - any
    shapely geometry - or the reader is looking at points in empty space.
    """
    import plotly.graph_objects as go

    from hazard_platform.viz import offline as _offline

    joined = frame.merge(
        hydrography, on="h3_index", how="inner", suffixes=("", "_hyd"),
    )
    if joined.empty:
        raise ValueError("no cells in common between the frame and hydrography")

    figure = go.Figure()
    for name in overlays:
        column, floor = _OVERLAY_COLUMNS[name]
        if column not in joined.columns:
            continue
        hit = joined[joined[column].fillna(0.0) >= floor]
        if hit.empty:
            continue
        style = HYDROGRAPHY_STYLE[name]
        figure.add_trace(go.Scattermapbox(
            lon=hit["centroid_lon"], lat=hit["centroid_lat"],
            mode="markers",
            marker={"size": 7, "color": style["color"], "opacity": 0.8},
            name=f"{style['label']} ({len(hit)})",
            hovertemplate=f"{style['label']}<br>%{{text}}<extra></extra>",
            text=[f"{column} {v:.0%}" for v in hit[column].fillna(0.0)],
        ))
    figure.update_layout(
        title=title or "Hydrographic terrain classes",
        height=height,
        margin={"l": 0, "r": 0, "t": 48, "b": 0},
        mapbox={
            "style": mapbox_style or _offline.OFFLINE_BASEMAP,
            "center": {
                "lon": float(joined["centroid_lon"].mean()),
                "lat": float(joined["centroid_lat"].mean()),
            },
            "zoom": zoom,
            "layers": _offline.state_outline_layer(outline),
        },
        legend={
            "orientation": "h", "yanchor": "bottom", "y": -0.1,
            "title": {"text": "Click a class to toggle it"},
        },
    )
    return figure
