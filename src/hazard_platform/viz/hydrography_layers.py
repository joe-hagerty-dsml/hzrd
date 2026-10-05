"""Draw surveyed hydrography as toggleable map layers.

What this draws, against what the derived overlays draw
-------------------------------------------------------

:mod:`hazard_platform.viz.terrain_3d` draws the *derived* classes from
:mod:`hazard_platform.sources.hydrography`: per-cell flags for "near tidal
water", "near a lake", "carries a modelled channel", "wet". Those are 174 m
hexagons and a D8 flow network, which is what the flood model actually routes
through - a useful thing to see and not a map of the water.

This draws the surveyed features from
:mod:`hazard_platform.sources.nhd`: the actual ocean and bay polygons, lake
and reservoir outlines, river and stream centrelines, and wetland polygons.
Geometry a reader can point at and name - Narragansett Bay, Alexander Lake,
Abbott Run.

Keeping both on one map is the point. Where the modelled D8 channels follow
the surveyed centrelines, the flood model is routing water down the real
valleys; where they diverge, that is the model's routing you are looking at,
and knowing it is worth more than a tidier map.

Why polygons become line traces and not fill layers
---------------------------------------------------

Plotly can draw GeoJSON as a mapbox ``layers`` entry, which fills properly but
is **not toggleable from the legend** - layers are layout, and the legend only
toggles traces. Since being able to switch each theme on and off is the whole
requirement, each theme is emitted as a ``Scattermapbox`` trace instead, with
polygon rings drawn as closed lines separated by ``None``.

The cost is honest: outlines rather than filled water. The gain is that one
click hides every river, and on a page with no basemap an outline reads better
over the hazard colour than a translucent fill would anyway.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

logger = logging.getLogger(__name__)

__all__ = [
    "HYDRO_LAYER_STYLE",
    "HydroLayer",
    "add_hydrography_traces",
    "hydrography_3d_traces",
    "hydrography_feature_traces",
]


@dataclass(frozen=True)
class HydroLayer:
    """How one surveyed theme is drawn, and what it means for flooding."""

    key: str
    label: str
    color: str
    width: float
    note: str
    #: Drawn hidden by default. Rivers and wetlands are dense enough that
    #: showing everything at once hides the hazard underneath, so the two
    #: densest start off and the reader turns them on.
    start_visible: bool = True


#: Order matters: these are added in drawing order, so the big ocean polygons
#: go down first and the thin river lines last, on top.
HYDRO_LAYER_STYLE: tuple[HydroLayer, ...] = (
    HydroLayer(
        "ocean", "Ocean / sea / bay (NHD)", "#1f4e79", 1.6,
        "floods from the sea: surge and tide, independent of upstream rain",
    ),
    HydroLayer(
        "lakes", "Lakes & reservoirs (NHD)", "#2b7bba", 1.1,
        "floods with the lake level, which lags its own catchment",
    ),
    HydroLayer(
        "nhd_wetlands", "Wetlands — swamp/marsh (NHD)", "#78c679", 1.0,
        "already saturated: little storage left to absorb rainfall",
    ),
    HydroLayer(
        "nwi_wetlands", "Wetlands — NWI 25+ acres", "#41ab5d", 0.9,
        "the authoritative inventory; Rhode Island holds 50 844 polygons so "
        "this is the 878 at 25 acres and up",
        start_visible=False,
    ),
    HydroLayer(
        "rivers", "Rivers & streams (NHD)", "#08519c", 1.2,
        "surveyed centrelines - compare these against the model's own D8 "
        "channels, which are a separate toggle",
        start_visible=False,
    ),
)

#: Property keys a feature's name might live under. NHD uses ``GNIS_Name``,
#: which the GeoJSON writer upper-cases; NWI table-prefixes everything.
_NAME_KEYS = (
    "GNIS_Name", "GNIS_NAME", "Wetlands.WETLAND_TYPE", "WETLAND_TYPE",
)


def _feature_name(properties: dict) -> str:
    for key in _NAME_KEYS:
        value = properties.get(key)
        if value and str(value).strip():
            return str(value).strip()
    return ""


def _ring_coordinates(geometry: dict) -> tuple[list[float], list[float]]:
    """Flatten any GeoJSON geometry into one lon/lat pair of polyline arrays.

    Separate parts are joined by ``None``, which plotly renders as a break
    rather than a line across the map. Without the break every lake in the
    state would be connected to the next one by a spurious segment.
    """
    lons: list[float] = []
    lats: list[float] = []

    def line(coords: list) -> None:
        for point in coords:
            lons.append(float(point[0]))
            lats.append(float(point[1]))
        lons.append(None)
        lats.append(None)

    kind = geometry.get("type")
    coordinates = geometry.get("coordinates") or []
    if kind == "LineString":
        line(coordinates)
    elif kind == "MultiLineString":
        for part in coordinates:
            line(part)
    elif kind == "Polygon":
        for ring in coordinates:
            line(ring)
    elif kind == "MultiPolygon":
        for polygon in coordinates:
            for ring in polygon:
                line(ring)
    else:
        logger.debug("unhandled geometry type %s", kind)
    return lons, lats


def hydrography_feature_traces(
    collections: dict[str, dict],
    *,
    layers: tuple[HydroLayer, ...] = HYDRO_LAYER_STYLE,
    max_label_names: int = 40,
) -> list[object]:
    """One ``Scattermapbox`` trace per theme present in ``collections``.

    ``collections`` is the output of
    :func:`hazard_platform.sources.nhd.fetch_hydrography`. A theme absent from
    it is skipped rather than drawn empty - the difference between "no lakes
    here" and "the lake service was down" is kept by the reader logging it,
    not by inventing a legend entry.
    """
    import plotly.graph_objects as go

    traces: list[object] = []
    for layer in layers:
        collection = collections.get(layer.key)
        if not collection or not collection.get("features"):
            continue
        lons: list[float] = []
        lats: list[float] = []
        names: list[str] = []
        for feature in collection["features"]:
            geometry = feature.get("geometry")
            if not geometry:
                continue
            part_lons, part_lats = _ring_coordinates(geometry)
            if not part_lons:
                continue
            lons.extend(part_lons)
            lats.extend(part_lats)
            name = _feature_name(feature.get("properties") or {})
            if name and name not in names and len(names) < max_label_names:
                names.append(name)
        if not lons:
            continue
        count = len(collection["features"])
        traces.append(go.Scattermapbox(
            lon=lons, lat=lats, mode="lines",
            line={"color": layer.color, "width": layer.width},
            name=f"{layer.label} ({count})",
            legendgroup="surveyed",
            visible=True if layer.start_visible else "legendonly",
            hoverinfo="skip",
        ))
        logger.info(
            "hydrography layer %s: %d features, %d vertices%s",
            layer.key, count, len(lons),
            f" (e.g. {', '.join(names[:3])})" if names else "",
        )
    return traces


def hydrography_3d_traces(
    collections: dict[str, dict],
    *,
    mesh_lon: object,
    mesh_lat: object,
    elevation: object,
    z_exaggeration: float,
    lift_m: float = 60.0,
    layers: tuple[HydroLayer, ...] = HYDRO_LAYER_STYLE,
) -> list[object]:
    """The same surveyed themes as 3D polylines, draped onto the terrain.

    Each vertex is given the elevation of the terrain surface beneath it,
    sampled from the interpolated mesh the surface itself was built from -
    so a river follows its valley floor instead of floating on a plane. A
    constant ``lift_m`` then raises the line clear of the surface, because a
    line drawn exactly on a surface disappears into it at grazing camera
    angles.

    Sampled from the SAME mesh rather than re-interpolated from the cells:
    re-interpolating would put the lines a few metres off the surface they are
    meant to sit on, and that reads as a floating or buried river rather than
    as an interpolation difference.

    Vertices outside the mesh are DROPPED (left NaN), which breaks the line at
    the edge of the plotted terrain. The features are fetched for the whole
    state while the surface covers only the hazard cells' box, so there are
    always some. Two alternatives were wrong:

    * ``fill_value=None`` *linearly extrapolates* the edge gradient without
      limit - not the nearest-edge value it reads like. Measured on RI, that
      put NWI wetland vertices at **+70,809 m** and ocean ring vertices at
      **-5,373 m** on a surface spanning 0-234 m. With no explicit z range the
      scene then auto-ranged to the outlier and the terrain collapsed to a
      flat sheet: a total loss of the view, from geometry far off-screen.
    * Clamping to the edge draws a false shoreline pinned to the box boundary,
      which looks like real survey data and is not.
    """
    import numpy as np
    import plotly.graph_objects as go
    from scipy.interpolate import RegularGridInterpolator

    lon_axis = np.asarray(mesh_lon)[0, :]
    lat_axis = np.asarray(mesh_lat)[:, 0]
    grid = np.asarray(elevation, dtype=float)
    # RegularGridInterpolator needs ascending axes; the latitude mesh may run
    # either way depending on how the surface was built.
    if lat_axis[0] > lat_axis[-1]:
        lat_axis = lat_axis[::-1]
        grid = grid[::-1, :]
    sampler = RegularGridInterpolator(
        (lat_axis, lon_axis), grid,
        bounds_error=False, fill_value=np.nan,
    )
    lat_bounds = (lat_axis[0], lat_axis[-1])
    lon_bounds = (lon_axis[0], lon_axis[-1])

    traces: list[object] = []
    for layer in layers:
        collection = collections.get(layer.key)
        if not collection or not collection.get("features"):
            continue
        lons: list[float] = []
        lats: list[float] = []
        for feature in collection["features"]:
            geometry = feature.get("geometry")
            if not geometry:
                continue
            part_lons, part_lats = _ring_coordinates(geometry)
            lons.extend(part_lons)
            lats.extend(part_lats)
        if not lons:
            continue
        lon_array = np.array(
            [np.nan if v is None else v for v in lons], dtype=float,
        )
        lat_array = np.array(
            [np.nan if v is None else v for v in lats], dtype=float,
        )
        heights = np.full(lon_array.shape, np.nan)
        # In-bounds explicitly, rather than relying on what the interpolator
        # happens to do off-grid.
        valid = (
            np.isfinite(lon_array)
            & np.isfinite(lat_array)
            & (lat_array >= lat_bounds[0]) & (lat_array <= lat_bounds[1])
            & (lon_array >= lon_bounds[0]) & (lon_array <= lon_bounds[1])
        )
        if valid.any():
            sampled = sampler(
                np.column_stack([lat_array[valid], lon_array[valid]]),
            )
            heights[valid] = np.asarray(sampled, dtype=float)
        if not np.isfinite(heights).any():
            # Every feature of this theme lies outside the plotted terrain, so
            # nothing would be drawn. Listing it in the legend anyway sends the
            # reader hunting for a trace that is correctly absent.
            continue
        traces.append(go.Scatter3d(
            x=lon_array, y=lat_array,
            z=heights * z_exaggeration + lift_m,
            mode="lines",
            line={"color": layer.color, "width": max(layer.width, 1.0)},
            name=f"{layer.label} ({len(collection['features'])})",
            legendgroup="surveyed",
            visible=True if layer.start_visible else "legendonly",
            hoverinfo="skip",
        ))
    return traces


def add_hydrography_traces(
    figure: object,
    collections: dict[str, dict],
    *,
    layers: tuple[HydroLayer, ...] = HYDRO_LAYER_STYLE,
) -> object:
    """Add the surveyed-hydrography traces to an existing mapbox figure."""
    for trace in hydrography_feature_traces(collections, layers=layers):
        figure.add_trace(trace)
    return figure
