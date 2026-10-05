"""2D maps of the measured terrain itself, with a parameter selector.

The gap this fills
------------------

:mod:`hazard_platform.viz.terrain_3d` drapes a hazard over the DEM, which shows
the hazard *in terrain context* - and shows exactly one terrain parameter, the
elevation it uses as the surface height. The other twenty-eight that
:mod:`hazard_platform.sources.dem` measures appeared nowhere: no slope map, no
height-above-drainage, no wetness index, no hillslope position.

That matters because those are the parameters the terrain work is *about*.
Measured per H3 res-9 cell on Rhode Island, hillslope position, direction,
routed flow and total curvature each carry over 99 % of their variance
independently of elevation and slope - so a page showing only elevation is
showing almost none of what was measured.

One figure, a parameter selector
--------------------------------

Every parameter is a trace and a dropdown switches which is visible, so the
page carries one map the reader drives rather than twenty-eight they scroll
past. That also keeps the colour scale honest: each parameter gets its own,
chosen by whether it is a magnitude or a signed deviation, which a single
shared scale cannot do.

Diverging where zero means something
------------------------------------

Curvature, hillslope position, northness and upwind shelter are all *signed*,
and zero is a real boundary in each: convex against concave, ridge against
valley, north-facing against south, exposed against sheltered. Those get a
diverging scale centred exactly on zero - not on the data's midpoint, which
would move the boundary to wherever the sample happens to sit and put the
colour break in a meaningless place. Magnitudes like slope and elevation get a
sequential scale.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from hazard_platform.viz import offline

logger = logging.getLogger(__name__)

__all__ = [
    "TERRAIN_PARAMETERS",
    "TerrainParameter",
    "terrain_parameter_map",
]


@dataclass(frozen=True)
class TerrainParameter:
    """One mappable terrain parameter and how to render it honestly.

    ``diverging`` means zero is a physical boundary, so the colour scale is
    centred on it rather than on the data's midpoint; see the module docstring.
    """

    column: str
    label: str
    units: str
    meaning: str
    scale: str = "Viridis"
    diverging: bool = False


#: The parameters offered, in the order the dropdown lists them: position and
#: steepness first because they are what a reader looks for, then the
#: hydrology, then form, then exposure.
#:
#: ``tri_m`` is deliberately absent. It correlates 0.993 with mean slope and
#: only 1.4 % of its variance is independent of elevation and slope, so a TRI
#: map is a slope map with a different title - and offering it would imply it
#: says something new.
TERRAIN_PARAMETERS: tuple[TerrainParameter, ...] = (
    TerrainParameter(
        "elevation_m", "Elevation (DEM)", "m",
        "the 3DEP surface itself, averaged over each cell",
        scale="Turbo",
    ),
    TerrainParameter(
        "elevation_range_m", "Relief within the cell", "m",
        "max minus min inside one cell - how much the cell mean is hiding",
        scale="Cividis",
    ),
    TerrainParameter(
        "slope_deg", "Mean slope", "degrees",
        "steepness at pixel scale, averaged over the cell",
        scale="YlOrBr",
    ),
    TerrainParameter(
        "slope_max_deg", "Steepest pixel", "degrees",
        "a 3-degree mean can be a uniform field or a flat one holding a "
        "25-degree embankment, and those fail differently",
        scale="YlOrRd",
    ),
    TerrainParameter(
        "hand_m", "Height above nearest drainage", "m",
        "elevation above the channel the cell drains into. A cell 2 m above "
        "its channel floods whether it sits at 10 m or 300 m, which absolute "
        "elevation cannot distinguish",
        scale="Blues_r",
    ),
    TerrainParameter(
        "twi", "Topographic wetness index", "ln(m)",
        "ln(upslope area / tan slope): high is convergent and "
        "saturation-prone, low is shedding",
        scale="GnBu",
    ),
    TerrainParameter(
        "spi", "Stream power index", "ln(m)",
        "ln(upslope area x tan slope): where concentrated flow scours",
        scale="OrRd",
    ),
    TerrainParameter(
        "flow_accumulation", "Routed flow accumulation", "cells",
        "D8 upslope contributing cells over a depression-filled DEM - the "
        "real routed value, not a proxy",
        scale="Blues",
    ),
    TerrainParameter(
        "tpi_150m", "Hillslope position (150 m)", "m",
        "elevation minus the mean of a 150 m neighbourhood: positive on "
        "ridges, negative in hollows, near zero on a uniform slope at any "
        "steepness",
        scale="RdBu_r", diverging=True,
    ),
    TerrainParameter(
        "tpi_500m", "Landscape position (500 m)", "m",
        "the same at hillslope rather than feature scale",
        scale="RdBu_r", diverging=True,
    ),
    TerrainParameter(
        "plan_curvature", "Plan curvature", "1/m",
        "curvature along the contour: positive converges flow into a hollow, "
        "negative diverges it off a nose. Separates a wet swale from a dry "
        "spur at identical slope and elevation",
        scale="RdYlBu", diverging=True,
    ),
    TerrainParameter(
        "profile_curvature", "Profile curvature", "1/m",
        "curvature down the slope: positive accelerates flow, negative "
        "decelerates and deposits",
        scale="RdYlBu", diverging=True,
    ),
    TerrainParameter(
        "roughness_m", "Residual roughness", "m",
        "RMS departure from the local plane. Detrended, so a smooth "
        "30-degree hillside is not called rough",
        scale="Greys",
    ),
    TerrainParameter(
        "vrm", "Vector ruggedness", "0-1",
        "dispersion of the surface normals: exactly 0 on any tilted plane "
        "however steep, so it asks 'is this ground broken' rather than 'is "
        "it tilted'",
        scale="Magma",
    ),
    TerrainParameter(
        "northness", "Northness", "-1 to 1",
        "sin(slope) x cos(aspect). Aspect is circular and cannot be averaged "
        "or regressed; this is the component that can",
        scale="RdBu", diverging=True,
    ),
    TerrainParameter(
        "heat_load_index", "Heat load index", "relative",
        "McCune & Keon direct-beam radiation load. NOTE: aggregated to a "
        "county it comes out 97.9 % latitude, because averaging folds the "
        "slope and aspect out of it",
        scale="Inferno",
    ),
    TerrainParameter(
        "sky_view_factor", "Sky view factor", "0-1",
        "fraction of hemisphere visible: radiative confinement, for frost "
        "and cold-pool questions",
        scale="Greys_r",
    ),
    TerrainParameter(
        "shelter_sx_deg", "Upwind shelter (Winstral Sx)", "degrees",
        "upwind horizon angle. NEGATIVE means the cell stands above "
        "everything upwind - clipping that at zero would make a hilltop "
        "indistinguishable from a plain",
        scale="RdBu_r", diverging=True,
    ),
)


def _symmetric_range(values: np.ndarray) -> tuple[float, float]:
    """Range centred on zero, so a diverging scale breaks where it should.

    Using the data's own min and max instead would put the colour break at the
    sample midpoint, which for a signed quantity is a meaningless place and
    moves between domains.
    """
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return (-1.0, 1.0)
    # The 99th percentile of magnitude, not the maximum: curvature and TPI are
    # long-tailed, and one outlier cell otherwise flattens the whole map to the
    # middle colour.
    limit = float(np.nanpercentile(np.abs(finite), 99))
    if not np.isfinite(limit) or limit <= 0:
        limit = float(np.nanmax(np.abs(finite))) or 1.0
    return (-limit, limit)


def terrain_parameter_map(
    frame: pd.DataFrame,
    *,
    parameters: tuple[TerrainParameter, ...] = TERRAIN_PARAMETERS,
    outline: object = None,
    title: str | None = None,
    height: int = 620,
    zoom: float = 7.5,
    marker_size: int = 7,
) -> object:
    """One map of the measured terrain, with a dropdown to switch parameter.

    ``frame`` needs ``centroid_lat``, ``centroid_lon`` and whichever parameter
    columns are available; a parameter missing from the frame is skipped rather
    than drawn empty. Returns ``None`` if none of them are present.
    """
    import plotly.graph_objects as go

    for column in ("centroid_lat", "centroid_lon"):
        if column not in frame.columns:
            raise KeyError(f"frame is missing {column!r}")

    usable = [
        parameter for parameter in parameters
        if parameter.column in frame.columns
        and frame[parameter.column].notna().any()
    ]
    if not usable:
        logger.warning("no terrain parameters present; no map drawn")
        return None
    skipped = [
        parameter.column for parameter in parameters if parameter not in usable
    ]
    if skipped:
        logger.info("terrain map: skipped %s (absent)", ", ".join(skipped))

    figure = go.Figure()
    for index, parameter in enumerate(usable):
        values = frame[parameter.column].to_numpy(dtype=float)
        marker: dict[str, object] = {
            "size": marker_size,
            "color": values,
            "colorscale": parameter.scale,
            "opacity": 0.85,
            "colorbar": {
                "title": {"text": f"{parameter.label}<br>({parameter.units})"},
                "len": 0.72,
            },
        }
        if parameter.diverging:
            low, high = _symmetric_range(values)
            marker["cmin"], marker["cmid"], marker["cmax"] = low, 0.0, high
        figure.add_trace(go.Scattermapbox(
            lon=frame["centroid_lon"], lat=frame["centroid_lat"],
            mode="markers", marker=marker,
            name=parameter.label,
            visible=index == 0,
            hovertemplate=(
                f"{parameter.label}: %{{marker.color:.3f}} {parameter.units}"
                "<br>%{lon:.3f}, %{lat:.3f}<extra></extra>"
            ),
        ))

    buttons = [
        {
            "label": parameter.label,
            "method": "update",
            "args": [
                {"visible": [i == index for i in range(len(usable))]},
                {
                    "title": {
                        "text": (
                            f"{parameter.label} ({parameter.units}) "
                            f"&mdash; {parameter.meaning}"
                        ),
                    },
                },
            ],
        }
        for index, parameter in enumerate(usable)
    ]

    first = usable[0]
    figure.update_layout(
        title={
            "text": (
                f"{first.label} ({first.units}) &mdash; {first.meaning}"
            ),
        },
        height=height,
        margin={"l": 0, "r": 0, "t": 96, "b": 0},
        mapbox=offline.offline_mapbox_layout(
            center_lon=float(frame["centroid_lon"].mean()),
            center_lat=float(frame["centroid_lat"].mean()),
            zoom=zoom, outline=outline,
        ),
        updatemenus=[{
            "buttons": buttons,
            "direction": "down",
            "showactive": True,
            "x": 0.0, "xanchor": "left",
            "y": 1.12, "yanchor": "top",
            "bgcolor": "#fff",
            "bordercolor": "#ccc",
        }],
        annotations=[{
            "text": "terrain parameter:",
            "showarrow": False,
            "x": 0.0, "xanchor": "left", "xref": "paper",
            "y": 1.18, "yanchor": "bottom", "yref": "paper",
            "font": {"size": 12, "color": "#666"},
        }],
    )
    logger.info(
        "terrain map: %d parameters selectable (%s)",
        len(usable), ", ".join(p.column for p in usable),
    )
    return figure
