"""GPU-rendered hex maps, via ``plat``.

The Leaflet path in :mod:`hazard_platform.viz.spatial_maps` draws one SVG
polygon per H3 cell, which is the slowest possible shape for this workload: a
state at resolution 9 is hundreds of thousands of cells, and the browser's
layout engine gives up long before the data does.

``plat`` ships cell identifiers and colors as typed arrays and lets the GPU
resolve the geometry. Measured on identical data at ten thousand cells: 0.29 MB
and no DOM nodes, against 9.56 MB and ten thousand of them.

The old entry point still works and still returns a ``folium.Map``; it is
deprecated rather than removed, because a notebook that renders a few hundred
cells has no reason to change.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:  # pragma: no cover
    import pandas as pd

logger = logging.getLogger(__name__)

try:
    import plat

    HAVE_PLAT = True
except ImportError:  # pragma: no cover - exercised by the guard test
    HAVE_PLAT = False

DEFAULT_CELL_COLUMN = "h3_index_res9"


def plat_available() -> bool:
    """Whether the GPU renderer can be used in this environment."""
    return HAVE_PLAT


def _require_plat() -> None:
    if not HAVE_PLAT:  # pragma: no cover
        raise ImportError(
            "GPU hex maps require plat: pip install 'hazard-platform[maps]'. "
            "The Leaflet path in spatial_maps.folium_hex_map needs no extra "
            "dependency but does not scale past roughly ten thousand cells."
        )


def frame_from_hazard(
    df: pd.DataFrame,
    value_col: str,
    *,
    cell_col: str = DEFAULT_CELL_COLUMN,
    date: str | None = None,
) -> Any:
    """Build a ``plat.HexFrame`` from a hazard gold-layer frame.

    Rows whose value is missing are dropped rather than colored: a NaN mapped
    through a color scale produces a plausible shade for a cell that has no
    measurement, which is worse than a gap.
    """
    _require_plat()
    if cell_col not in df.columns:
        raise KeyError(
            f"cell column {cell_col!r} not in frame; columns are {list(df.columns)[:12]}"
        )
    if value_col not in df.columns:
        raise KeyError(f"value column {value_col!r} not in frame")

    data = df
    if date is not None and "date" in data.columns:
        data = data[data["date"].astype(str) == str(date)]
        if data.empty:
            raise ValueError(f"no rows for date {date!r}")

    data = data[[cell_col, value_col]].dropna()
    if data.empty:
        raise ValueError(f"no finite values in {value_col!r} after filtering")

    cells = np.asarray(data[cell_col].astype(str).to_numpy(), dtype=object)
    values = data[value_col].to_numpy(dtype=float)
    return plat.HexFrame(cells, values)


def hex_map(
    df: pd.DataFrame,
    value_col: str = "hazard_index",
    *,
    cell_col: str = DEFAULT_CELL_COLUMN,
    date: str | None = None,
    title: str | None = None,
    subtitle: str | None = None,
    unit: str = "index",
    mode: str = "light",
    renderer: str = "auto",
    domain: tuple[float, float] | None = None,
    elevation: bool = False,
    save_path: Path | str | None = None,
) -> Any:
    """Draw a hazard field over H3 cells.

    Parameters
    ----------
    domain:
        Fix the color scale across maps. Without it the scale fits each frame,
        which makes a quiet month look as severe as a storm - pass the same
        domain whenever two maps will be compared.
    elevation:
        Extrude cells by value. GPU renderer only; the Leaflet fallback ignores
        it rather than approximating a third dimension it cannot draw.
    renderer:
        ``"auto"`` prefers the GPU path and falls back to Leaflet with a
        warning. ``"folium"`` forces the fallback - see plat's renderer notes
        for its limitations, including that CartoDB raster tiles now need an
        API key.
    """
    _require_plat()
    frame = frame_from_hazard(df, value_col, cell_col=cell_col, date=date)

    scale = plat.sequential(domain, mode=mode) if domain else None
    layer = plat.HexLayer(
        name=title or value_col.replace("_", " ").title(),
        frame=frame,
        scale=scale,
        elevation=elevation,
    )

    if subtitle is None:
        resolutions = sorted(frame.resolutions)
        res = resolutions[0] if len(resolutions) == 1 else "mixed"
        subtitle = f"{len(frame):,} cells · H3 r{res}"
        if date:
            subtitle += f" · {date}"

    m = plat.Map(
        title=title or value_col.replace("_", " ").title(),
        subtitle=subtitle,
        mode=mode,
        renderer=renderer,
    ).add(layer, legend=unit)

    if save_path is not None:
        written = m.save(save_path)
        logger.info("Saved hex map to %s (%.0f KB)", written, written.stat().st_size / 1024)
    return m


def asset_overlay(
    m: Any,
    lon: np.ndarray,
    lat: np.ndarray,
    *,
    name: str = "Assets",
    values: np.ndarray | None = None,
    color_slot: int = 3,
    radius_m: float = 500.0,
) -> Any:
    """Add point assets over an existing hazard map.

    Uses a categorical hue rather than a step from the hazard ramp, so assets
    never read as a value on the hazard scale.
    """
    _require_plat()
    frame = plat.PointFrame(lon=lon, lat=lat, values=values)
    m.add(
        plat.PointLayer(
            name=name,
            frame=frame,
            color=plat.categorical(color_slot, mode=m.mode),
            radius_m=radius_m,
            radius_by_value=values is not None,
        )
    )
    return m


def network_map(
    poles: pd.DataFrame,
    conductors: pd.DataFrame,
    substations: pd.DataFrame | None = None,
    equipment: pd.DataFrame | None = None,
    *,
    hazard_col: str | None = None,
    hazard_label: str = "Hazard index",
    title: str = "Utility network",
    mode: str = "light",
    renderer: str = "auto",
    lat_col: str = "latitude",
    lon_col: str = "longitude",
    save_path: Path | str | None = None,
) -> Any:
    """Draw a distribution network: conductors, poles, substations, equipment.

    Each asset class gets its own categorical hue, assigned in fixed order, so
    the classes stay distinguishable when layers are toggled. When
    ``hazard_col`` is present the poles are shaded by it instead and the
    categorical hue is dropped - a point cannot carry two encodings at once
    without one of them lying.

    ``conductors`` is expected to hold one row per span with endpoint columns
    (``from_lat``/``from_lon``/``to_lat``/``to_lon``) or a ``geometry`` column
    of coordinate pairs.
    """
    _require_plat()

    m = plat.Map(
        title=title,
        subtitle=f"{len(poles):,} poles · {len(conductors):,} spans",
        mode=mode,
        renderer=renderer,
    )

    paths = _conductor_paths(conductors, lat_col=lat_col, lon_col=lon_col)
    if paths:
        m.add(
            plat.PathLayer(
                name="Conductors",
                frame=plat.PathFrame(paths),
                color=plat.categorical(1, mode=mode),
                width_m=25.0,
            )
        )

    shade_by_hazard = bool(hazard_col) and hazard_col in poles.columns
    pole_values = poles[hazard_col].to_numpy(dtype=float) if shade_by_hazard else None
    pole_layer = plat.PointLayer(
        name=hazard_label if shade_by_hazard else "Poles",
        frame=plat.PointFrame(
            lon=poles[lon_col].to_numpy(dtype=float),
            lat=poles[lat_col].to_numpy(dtype=float),
            values=pole_values,
        ),
        color=plat.categorical(0, mode=mode),
        radius_m=90.0,
        radius_by_value=False,
    )
    m.add(pole_layer)

    for frame_df, name, slot, radius in (
        (substations, "Substations", 3, 600.0),
        (equipment, "Equipment", 4, 180.0),
    ):
        if frame_df is None or len(frame_df) == 0:
            continue
        m.add(
            plat.PointLayer(
                name=name,
                frame=plat.PointFrame(
                    lon=frame_df[lon_col].to_numpy(dtype=float),
                    lat=frame_df[lat_col].to_numpy(dtype=float),
                ),
                color=plat.categorical(slot, mode=mode),
                radius_m=radius,
            )
        )

    if save_path is not None:
        written = m.save(save_path)
        logger.info("Saved network map to %s (%.0f KB)", written, written.stat().st_size / 1024)
    return m


def _conductor_paths(
    conductors: pd.DataFrame, *, lat_col: str, lon_col: str
) -> list[np.ndarray]:
    """Coerce a span table into lon/lat polylines.

    Two shapes are accepted because both appear in practice: explicit endpoint
    columns, and a geometry column holding coordinate sequences.
    """
    cols = set(conductors.columns)
    endpoints = {"from_lat", "from_lon", "to_lat", "to_lon"}
    if endpoints <= cols:
        return [
            np.array(
                [[row.from_lon, row.from_lat], [row.to_lon, row.to_lat]], dtype=np.float32
            )
            for row in conductors.itertuples()
        ]
    if "geometry" in cols:
        paths = []
        for geom in conductors["geometry"]:
            coords = list(getattr(geom, "coords", geom))
            if len(coords) >= 2:
                paths.append(np.array(coords, dtype=np.float32))
        return paths
    if {lat_col, lon_col} <= cols:
        # A single ordered run of vertices - treat the table as one path.
        return [
            np.column_stack(
                [conductors[lon_col].to_numpy(float), conductors[lat_col].to_numpy(float)]
            ).astype(np.float32)
        ]
    raise KeyError(
        "conductors needs from_lat/from_lon/to_lat/to_lon, a geometry column, "
        f"or {lon_col}/{lat_col}; got {sorted(cols)[:10]}"
    )
