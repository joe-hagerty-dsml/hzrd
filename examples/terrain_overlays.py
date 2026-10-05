"""Section 9 of the dashboards: hazards draped over the DEM, with hydrography.

What this section answers that the choropleths above it cannot
-------------------------------------------------------------

Sections 2 and 7 show the hazard on a flat basemap, which answers "where is it
high". They cannot show *what kind of ground* it is high on, and for flood that
is most of the question: an index of 0.18 on a tidal shore, at a lake margin,
beside a stream and in a wetland describes four different failure modes. The
first floods from the sea, the second with a lake level that lags its own
catchment, the third from its own upstream rainfall, and the fourth is already
saturated with no storage left.

So this section draws the hazard draped over real elevation, with each
hydrographic class as a separate trace a reader can switch on and off. The
classes come from :mod:`hazard_platform.sources.hydrography`, which derives
them from the same 3DEP DEM and NLCD land cover the hazards already read -
including the modelled channel network from the *same* D8 routing, so the
streams a reader sees are the streams the model routes through.

Which hazards get which view
----------------------------

Not every hazard earns the same panel, and giving them all the same one would
imply a relevance that is not there:

* **flood** and **soil** get the full hydrographic treatment, because water
  arriving and standing is what they are about.
* **wind** gets elevation with the hazard draped and shelter context, because
  exposure is a terrain property - but no hydrography, since a stream has
  nothing to do with a gust.
* every other hazard gets the terrain drape alone.

The resolution trap this had to handle
--------------------------------------

The gold frames carry a column named ``h3_index_res9`` whose values are res-**8**
cells. Joining a genuine res-9 terrain frame to it on cell id matched **zero
rows**, and pandas reported that as an empty frame rather than as an error. So
the join goes through
:func:`hazard_platform.viz.terrain_3d.aggregate_to_resolution`, which reads the
resolution off the cells themselves rather than trusting the column name.
"""

from __future__ import annotations

import logging
import sys
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from hazard_platform.sources import dem, nhd
from hazard_platform.sources import hydrography as hydro
from hazard_platform.sources import landcover as lc
from hazard_platform.sources.cache import SourceCache
from hazard_platform.sources.elevation import land_mask
from hazard_platform.sources.raster import RasterWindow
from hazard_platform.viz import hydrography_layers as hlayers
from hazard_platform.viz import terrain_3d as t3
from hazard_platform.viz import terrain_maps as tmaps

sys.path.insert(0, str(Path(__file__).parent))

if TYPE_CHECKING:
    from generate_all_hazards import HazardSpec

logger = logging.getLogger(__name__)

ARTIFACTS = Path(__file__).parent / "demo_outputs" / "terrain_3d"

#: Rhode Island, matching the domain config.
RI_BBOX = (-71.907, 41.146, -71.120, 42.019)

#: Resolution of the raster the hydrography is classified on. 60 m is fine
#: enough to separate a stream from its floodplain and coarse enough that the
#: whole state fits one array, which the connected-component labelling of the
#: water bodies needs.
HYDRO_PX_M = 60.0

#: Surveyed-hydrography themes drawn on the water hazards. ``nwi_wetlands``
#: is included but starts hidden: 878 polygons at 25 acres and up is 90 000
#: vertices, which buries the hazard underneath until a reader asks for it.
SURVEYED_SETS: tuple[str, ...] = (
    "ocean", "lakes", "rivers", "nhd_wetlands", "nwi_wetlands",
)

#: Where the fetched GeoJSON is cached. Shared across every page.
NHD_CACHE = Path(__file__).parent / "demo_outputs" / "cache" / "nhd"


def build_surveyed_hydrography(
    bbox: tuple[float, float, float, float] = RI_BBOX,
    *,
    sets: tuple[str, ...] = SURVEYED_SETS,
    cache_dir: Path = NHD_CACHE,
) -> dict[str, dict]:
    """Surveyed NHD/NWI hydrography for the domain, cached as GeoJSON.

    Fetched at BUILD time and embedded in the page, never requested at render
    time - a dashboard that needs a live service to draw its rivers is a
    dashboard that shows no rivers behind a proxy.

    Never fatal: one unreachable theme is logged and absent, so the other four
    still draw.
    """
    try:
        return nhd.fetch_hydrography(bbox, sets=sets, cache_dir=cache_dir)
    except Exception as exc:
        logger.warning(
            "surveyed hydrography unavailable (%s: %s); the derived classes "
            "still draw", type(exc).__name__, exc,
        )
        return {}


#: Hazards that get the hydrographic overlays, and what each is about.
WATER_HAZARDS: dict[str, str] = {
    "flood": "water arriving and standing is the hazard",
    "soil": "saturation is the hazard, and it is where water collects",
}

#: Hazards that get the terrain drape plus shelter context but no hydrography.
TERRAIN_HAZARDS: dict[str, str] = {
    "wind": "exposure and shelter are terrain properties; a stream is not",
    "galloping": "span exposure follows the same terrain as the wind",
    "wind_fatigue": "as wind",
}


def build_terrain(
    bbox: tuple[float, float, float, float] = RI_BBOX,
    *,
    resolution: int = 9,
    surface_px_m: float | None = None,
    cache: SourceCache | None = None,
    out_dir: Path = ARTIFACTS,
) -> pd.DataFrame:
    """Per-cell terrain for the dashboard, cached as parquet."""
    # Sized from the grid resolution rather than fixed, for the reason in
    # real_support.DEMO_PIXELS_PER_CELL: 10 m over Rhode Island is 90 Mpx in
    # 30 tiles and 7.5 minutes of H3 assignment, to compute means over cells
    # that would be well served by two hundred pixels each.
    from real_support import demo_terrain_px_m

    surface_px_m = surface_px_m or demo_terrain_px_m(resolution)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"terrain_res{resolution}_{surface_px_m:g}m.parquet"
    if path.exists():
        return pd.read_parquet(path)
    frame = dem.cell_terrain(
        *bbox, resolution=resolution, target_px_m=surface_px_m,
        cache=cache or SourceCache.from_env(), max_download_mb=4096.0,
    )
    if not frame.empty:
        frame.to_parquet(path, index=False)
        logger.info("terrain: wrote %d cells to %s", len(frame), path)
    return frame


def build_hydrography(
    bbox: tuple[float, float, float, float] = RI_BBOX,
    *,
    resolution: int = 9,
    px_m: float = HYDRO_PX_M,
    cache: SourceCache | None = None,
    out_dir: Path = ARTIFACTS,
) -> pd.DataFrame:
    """Per-cell hydrographic classes for the dashboard, cached as parquet.

    Fetches one DEM raster and one NLCD raster over the whole domain, because
    the water-body labelling is a connected-component operation and cannot be
    tiled: a lake split across two tiles would be labelled twice and sized
    wrongly in both.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"hydrography_res{resolution}_{px_m:g}m.parquet"
    if path.exists():
        return pd.read_parquet(path)
    cache = cache or SourceCache.from_env()

    deg = px_m / 110570.0
    cols = max(2, round((bbox[2] - bbox[0]) / deg))
    rows = max(2, round((bbox[3] - bbox[1]) / deg))
    box = (bbox[0], bbox[3] - rows * deg, bbox[0] + cols * deg, bbox[3])
    plan = dem.tile_plan(*box, target_px_m=px_m, halo_px=0)
    mosaic = np.full((rows, cols), np.nan, dtype=np.float64)
    lon_per_px = (plan.bbox[2] - plan.bbox[0]) / cols
    lat_per_px = (plan.bbox[3] - plan.bbox[1]) / rows
    for spec, values in dem.stream_tiles(plan, cache=cache):
        i0 = round((plan.bbox[3] - spec.max_lat) / lat_per_px)
        j0 = round((spec.min_lon - plan.bbox[0]) / lon_per_px)
        mosaic[i0: i0 + spec.rows, j0: j0 + spec.cols] = values
    window = RasterWindow(mosaic, *plan.bbox)
    logger.info(
        "hydrography raster %dx%d at %.1f x %.1f m, land %.1f %%",
        rows, cols, *window.pixel_size_m(), 100.0 * land_mask(window).mean(),
    )

    land_window, palette = lc.fetch_nlcd_raster(
        *plan.bbox, size=(cols, rows),
        cache_path=cache.path_for(
            "nlcd_hydrography",
            {"bbox": [round(v, 6) for v in plan.bbox], "size": [cols, rows]},
            "tif",
        ),
    )
    classes = lc.decode_landcover(land_window, palette)
    frame = hydro.cell_hydrography(
        window, resolution=resolution, nlcd_classes=classes,
    )
    if not frame.empty:
        frame.to_parquet(path, index=False)
        logger.info("hydrography: wrote %d cells to %s", len(frame), path)
    return frame


def _cell_frame(
    gold: pd.DataFrame,
    index_col: str,
    terrain: pd.DataFrame,
    *,
    cell_col: str = "h3_index_res9",
) -> pd.DataFrame:
    """Mean hazard per cell joined to terrain, at whatever resolution the gold is.

    The resolution is read off the gold's cells rather than from the column
    name; see the module docstring on why that distinction is not pedantic.
    """
    import h3

    mean = (
        gold.groupby(cell_col)[index_col].mean()
        .reset_index().rename(columns={cell_col: "h3_index"})
    )
    if mean.empty:
        return mean
    target = int(h3.get_resolution(str(mean["h3_index"].iloc[0])))
    rolled = t3.aggregate_to_resolution(terrain, target)
    # Driven by what the overlays and the consistency note actually read,
    # rather than a hand-kept list. A hardcoded list had already silently
    # dropped `sky_view_factor`, so the "open horizon" exposure class could
    # never be drawn - the figure skipped it correctly and nothing said why.
    wanted = [
        "h3_index", "elevation_m", "land_pixels",
        *{column for column, _, _ in t3._EXPOSURE_RULES.values()},
        # Every parameter the terrain map can show. Carrying only the handful
        # the 3D drape needed is how 28 of the 29 measured parameters ended up
        # displayed nowhere at all.
        *(parameter.column for parameter in tmaps.TERRAIN_PARAMETERS),
        "hand_m", "twi",
    ]
    joined = mean.merge(
        rolled[[c for c in dict.fromkeys(wanted) if c in rolled.columns]],
        on="h3_index", how="inner",
    )
    missing = [
        c for c in wanted if c != "h3_index" and c not in rolled.columns
    ]
    if missing:
        logger.info(
            "terrain frame has no %s; the overlays that read them will be "
            "skipped", ", ".join(missing),
        )
    if joined.empty:
        logger.warning(
            "hazard and terrain share no cells at res %d; the 3D section will "
            "be skipped", target,
        )
        return joined
    centres = [h3.cell_to_latlng(c) for c in joined["h3_index"]]
    joined["centroid_lat"] = [p[0] for p in centres]
    joined["centroid_lon"] = [p[1] for p in centres]
    return joined


def _surveyed_note(
    surveyed: dict[str, dict] | None, wants_water: bool,
) -> str:
    """Describe the surveyed layers and what they are for.

    Specifically that they are a CHECK on the derived classes rather than a
    replacement: the derived ones are what the model actually routes through.
    """
    if not wants_water or not surveyed:
        return ""
    counts = {
        key: len(collection.get("features", []))
        for key, collection in surveyed.items()
    }
    drawn = ", ".join(
        f"{layer.label.split(' (')[0]} ({counts[layer.key]:,})"
        for layer in hlayers.HYDRO_LAYER_STYLE
        if counts.get(layer.key)
    )
    if not drawn:
        return ""
    return (
        "<p><b>Surveyed hydrography</b> is drawn on the flat map alongside the "
        f"derived cell classes: {drawn}. These come from the USGS National "
        "Hydrography Dataset and the FWS National Wetlands Inventory &mdash; "
        "actual geometry you can point at and name, rather than hexagons "
        "flagged as being near water.</p>"
        "<p>They are drawn on <b>both</b> views: as polylines draped onto the "
        "3D surface above, each vertex given the elevation of the terrain "
        "beneath it so a river follows its valley floor rather than floating "
        "on a plane, and flat on the map below where distances are readable."
        "</p>"
        "<p>The two share one map deliberately. The <i>modelled channel</i> "
        "class is the flood model's own D8 flow network; the <i>rivers</i> "
        "layer is surveyed centrelines. Where they follow each other the model "
        "is routing water down the real valleys, and where they diverge that "
        "divergence is the model's routing &mdash; worth more to see than a "
        "tidier map. Rivers and the NWI wetlands start hidden because together "
        "they are 110 000 vertices and would bury everything underneath; click "
        "them on.</p>"
    )


def _terrain_map_note(frame: pd.DataFrame) -> str:
    """Explain the parameter selector, and what it is for.

    Worth a paragraph rather than leaving the dropdown to speak for itself:
    most of these parameters are new to the platform, and several answer a
    question elevation and slope structurally cannot.
    """
    present = [
        parameter for parameter in tmaps.TERRAIN_PARAMETERS
        if parameter.column in frame.columns
        and frame[parameter.column].notna().any()
    ]
    if not present:
        return ""
    return (
        f"<p><b>The measured terrain itself</b> &mdash; {len(present)} "
        "parameters, one map, pick from the dropdown. Height-above-drainage, "
        "wetness index, hillslope position, curvature and ruggedness are all "
        "new to this platform: measured per cell, hillslope position, "
        "direction, routed flow and total curvature each carry over 99 % of "
        "their variance <i>independently</i> of elevation and slope, so they "
        "answer questions those two cannot at any resolution.</p>"
        "<p>Signed parameters &mdash; curvature, hillslope position, "
        "northness, upwind shelter &mdash; use a diverging scale centred "
        "exactly on zero, because zero is a real boundary in each (convex "
        "against concave, ridge against valley, exposed against sheltered). "
        "Centring on the data's midpoint instead would move that boundary to "
        "wherever the sample happens to sit.</p>"
    )


def _consistency_note(frame: pd.DataFrame, index_col: str) -> str:
    """How the hazard index lines up with the measured terrain, honestly framed.

    Worth showing because it is a real check and cheap: if a flood index did
    NOT fall with elevation it would be wrong. Worth framing carefully for the
    same reason - the index is built partly from slope and a synthesised
    wetness proxy, so agreement with the measured terrain is **consistency with
    its own inputs, not validation against an outcome**. The validation section
    above is where skill against observations lives.
    """
    pairs = [
        ("elevation_m", "elevation", "lower ground should score higher"),
        ("hand_m", "height above drainage", "closer to a channel should score higher"),
        ("twi", "wetness index", "wetter ground should score higher"),
    ]
    lines: list[str] = []
    for column, label, expectation in pairs:
        if column not in frame.columns:
            continue
        both = frame[[index_col, column]].dropna()
        if len(both) < 50:
            continue
        r = float(np.corrcoef(both[index_col], both[column])[0, 1])
        lines.append(
            f"<li>{label}: <b>r = {r:+.3f}</b> over {len(both):,} cells "
            f"&mdash; {expectation}</li>",
        )
    if not lines:
        return ""
    return (
        "<p>How the index lines up with the measured terrain underneath it:</p>"
        f"<ul>{''.join(lines)}</ul>"
        "<p>Read this as a <i>consistency</i> check and not as validation. The "
        "index is built partly from slope and a synthesised wetness proxy, so "
        "agreeing with the measured terrain is agreeing with its own inputs. "
        "Section 8 is where skill against observed outcomes is measured &mdash; "
        "and the terrain parameters were tested there and did <b>not</b> earn a "
        "place in any composite.</p>"
    )


def terrain_section(
    spec: HazardSpec,
    gold: pd.DataFrame,
    terrain: pd.DataFrame,
    hydrography: pd.DataFrame,
    *,
    row_html: Callable[..., str],
    basemap: str | None = None,
    outline: object = None,
    surveyed: dict[str, dict] | None = None,
) -> str:
    """HTML for the 3D terrain section, or a panel saying why there is none.

    ``row_html`` is the dashboard's own figure-row helper, passed in so this
    module does not duplicate the page's layout conventions.
    """
    import h3

    frame = _cell_frame(gold, spec.index_col, terrain)
    if frame.empty:
        return (
            '<div class="synth"><p>No 3D terrain panel: the hazard gold and '
            "the measured terrain share no cells at this resolution.</p></div>"
        )
    wants_water = spec.key in WATER_HAZARDS
    target = int(h3.get_resolution(str(frame["h3_index"].iloc[0])))
    hyd = (
        t3.aggregate_to_resolution(hydrography, target)
        if wants_water and not hydrography.empty else pd.DataFrame()
    )

    wants_exposure = spec.key in TERRAIN_HAZARDS
    exposure = (
        tuple(t3.WIND_EXPOSURE_STYLE) if wants_exposure else ()
    )
    figures = [t3.hazard_over_terrain(
        frame, hazard_col=spec.index_col,
        hydrography=hyd if not hyd.empty else None,
        exposure_overlays=exposure,
        # The surveyed water on the 3D view itself, not only on the flat
        # companion: the whole question a flood reader has is whether the
        # index is high where the water actually is.
        surveyed=surveyed if wants_water else None,
        color_scale=spec.color_scale,
        title=(
            f"{spec.label} draped over the 3DEP DEM"
            + (
                " — with the surveyed rivers, lakes and coast draped on it"
                if (wants_water and surveyed)
                else " — click a hydrographic class to toggle it"
                if not hyd.empty
                else " — click an exposure class to toggle it" if exposure
                else ""
            )
        ),
    )]
    if not hyd.empty:
        flat = t3.hydrography_map(
            frame, hyd, mapbox_style=basemap, outline=outline,
            title=(
                "Hydrography — surveyed features over the derived cell classes"
            ),
        )
        # The SURVEYED features on the same axes as the derived classes, so the
        # modelled D8 channels can be read against the real river centrelines.
        # Where they follow each other the model routes down the real valleys;
        # where they diverge, that divergence is the finding.
        if surveyed:
            hlayers.add_hydrography_traces(flat, surveyed)
        figures.append(flat)
    # The measured terrain itself, every parameter selectable. Hazard-
    # independent, so every page gets it: the 3D drape above shows the hazard
    # IN terrain context and only ever shows one terrain parameter, the
    # elevation it uses as the surface height.
    parameter_map = tmaps.terrain_parameter_map(frame, outline=outline)
    if parameter_map is not None:
        figures.append(parameter_map)

    why = (
        WATER_HAZARDS.get(spec.key)
        or TERRAIN_HAZARDS.get(spec.key)
        or "terrain context for a hazard with no specific hydrographic link"
    )
    # The legend lists only the classes actually DRAWN. Listing a class the
    # domain does not have - Rhode Island has no Great Lake - invites the
    # reader to hunt for a trace that was correctly omitted, which is the same
    # reason the figure does not emit empty traces.
    drawn_labels = {
        (t.name or "").split(" (")[0] for t in figures[0].data[1:]
    }
    style_table = (
        t3.HYDROGRAPHY_STYLE if not hyd.empty
        else t3.WIND_EXPOSURE_STYLE if exposure
        else {}
    )
    legend = "".join(
        f"<li><b>{entry['label']}</b> — {entry['note']}</li>"
        for entry in style_table.values()
        if any(str(entry["label"]).startswith(d) or d.startswith(
            str(entry["label"]).split(" (")[0],
        ) for d in drawn_labels)
    )
    prose = (
        "<div class=\"synth\"><p><b>Height is elevation; colour is the hazard.</b> "
        f"Not the other way round, which is what the space-time cube above does. "
        f"The same index value means different things on a valley floor and on a "
        f"ridge, and only a real-elevation surface shows that. The vertical scale "
        f"is exaggerated {t3.DEFAULT_Z_EXAGGERATION:g}x and labelled as such: at "
        "true scale Rhode Island's 247 m of relief over 70 km is a 0.35 % grade "
        "and reads as a flat sheet.</p>"
        "<p>This hazard gets "
        + ("the full hydrographic treatment" if wants_water
           else "the terrain drape alone")
        + f" because {why}.</p>"
        + (f"<ul>{legend}</ul>" if legend else "")
        + "<p>Every class is its own trace, so clicking it in the legend toggles "
        "it.</p>"
        + (
            "<p>The hydrographic classes are deliberately <i>not</i> exclusive: "
            "a river mouth is both a tidal shore and a channel, and forcing one "
            "label per cell would discard exactly that. The channels are the "
            "model's own D8 network rather than a surveyed one, so what is drawn "
            "is what the hazard routes through.</p>"
            if not hyd.empty else ""
        )
        + (
            "<p>The exposure classes come from Winstral's upwind horizon angle "
            "<i>Sx</i> and the sky-view factor. <b>Negative Sx means the cell "
            "stands above everything upwind</b> - clipping that at zero, which is "
            "the obvious thing to do to a shelter measure, would make a hilltop "
            "indistinguishable from a plain. The thresholds leave a gap on "
            "purpose, so a cell that is neither clearly exposed nor clearly "
            "sheltered is drawn as neither.</p>"
            if exposure else ""
        )
        + _surveyed_note(surveyed, wants_water)
        + _terrain_map_note(frame)
        + _consistency_note(frame, spec.index_col)
        + "</div>"
    )
    return prose + row_html(*figures)
