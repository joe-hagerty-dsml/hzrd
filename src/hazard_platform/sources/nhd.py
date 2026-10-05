"""Real hydrography: NHD rivers, lakes, ocean areas and NWI wetlands.

What this is, against what was already here
-------------------------------------------

:mod:`hazard_platform.sources.hydrography` *derives* water from the DEM and
NLCD: it flags each H3 cell as being near tidal water, near a lake, carrying a
modelled channel, or wet. That is useful for a model - the channels are the same
D8 network the flood hazard routes through - and it is not a map of the water.
A cell flagged "stream" is a 174 m hexagon, not a river.

This module fetches the **surveyed features**: the USGS National Hydrography
Dataset for rivers, lakes and ocean/bay areas, and the FWS National Wetlands
Inventory for wetlands. Those are geometry you can point at and name, which is
what a reader needs when asking whether a flood index is high in the right
place.

Keep both. The derived classes say what the model believes; these say what is
actually there, and a disagreement between them is information rather than a
defect to hide.

Scale, and why the small-scale layers are the default
-----------------------------------------------------

NHD ships each theme at two generalisations, and over Rhode Island alone:

=========================  ================  ===============
layer                      large scale       small scale
=========================  ================  ===============
Flowline (rivers)              21 805             2 842
Waterbody (lakes)              13 600               815
Area (ocean, bays)                517                20
=========================  ================  ===============

The large-scale layers are survey detail and are not drawable at state extent -
21 805 polylines is tens of megabytes and a browser that stops responding. The
small-scale layers are the cartographic generalisation built for exactly this,
so they are the default; :data:`LARGE_SCALE_LAYERS` is there for a corridor-
sized bbox where the detail is the point.

On top of that the server generalises on request. ``maxAllowableOffset`` cut
the flowline payload from 1.32 MB to 0.50 MB at 2e-4 degrees (~22 m) and 0.33
MB at 1e-3, which is why the geometry is thinned server-side rather than
downloaded in full and simplified here.

The silent-zero trap
--------------------

NWI's fields are table-prefixed - ``Wetlands.WETLAND_TYPE``, not
``WETLAND_TYPE``, because the layer is a join. Asking for the unprefixed name
returns **zero features and HTTP 200**: no error, no warning, just an empty
answer that looks like "there are no wetlands in Rhode Island". There are
50 844. :func:`fetch_layer` therefore checks that a non-empty layer returned
something and says so when it does not.
"""

from __future__ import annotations

import json
import logging
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)

__all__ = [
    "FEATURE_SETS",
    "NHD_URL",
    "NWI_URL",
    "FeatureSet",
    "fetch_hydrography",
    "fetch_layer",
]

#: USGS National Hydrography Dataset, ArcGIS MapServer. Public, no key.
NHD_URL = "https://hydro.nationalmap.gov/arcgis/rest/services/nhd/MapServer"

#: FWS National Wetlands Inventory.
NWI_URL = "https://www.fws.gov/wetlandsmapservice/rest/services/Wetlands/MapServer"

#: Server-side geometry generalisation, in degrees. 2e-4 is roughly 22 m at
#: this latitude - finer than any feature a reader can resolve on a state-wide
#: map, and it more than halves the payload.
DEFAULT_TOLERANCE_DEG = 2e-4

#: Page size. NHD caps a query at 2000 records and NWI at 500, so anything
#: larger has to be paged with ``resultOffset``.
NHD_PAGE = 2000
NWI_PAGE = 500

#: Hard cap on features per set, so a bbox someone points at the Mississippi
#: cannot silently produce a 200 MB page. Exceeding it logs what was dropped
#: rather than truncating quietly.
MAX_FEATURES = 6000

#: Large-scale equivalents, for a bbox small enough to want survey detail.
LARGE_SCALE_LAYERS = {"rivers": 6, "lakes": 12, "ocean": 9}

#: NHD FType, as a ``(name, code)`` pair - because **the same field is a
#: string in one layer and an integer in another**.
#:
#: Measured against the live service, every theme at both generalisations:
#:
#: ====================================  ====================
#: layer                                 FType field type
#: ====================================  ====================
#: 4  Flowline - Small Scale             ``esriFieldTypeString``
#: 6  Flowline - Large Scale             ``esriFieldTypeInteger``
#: 10 Waterbody - Small Scale            ``esriFieldTypeString``
#: 12 Waterbody - Large Scale            ``esriFieldTypeInteger``
#: 7  Area - Small Scale                 ``esriFieldTypeString``
#: 9  Area - Large Scale                 ``esriFieldTypeInteger``
#: ====================================  ====================
#:
#: So ``FType IN (460, 558)`` is correct for the large-scale layers and
#: *wrong* for the small-scale ones, which want
#: ``FType IN ('StreamRiver', 'ArtificialPath')``. Getting it backwards is not
#: a visible error - it is an empty result that reads as "no rivers here" -
#: which is why :func:`_ftype_is_string` asks the layer rather than assuming.
FTYPE_STREAM_RIVER = ("StreamRiver", 460)
FTYPE_ARTIFICIAL_PATH = ("ArtificialPath", 558)
FTYPE_CANAL_DITCH = ("CanalDitch", 336)
FTYPE_COASTLINE = ("Coastline", 566)
FTYPE_LAKE_POND = ("LakePond", 390)
FTYPE_RESERVOIR = ("Reservoir", 436)
FTYPE_SWAMP_MARSH = ("SwampMarsh", 466)
FTYPE_ESTUARY = ("Estuary", 493)
FTYPE_SEA_OCEAN = ("SeaOcean", 445)
FTYPE_BAY_INLET = ("BayInlet", 312)


@dataclass(frozen=True)
class FeatureSet:
    """One drawable hydrographic theme and where it comes from.

    ``ftypes`` holds ``(name, code)`` pairs; see the FType constants for why
    both are needed. Empty means "take every type in the layer".
    """

    key: str
    label: str
    service: str
    layer: int
    geometry: str
    ftypes: tuple[tuple[str, int], ...] = ()
    where: str = "1=1"
    fields: tuple[str, ...] = ("FType", "GNIS_Name")
    page: int = NHD_PAGE
    note: str = ""
    #: Drawing hints, consumed by the viz layer rather than by this module.
    style: dict = field(default_factory=dict)


#: The themes offered, matching what a flood reader asks about. Ocean and bay
#: are one set deliberately: a surge comes up a bay the same way it comes off
#: the open sea, and NHD codes Narragansett Bay as BayInlet.
FEATURE_SETS: tuple[FeatureSet, ...] = (
    FeatureSet(
        "ocean", "Ocean, sea and bay", NHD_URL, 7, "polygon",
        ftypes=(FTYPE_SEA_OCEAN, FTYPE_BAY_INLET, FTYPE_ESTUARY),
        note="floods from the sea: surge and tide, not upstream rainfall",
        style={"color": "#1f4e79", "fill_opacity": 0.45, "width": 0.8},
    ),
    FeatureSet(
        "lakes", "Lakes and reservoirs", NHD_URL, 10, "polygon",
        ftypes=(FTYPE_LAKE_POND, FTYPE_RESERVOIR),
        note="floods with the lake level, which lags its own catchment",
        style={"color": "#2b7bba", "fill_opacity": 0.55, "width": 0.8},
    ),
    FeatureSet(
        "rivers", "Rivers and streams", NHD_URL, 4, "line",
        ftypes=(
            FTYPE_STREAM_RIVER, FTYPE_ARTIFICIAL_PATH, FTYPE_CANAL_DITCH,
        ),
        note="surveyed centrelines - compare against the model's own D8 "
             "channel network, which is drawn separately",
        style={"color": "#08519c", "width": 1.3},
    ),
    FeatureSet(
        "nhd_wetlands", "Wetlands (NHD swamp/marsh)", NHD_URL, 10, "polygon",
        ftypes=(FTYPE_SWAMP_MARSH,),
        note="already saturated: little storage left to absorb rainfall",
        style={"color": "#78c679", "fill_opacity": 0.45, "width": 0.6},
    ),
    FeatureSet(
        "nwi_wetlands", "Wetlands (NWI, 25+ acres)", NWI_URL, 0, "polygon",
        where="Wetlands.ACRES >= 25",
        fields=("Wetlands.WETLAND_TYPE", "Wetlands.ACRES"),
        page=NWI_PAGE,
        note="the authoritative wetland inventory. Rhode Island alone holds "
             "50 844 polygons, so this is filtered to 25 acres and up - the "
             "ones a state-scale map can show",
        style={"color": "#41ab5d", "fill_opacity": 0.4, "width": 0.6},
    ),
)


def _query_url(service: str, layer: int, params: dict[str, str]) -> str:
    return f"{service}/{layer}/query?{urllib.parse.urlencode(params)}"


def fetch_layer(
    feature_set: FeatureSet,
    bbox: tuple[float, float, float, float],
    *,
    tolerance_deg: float = DEFAULT_TOLERANCE_DEG,
    max_features: int = MAX_FEATURES,
    cache_path: Path | None = None,
    timeout_s: float = 180.0,
) -> dict:
    """One theme as a GeoJSON FeatureCollection, paged and cached.

    Raises if the layer reports features for the bbox but the query returns
    none - see the module docstring on the silent zero that NWI's prefixed
    field names produce.
    """
    if cache_path is not None and cache_path.exists():
        return json.loads(cache_path.read_text())

    where = feature_set.where
    if feature_set.ftypes:
        as_string = _ftype_is_string(feature_set, timeout_s=timeout_s)
        values = (
            ", ".join(f"'{name}'" for name, _ in feature_set.ftypes)
            if as_string
            else ", ".join(str(code) for _, code in feature_set.ftypes)
        )
        where = f"({where}) AND FType IN ({values})"
        logger.debug(
            "%s: FType filtered as %s", feature_set.key,
            "strings" if as_string else "codes",
        )

    base = {
        "geometry": ",".join(f"{value:.6f}" for value in bbox),
        "geometryType": "esriGeometryEnvelope",
        "inSR": "4326",
        "outSR": "4326",
        "spatialRel": "esriSpatialRelIntersects",
        "where": where,
        "outFields": ",".join(feature_set.fields),
        "returnGeometry": "true",
        "maxAllowableOffset": str(tolerance_deg),
        "f": "geojson",
    }

    expected = _count(feature_set, base, timeout_s=timeout_s)
    features: list[dict] = []
    offset = 0
    while True:
        params = dict(base, resultOffset=str(offset),
                      resultRecordCount=str(feature_set.page))
        with urllib.request.urlopen(
            _query_url(feature_set.service, feature_set.layer, params),
            timeout=timeout_s,
        ) as response:
            payload = json.loads(response.read())
        if "error" in payload:
            raise RuntimeError(
                f"{feature_set.key}: service error {payload['error']}",
            )
        page = payload.get("features", [])
        features.extend(page)
        if len(page) < feature_set.page or len(features) >= max_features:
            break
        offset += len(page)

    if expected and not features:
        raise RuntimeError(
            f"{feature_set.key}: the layer reports {expected} features for "
            f"this bbox but the query returned none. The usual cause is a "
            f"field name the layer does not have - NWI's are table-prefixed, "
            f"and a wrong one returns an empty answer with HTTP 200 rather "
            f"than an error. Asked for: {', '.join(feature_set.fields)}",
        )
    if expected and len(features) >= max_features < expected:
        logger.warning(
            "%s: capped at %d of %d features for this bbox; the map is "
            "incomplete rather than wrong",
            feature_set.key, len(features), expected,
        )

    collection = {
        "type": "FeatureCollection",
        "features": features[:max_features],
        "properties": {
            "source": feature_set.service,
            "layer": feature_set.layer,
            "where": where,
            "tolerance_deg": tolerance_deg,
            "available": expected,
        },
    }
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(collection))
    logger.info(
        "%s: %d features (%s available) from layer %d",
        feature_set.key, len(collection["features"]), expected, feature_set.layer,
    )
    return collection


def _ftype_is_string(feature_set: FeatureSet, *, timeout_s: float) -> bool:
    """Whether this layer types ``FType`` as a string rather than an integer.

    Asked of the service rather than inferred from the layer number, because
    the consequence of guessing wrong is an empty result that looks like an
    absence of rivers. Defaults to the small-scale convention (string) when
    the metadata cannot be read, since the small-scale layers are the ones
    this module requests by default.
    """
    url = f"{feature_set.service}/{feature_set.layer}?f=json"
    try:
        with urllib.request.urlopen(url, timeout=timeout_s) as response:
            fields = json.loads(response.read()).get("fields", [])
    except Exception as exc:
        logger.info(
            "%s: layer metadata unreachable (%s); assuming a string FType",
            feature_set.key, type(exc).__name__,
        )
        return True
    for entry in fields:
        if entry.get("name", "").lower() == "ftype":
            return entry.get("type") == "esriFieldTypeString"
    return True


def _count(
    feature_set: FeatureSet, base: dict[str, str], *, timeout_s: float,
) -> int | None:
    """How many features the layer says are there, for the silent-zero check."""
    params = dict(
        base, returnGeometry="false", returnCountOnly="true", f="json",
    )
    params.pop("maxAllowableOffset", None)
    try:
        with urllib.request.urlopen(
            _query_url(feature_set.service, feature_set.layer, params),
            timeout=timeout_s,
        ) as response:
            return int(json.loads(response.read()).get("count", 0))
    except Exception as exc:  # a count is a diagnostic, never the point
        logger.info(
            "%s: count unavailable (%s); the silent-zero check is skipped",
            feature_set.key, type(exc).__name__,
        )
        return None


def fetch_hydrography(
    bbox: tuple[float, float, float, float],
    *,
    sets: tuple[str, ...] = ("ocean", "lakes", "rivers", "nhd_wetlands"),
    cache_dir: Path | None = None,
    large_scale: bool = False,
    tolerance_deg: float = DEFAULT_TOLERANCE_DEG,
    max_features: int = MAX_FEATURES,
) -> dict[str, dict]:
    """Every requested theme, keyed by set name. A failing theme is skipped.

    Never fatal, for the same reason the terrain layer in ``state_runner`` is
    not: one unreachable service must not cost the whole map. A theme that
    fails logs why and is absent from the result, so a caller can tell the
    difference between "no rivers here" and "the river service was down".

    ``large_scale`` swaps in the survey-detail layers, which is 21 805
    flowlines over Rhode Island - appropriate for a corridor bbox and not for
    a state.
    """
    out: dict[str, dict] = {}
    for feature_set in FEATURE_SETS:
        if feature_set.key not in sets:
            continue
        if large_scale and feature_set.key in LARGE_SCALE_LAYERS:
            feature_set = FeatureSet(
                **{
                    **feature_set.__dict__,
                    "layer": LARGE_SCALE_LAYERS[feature_set.key],
                },
            )
        cache_path = None
        if cache_dir is not None:
            scale = "large" if large_scale else "small"
            box = "_".join(f"{value:.3f}" for value in bbox)
            # No source prefix: the key already carries it where it matters
            # ("nhd_wetlands"), and "nhd_nhd_wetlands_..." invites exactly the
            # filename parsing that silently drops a layer. Callers should
            # re-call this function - it is cache-transparent - rather than
            # reading the directory.
            cache_path = (
                Path(cache_dir) / f"{feature_set.key}_{scale}_{box}.geojson"
            )
        try:
            out[feature_set.key] = fetch_layer(
                feature_set, bbox, cache_path=cache_path,
                tolerance_deg=tolerance_deg, max_features=max_features,
            )
        except Exception as exc:
            logger.warning(
                "%s unavailable (%s: %s); that theme will be missing from the "
                "map rather than empty",
                feature_set.key, type(exc).__name__, exc,
            )
    return out
