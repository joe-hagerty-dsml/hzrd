"""Real transmission-line geometry, and the conductor-aligned H3 layer.

Every hazard in this platform scores a *hex cell*, and several of them score
something that only exists where a conductor does - galloping amplitude,
thermal sag clearance, aeolian fatigue at a suspension clamp. Until now the
cells were a blanket grid over the state and the asset attributes were
constants, most consequentially ``line_bearing_deg = 90.0`` in
``orchestration.state_runner``. That constant is load-bearing: three hazards
resolve wind onto the conductor axis, so a wrong bearing is a wrong
crosswind, and for galloping a parallel wind removes the hazard entirely.

This module replaces the guess with measured routes.

Source
------

HIFLD (Homeland Infrastructure Foundation-Level Data) *Electric Power
Transmission Lines*, served as an ArcGIS FeatureServer. Public, no key.
Attributes that matter here: ``VOLTAGE`` / ``VOLT_CLASS``, ``OWNER``,
``TYPE`` (overhead vs underground), ``STATUS``, and the two substation
endpoints.

**What HIFLD does NOT carry, and must not be inferred from it:** conductor
size or material (no ACSR designation), span length, attachment height,
sag, phase spacing, or circuit loading. Those remain the domain of an asset
registry. What this buys is *route geometry, orientation, voltage and
ownership* - which is exactly what the constant-bearing assumption got
wrong.

The axial-mean detail
---------------------

A conductor has an axis, not a direction: a line running 010 deg and one
running 190 deg are the same line. Averaging bearings naively puts the mean
of 010 and 190 at 100 deg - perpendicular to both. Bearings are therefore
folded onto ``[0, 180)`` and averaged as *doubled angles* on the unit
circle, the standard treatment for axial data, then halved back. Weighting
is by conductor length, so a cell clipped by 20 m of one line and crossed by
2 km of another reports the latter's axis.
"""

from __future__ import annotations

import itertools
import json
import math
import urllib.parse
import urllib.request
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import h3
import pandas as pd

#: HIFLD Electric Power Transmission Lines, as republished by USFWS.
HIFLD_TRANSMISSION_URL = (
    "https://services2.arcgis.com/FiaPA4ga0iQKduv3/arcgis/rest/services/"
    "US_Electric_Power_Transmission_Lines/FeatureServer/0/query"
)

#: Attributes worth carrying downstream. Deliberately not ``*``: the service
#: also returns validation-provenance fields that would only add noise.
HIFLD_FIELDS = (
    "ID", "TYPE", "STATUS", "OWNER", "VOLTAGE", "VOLT_CLASS",
    "INFERRED", "SUB_1", "SUB_2",
)

#: Metres per step when walking a segment to find the cells it crosses. Must
#: stay well below the H3 edge length at the finest resolution used - res 10
#: is ~66 m, so 25 m cannot skip a cell.
WALK_STEP_M = 25.0

_KM_PER_DEG_LAT = 110.57
_KM_PER_DEG_LON_EQ = 111.32


def segment_km(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    """Planar great-circle approximation, good to well under 1 % at RI scale."""
    mid = math.radians((lat1 + lat2) / 2.0)
    dx = (lon2 - lon1) * _KM_PER_DEG_LON_EQ * math.cos(mid)
    dy = (lat2 - lat1) * _KM_PER_DEG_LAT
    return math.hypot(dx, dy)


def segment_bearing(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    """Axis of a segment in ``[0, 180)``, 0 = north-south, 90 = east-west.

    Folded to a half-turn because a conductor has no direction - see the
    module docstring on why that matters for averaging.
    """
    mid = math.radians((lat1 + lat2) / 2.0)
    east = (lon2 - lon1) * math.cos(mid)
    north = lat2 - lat1
    return math.degrees(math.atan2(east, north)) % 180.0


def axial_mean_deg(sin_sum: float, cos_sum: float) -> float:
    """Halve the doubled-angle resultant back into ``[0, 180)``."""
    return (math.degrees(math.atan2(sin_sum, cos_sum)) / 2.0) % 180.0


@dataclass(frozen=True)
class BBox:
    """Query envelope in WGS84 degrees."""

    min_lon: float
    min_lat: float
    max_lon: float
    max_lat: float

    def as_query(self) -> str:
        """Format as the ``xmin,ymin,xmax,ymax`` string ArcGIS expects."""
        return f"{self.min_lon},{self.min_lat},{self.max_lon},{self.max_lat}"


def fetch_transmission_lines(
    bbox: BBox,
    *,
    cache_path: Path | None = None,
    url: str = HIFLD_TRANSMISSION_URL,
    timeout_s: float = 120.0,
) -> dict:
    """Fetch line features intersecting ``bbox`` as GeoJSON, with a file cache.

    The cache is checked before the network and written after, so a repeated
    run - and every test - is offline. The service caps a response at 2000
    features; a bbox large enough to hit that returns
    ``exceededTransferLimit``, which :func:`assert_complete` checks rather
    than silently truncating.
    """
    if cache_path is not None and cache_path.exists():
        return json.loads(cache_path.read_text())
    params = {
        "where": "1=1",
        "geometry": bbox.as_query(),
        "geometryType": "esriGeometryEnvelope",
        "inSR": "4326",
        "spatialRel": "esriSpatialRelIntersects",
        "outFields": ",".join(HIFLD_FIELDS),
        "returnGeometry": "true",
        "outSR": "4326",
        "f": "geojson",
    }
    with urllib.request.urlopen(
        f"{url}?{urllib.parse.urlencode(params)}", timeout=timeout_s,
    ) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    if "error" in payload:
        raise RuntimeError(f"HIFLD query failed: {payload['error']}")
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(payload))
    return payload


def assert_complete(payload: dict) -> None:
    """Raise if the service truncated the result set."""
    flag = payload.get("exceededTransferLimit") or payload.get(
        "properties", {},
    ).get("exceededTransferLimit")
    if flag:
        raise RuntimeError(
            "HIFLD returned a truncated result set (exceededTransferLimit); "
            "split the bbox and concatenate",
        )


def _iter_segments(geometry: dict) -> object:
    """Yield ``(lon1, lat1, lon2, lat2)`` for a LineString or MultiLineString."""
    kind = geometry.get("type")
    if kind == "LineString":
        parts = [geometry["coordinates"]]
    elif kind == "MultiLineString":
        parts = geometry["coordinates"]
    else:
        return
    for coords in parts:
        for (lon1, lat1), (lon2, lat2) in itertools.pairwise(coords):
            yield lon1, lat1, lon2, lat2


def conductor_cells(
    features: list[dict],
    *,
    resolution: int,
    walk_step_m: float = WALK_STEP_M,
) -> pd.DataFrame:
    """Per-H3-cell conductor attributes for a set of line features.

    Walks every segment in ``walk_step_m`` steps so no crossed cell is
    missed, apportions the segment's length across the steps, and reduces per
    cell.

    Returns one row per cell that carries conductor, with:

    ``conductor_km``
        Length of conductor inside the cell. The sum over cells equals the
        input length, so this is a conserved quantity and can be used to
        weight anything downstream.
    ``line_bearing_deg``
        Length-weighted AXIAL mean bearing in ``[0, 180)``. This is the field
        that replaces the hard-coded 90.
    ``bearing_spread_deg``
        0 when every conductor in the cell shares an axis, rising toward 45
        when they are mutually perpendicular - so a consumer can tell "one
        line runs through here" from "a junction of crossing circuits", where
        a single bearing is not meaningful.
    ``max_voltage_kv`` / ``volt_class`` / ``owner`` / ``n_circuits``
    ``has_overhead`` / ``has_underground``
        Underground segments are not exposed to wind, ice or sag at all, so a
        consumer must be able to exclude them.
    """
    if resolution < 0 or resolution > 15:
        raise ValueError(f"h3 resolution out of range: {resolution}")
    if walk_step_m <= 0:
        raise ValueError("walk_step_m must be positive")

    acc: dict[str, dict] = defaultdict(
        lambda: {
            "conductor_km": 0.0, "sin2": 0.0, "cos2": 0.0,
            "max_voltage_kv": float("nan"), "volts": [],
            "circuits": set(), "owners": set(), "volt_classes": set(),
            "overhead": False, "underground": False,
        },
    )
    for feat in features:
        props = feat.get("properties") or {}
        kind = (props.get("TYPE") or "").upper()
        underground = "UNDERGROUND" in kind
        voltage = props.get("VOLTAGE")
        voltage = float(voltage) if voltage not in (None, "") else float("nan")
        for lon1, lat1, lon2, lat2 in _iter_segments(feat.get("geometry") or {}):
            length = segment_km(lon1, lat1, lon2, lat2)
            if length <= 0:
                continue
            bearing = segment_bearing(lon1, lat1, lon2, lat2)
            steps = max(2, int(length * 1000.0 / walk_step_m))
            share = length / (steps + 1)
            doubled = math.radians(2.0 * bearing)
            sin_c, cos_c = math.sin(doubled) * share, math.cos(doubled) * share
            for i in range(steps + 1):
                t = i / steps
                cell = h3.latlng_to_cell(
                    lat1 + (lat2 - lat1) * t, lon1 + (lon2 - lon1) * t, resolution,
                )
                entry = acc[cell]
                entry["conductor_km"] += share
                entry["sin2"] += sin_c
                entry["cos2"] += cos_c
                if not math.isnan(voltage):
                    entry["volts"].append(voltage)
                if props.get("ID"):
                    entry["circuits"].add(props["ID"])
                if props.get("OWNER"):
                    entry["owners"].add(props["OWNER"])
                if props.get("VOLT_CLASS"):
                    entry["volt_classes"].add(props["VOLT_CLASS"])
                if underground:
                    entry["underground"] = True
                else:
                    entry["overhead"] = True

    rows = []
    for cell, e in acc.items():
        resultant = math.hypot(e["sin2"], e["cos2"])
        # Circular variance of the doubled angles, mapped back to a
        # half-turn: 0 = collinear, ~45 deg = mutually perpendicular.
        concentration = resultant / e["conductor_km"] if e["conductor_km"] else 0.0
        spread = math.degrees(math.acos(max(-1.0, min(1.0, concentration)))) / 2.0
        lat, lon = h3.cell_to_latlng(cell)
        rows.append({
            "h3_index": cell,
            "centroid_lat": lat,
            "centroid_lon": lon,
            "conductor_km": e["conductor_km"],
            "line_bearing_deg": axial_mean_deg(e["sin2"], e["cos2"]),
            "bearing_spread_deg": spread,
            "max_voltage_kv": max(e["volts"]) if e["volts"] else float("nan"),
            "volt_class": sorted(e["volt_classes"])[-1] if e["volt_classes"] else "",
            "owner": sorted(e["owners"])[0] if e["owners"] else "",
            "n_circuits": len(e["circuits"]),
            "has_overhead": e["overhead"],
            "has_underground": e["underground"],
        })
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    return out.sort_values("conductor_km", ascending=False).reset_index(drop=True)
