"""Real soil properties per H3 cell, from SSURGO via Soil Data Access.

``orchestration.state_runner`` builds soils from a mock generator, and four
hazards read the result: frost heave needs silt and clay to judge frost
susceptibility - its whole triad rests on a frost-susceptible soil - wet-dry
needs clay for shrink-swell, soil saturation needs available water capacity,
and flood needs the hydrologic soil group.

Flood's HSG is the clearest upgrade. It was **proxied from clay percentage**,
which conflates two different things: HSG is an infiltration class assigned by
a soil scientist from the whole profile including restrictive layers and depth
to water table, and a clay-rich soil over sand does not behave like a clay
profile. SSURGO publishes the real class.

Source
------

USDA-NRCS **SSURGO** through **Soil Data Access** (SDA), a public SQL-over-POST
service. No key.

Two queries, chosen after measuring the alternatives:

1. **Per-cell map unit** - a batched ``CROSS APPLY`` over
   ``SDA_Get_Mukey_from_intersection_with_WktWgs84``, one point per cell. 600
   points answer in ~5 s, so a 9,000-cell state takes about 80 s and the
   payload is kilobytes.
2. **Properties per map unit** - depth-weighted over the top metre for the
   major components. 88 map units is 8 KB.

The rejected alternative was downloading ``mupolygon`` geometry and doing
point-in-polygon locally. SSURGO is mapped at 1:24,000, and a single 0.1-degree
box returns 1,370 polygons and 3.4 MB of WKT - about **300 MB** for Rhode
Island. Simplifying server-side with ``.Reduce(0.002)`` cuts that to ~17 MB, but
it still trades exactness for bulk, and the point query needs neither.

Depth weighting
---------------

Horizon properties are weighted by horizon thickness over the top 100 cm,
because that is the depth band the hazards actually care about - frost
penetration, the root zone, and the shrink-swell active layer all live there -
and a 2 m profile would dilute them with material no hazard touches. AWC is a
per-centimetre fraction in SSURGO, so it is multiplied by thickness and scaled
to millimetres rather than averaged.
"""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path

import pandas as pd

#: Soil Data Access tabular endpoint.
SDA_URL = (
    "https://sdmdataaccess.sc.egov.usda.gov/Tabular/SDMTabularService/post.rest"
)

#: Points per request for the per-cell map-unit lookup. 600 answers in about
#: five seconds; larger batches gain little and risk a service timeout.
POINT_BATCH = 600

#: Depth band for horizon weighting, in centimetres.
PROFILE_DEPTH_CM = 100

#: Hydrologic soil group -> runoff-generating tendency, for consumers that want
#: a number rather than a class. A/B/C/D is an ordered infiltration scale; the
#: dual classes (A/D, B/D, C/D) describe soils that are the first letter when
#: drained and D when not, so they take the wetter reading.
HSG_RUNOFF_INDEX: dict[str, float] = {
    "A": 0.0, "B": 0.33, "C": 0.67, "D": 1.0,
    "A/D": 1.0, "B/D": 1.0, "C/D": 1.0,
}


def design_hydgrp(hydgrp: object) -> str | None:
    """Collapse a SSURGO hydrologic soil group to the single class to model with.

    SSURGO reports **dual** groups - ``A/D``, ``B/D``, ``C/D`` - for soils that
    are group D in their natural undrained state and would be A, B or C only if
    artificially drained. With no drainage information the undrained group is
    the one to model, which is the choice :data:`HSG_RUNOFF_INDEX` already makes
    (every dual maps to 1.0, D's value).

    The letter has to be normalised because consumers key on it directly:
    flood's ``hsg_to_base`` and ``hsg_to_infiltration_mm_day`` hold only
    ``A``/``B``/``C``/``D``, so an unnormalised ``"A/D"`` matches neither and
    silently falls through to the middling default - 0.30 against D's 0.55, and
    30 mm/day against D's 12 - understating runoff on the most runoff-prone
    soils there are. A miss is indistinguishable from a deliberate default,
    which is what made it silent.
    """
    if hydgrp is None or (isinstance(hydgrp, float) and hydgrp != hydgrp):
        return None
    text = str(hydgrp).strip().upper()
    if not text:
        return None
    if "/" in text:
        # "A/D" -> "D": the undrained, worst-case class.
        tail = text.split("/")[-1].strip()
        return tail or None
    return text


def sda_query(sql: str, *, url: str = SDA_URL, timeout_s: float = 300.0) -> list[list]:
    """Run one SQL statement against SDA and return its rows.

    SDA answers a malformed query with HTTP 200 and no ``Table`` key rather
    than an error status, so an empty result is ambiguous between "no rows" and
    "bad SQL" - the caller must decide which it can tolerate.
    """
    body = json.dumps({"query": sql, "format": "JSON"}).encode()
    request = urllib.request.Request(
        url, data=body, headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=timeout_s) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    return payload.get("Table", [])


def _point_batches(
    cells: pd.DataFrame, batch: int,
) -> list[list[tuple[int, float, float]]]:
    rows = [
        (i, float(r.centroid_lon), float(r.centroid_lat))
        for i, r in enumerate(cells.itertuples())
    ]
    return [rows[i:i + batch] for i in range(0, len(rows), batch)]


def fetch_cell_mukeys(
    cells: pd.DataFrame,
    *,
    batch: int = POINT_BATCH,
    cache_path: Path | None = None,
    url: str = SDA_URL,
) -> pd.DataFrame:
    """Map each cell centroid to its SSURGO map unit key.

    ``cells`` needs ``h3_index``, ``centroid_lat`` and ``centroid_lon``.
    Returns ``h3_index, mukey`` for the cells that fall on mapped soil - open
    water and some urban parcels are genuinely unmapped, and are omitted rather
    than given a placeholder.
    """
    # The cache is a per-CELL store, not a whole-response blob. Keying the file
    # by state alone was a silent defect: its contents depend on which cells
    # were asked for, so a 60-cell demo run poisoned the cache for a
    # 62,845-cell state run, which then read 60 rows and looked like "that is
    # all the soil there is". Cells already known are reused, only the rest are
    # queried, and the store grows monotonically.
    known: dict[str, str | None] = {}
    if cache_path is not None and cache_path.exists():
        for record in json.loads(cache_path.read_text()):
            known[str(record["h3_index"])] = (
                None if record.get("mukey") is None else str(record["mukey"])
            )
    wanted = [str(c) for c in cells["h3_index"]]
    todo = cells[~cells["h3_index"].astype(str).isin(known)].reset_index(drop=True)
    out: list[dict] = []
    index = list(todo["h3_index"])
    for chunk in _point_batches(todo, batch):
        values = ",".join(
            f"({i},'point({lon} {lat})')" for i, lon, lat in chunk
        )
        rows = sda_query(
            "SELECT p.id, m.mukey "
            f"FROM (VALUES {values}) AS p(id, wkt) "
            "CROSS APPLY SDA_Get_Mukey_from_intersection_with_WktWgs84(p.wkt) AS m",
            url=url,
        )
        for raw_id, mukey in rows:
            out.append({"h3_index": index[int(raw_id)], "mukey": str(mukey)})
    for record in out:
        known[str(record["h3_index"])] = str(record["mukey"])
    # Cells that were queried and came back unmapped are recorded as None, so
    # open water and unmapped urban parcels are not re-queried on every run.
    for h3_index in todo["h3_index"].astype(str):
        known.setdefault(h3_index, None)
    if cache_path is not None and not todo.empty:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps([
            {"h3_index": k, "mukey": v} for k, v in sorted(known.items())
        ]))
    return pd.DataFrame([
        {"h3_index": h3_index, "mukey": known[h3_index]}
        for h3_index in wanted
        if known.get(h3_index) is not None
    ], columns=["h3_index", "mukey"])


def _property_sql(mukeys: list[str], depth_cm: int) -> str:
    keys = ",".join(f"'{k}'" for k in mukeys)

    def weighted(column: str) -> str:
        return (
            f"(SELECT SUM(ch.{column}*(ch.hzdepb_r-ch.hzdept_r))"
            f"/NULLIF(SUM(ch.hzdepb_r-ch.hzdept_r),0) "
            "FROM component c JOIN chorizon ch ON ch.cokey=c.cokey "
            "WHERE c.mukey=mu.mukey AND c.majcompflag='Yes' "
            f"AND ch.hzdept_r<{depth_cm} AND ch.{column} IS NOT NULL)"
        )

    def dominant(column: str) -> str:
        return (
            f"(SELECT TOP 1 c.{column} FROM component c WHERE c.mukey=mu.mukey "
            f"AND c.{column} IS NOT NULL ORDER BY c.comppct_r DESC)"
        )

    return (
        "SELECT mu.mukey, "
        f"{dominant('hydgrp')} AS hydgrp, "
        f"{dominant('drainagecl')} AS drainagecl, "
        f"{weighted('claytotal_r')} AS clay_pct, "
        f"{weighted('silttotal_r')} AS silt_pct, "
        f"{weighted('sandtotal_r')} AS sand_pct, "
        # AWC is a per-centimetre fraction, so thickness-multiply and scale to mm
        "(SELECT SUM(ch.awc_r*(ch.hzdepb_r-ch.hzdept_r))*10 "
        "FROM component c JOIN chorizon ch ON ch.cokey=c.cokey "
        "WHERE c.mukey=mu.mukey AND c.majcompflag='Yes' "
        f"AND ch.hzdept_r<{depth_cm} AND ch.awc_r IS NOT NULL) AS awc_mm "
        f"FROM mapunit mu WHERE mu.mukey IN ({keys})"
    )


def fetch_mukey_properties(
    mukeys: list[str],
    *,
    depth_cm: int = PROFILE_DEPTH_CM,
    cache_path: Path | None = None,
    url: str = SDA_URL,
    batch: int = 500,
) -> pd.DataFrame:
    """Depth-weighted soil properties for a list of map unit keys."""
    columns = [
        "mukey", "hydgrp", "drainagecl",
        "clay_pct", "silt_pct", "sand_pct", "awc_mm",
    ]
    # Per-MUKEY store, for the same reason as the cell cache above: what this
    # response contains depends on which map units were requested.
    cached = pd.DataFrame(columns=columns)
    if cache_path is not None and cache_path.exists():
        cached = pd.DataFrame(json.loads(cache_path.read_text()))
        if not cached.empty:
            cached["mukey"] = cached["mukey"].astype(str)
    have = set(cached["mukey"]) if not cached.empty else set()
    unique = sorted({str(k) for k in mukeys} - have)
    rows: list[list] = []
    for i in range(0, len(unique), batch):
        rows.extend(sda_query(_property_sql(unique[i:i + batch], depth_cm), url=url))
    frame = pd.DataFrame(rows, columns=columns) if rows else pd.DataFrame(
        columns=columns,
    )
    for numeric in ("clay_pct", "silt_pct", "sand_pct", "awc_mm"):
        frame[numeric] = pd.to_numeric(frame[numeric], errors="coerce")
    frame["mukey"] = frame["mukey"].astype(str)
    merged = (
        pd.concat([cached, frame], ignore_index=True)
        if not cached.empty else frame
    )
    merged = merged.drop_duplicates(subset="mukey", keep="last")
    if cache_path is not None and unique:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(merged.to_json(orient="records"))
    asked = {str(k) for k in mukeys}
    return merged[merged["mukey"].isin(asked)].reset_index(drop=True)


def cell_soils(
    cells: pd.DataFrame,
    *,
    mukey_cache: Path | None = None,
    property_cache: Path | None = None,
    url: str = SDA_URL,
) -> pd.DataFrame:
    """Per-H3-cell soil properties, joining the two SDA queries.

    Adds ``hsg_runoff_index``, a numeric reading of the hydrologic soil group,
    so a consumer that wants a continuous infiltration term does not have to
    re-encode the class - and so the dual classes (A/D and friends) are handled
    in one place rather than at every call site. Adds ``hydgrp_design`` for the
    consumers that key on the LETTER; see :func:`design_hydgrp` for why an
    unnormalised dual class silently understates runoff.
    """
    mukeys = fetch_cell_mukeys(cells, cache_path=mukey_cache, url=url)
    if mukeys.empty:
        return pd.DataFrame()
    props = fetch_mukey_properties(
        list(mukeys["mukey"]), cache_path=property_cache, url=url,
    )
    joined = mukeys.merge(props, on="mukey", how="left")
    joined["hsg_runoff_index"] = (
        joined["hydgrp"].map(HSG_RUNOFF_INDEX).astype(float)
    )
    # The single class to model with. Kept ALONGSIDE the raw SSURGO value
    # rather than replacing it, so the survey's own answer stays inspectable.
    joined["hydgrp_design"] = joined["hydgrp"].map(design_hydgrp)
    # Water map units - "Water", "Water, saline", and some urban parcels - are
    # real SSURGO records with a mukey but NO horizon data, so every property
    # comes back null. That is correct, not a join failure: there is no soil
    # there to describe. The flag exists because the distinction matters to a
    # consumer, which should keep its own default for these cells rather than
    # treat a null clay fraction as zero clay.
    joined["has_soil_data"] = joined["clay_pct"].notna()
    return joined.reset_index(drop=True)
