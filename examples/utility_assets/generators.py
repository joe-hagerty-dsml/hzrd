"""Mock utility-network GIS generators — realistic interconnected topology.

Builds a connected utility network with:

1. **Transmission backbone** (115kV) — a trunk line crossing the territory
2. **Substations** — tapped off the transmission backbone
3. **Sub-transmission ring** (34kV) — connecting adjacent substations
4. **Distribution feeders** (13.2kV) — radial tree feeders from each sub,
   following a road-grid pattern with laterals
5. **Equipment** — transformers, switches, etc. on distribution poles

The network is spatially compact (~15 km across) centered on the Providence
metro area so feeders overlap and the topology looks realistic.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd

try:
    import h3
    _HAS_H3 = True
except Exception:
    _HAS_H3 = False


# ───────────────────────────────────────────────────────────────────────────
# Domain
# ───────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class UtilityDomain:
    """Compact service territory centered on Providence RI."""

    center_lat: float = 41.75
    center_lon: float = -71.45
    radius_km: float = 8.0          # ~16 km across
    n_substations: int = 6
    feeders_per_sub: int = 4
    poles_per_feeder: int = 55
    span_length_m: float = 65.0
    equipment_per_100_poles: int = 18
    # Legacy bbox API (computed from center+radius)
    @property
    def min_lat(self) -> float:
        return self.center_lat - self.radius_km / 111.0
    @property
    def max_lat(self) -> float:
        return self.center_lat + self.radius_km / 111.0
    @property
    def min_lon(self) -> float:
        return self.center_lon - self.radius_km / (111.0 * math.cos(math.radians(self.center_lat)))
    @property
    def max_lon(self) -> float:
        return self.center_lon + self.radius_km / (111.0 * math.cos(math.radians(self.center_lat)))


CONDUCTOR_TYPES = ["ACSR_Linnet", "ACSR_Penguin", "AAC_Rose",
                   "AAAC_Azusa", "Copper_4/0"]
POLE_CLASSES = ["class_1", "class_2", "class_3", "class_4", "class_5"]
EQUIPMENT_TYPES = ["transformer", "switch", "recloser", "regulator",
                   "capacitor_bank", "arrester"]

# Degrees-per-metre helpers
_M_PER_DEG_LAT = 111_000.0

def _m_per_deg_lon(lat: float) -> float:
    return 111_000.0 * max(math.cos(math.radians(lat)), 0.01)


def _step(lat: float, lon: float, bearing_rad: float,
          dist_m: float) -> tuple[float, float]:
    """One step in lat/lon along a bearing."""
    return (
        lat + dist_m * math.cos(bearing_rad) / _M_PER_DEG_LAT,
        lon + dist_m * math.sin(bearing_rad) / _m_per_deg_lon(lat),
    )


def _in_domain(lat: float, lon: float, d: UtilityDomain) -> bool:
    return d.min_lat <= lat <= d.max_lat and d.min_lon <= lon <= d.max_lon


# ───────────────────────────────────────────────────────────────────────────
# 1. Substations — clustered on a ring around the center
# ───────────────────────────────────────────────────────────────────────────

def generate_substations(
    domain: UtilityDomain = UtilityDomain(), seed: int = 1001,
) -> pd.DataFrame:
    """Place substations on a jittered ring around the territory center.

    One substation sits near the center (the main injection point);
    the rest are spaced around a ring at ~60% of the territory radius.
    """
    rng = np.random.default_rng(seed)
    n = domain.n_substations
    ring_radius_km = domain.radius_km * 0.55
    rows = []

    # Central sub
    rows.append({
        "sub_id": "SUB_000",
        "latitude": domain.center_lat + rng.normal(0, 0.002),
        "longitude": domain.center_lon + rng.normal(0, 0.002),
        "voltage_class": "transmission_115kV",
        "capacity_mva": round(float(rng.uniform(80, 150)), 1),
        "commissioned_year": int(rng.integers(1960, 2000)),
    })

    # Ring subs
    for k in range(1, n):
        angle = 2 * math.pi * k / (n - 1) + rng.normal(0, 0.15)
        r_km = ring_radius_km * (0.85 + 0.3 * rng.random())
        lat = domain.center_lat + r_km / 111.0 * math.cos(angle)
        lon = domain.center_lon + r_km / _m_per_deg_lon(domain.center_lat) * 1000 * math.sin(angle)
        rows.append({
            "sub_id": f"SUB_{k:03d}",
            "latitude": float(lat),
            "longitude": float(lon),
            "voltage_class": rng.choice(
                ["transmission_115kV", "subtransmission_34kV"], p=[0.3, 0.7]),
            "capacity_mva": round(float(rng.uniform(20, 100)), 1),
            "commissioned_year": int(rng.integers(1965, 2015)),
        })
    return pd.DataFrame(rows)


# ───────────────────────────────────────────────────────────────────────────
# 2. Transmission backbone + sub-transmission ring
# ───────────────────────────────────────────────────────────────────────────

def _generate_backbone(
    substations: pd.DataFrame, domain: UtilityDomain,
    span_m: float = 200.0, seed: int = 2001,
) -> tuple[list[dict], list[dict]]:
    """Build transmission + sub-transmission lines connecting substations.

    Returns (pole_rows, span_rows) for the backbone circuits.
    """
    rng = np.random.default_rng(seed)
    pole_rows: list[dict] = []
    span_rows: list[dict] = []
    pole_seq = 0

    def _connect(sub_a: pd.Series, sub_b: pd.Series,
                 voltage: str, feeder_id: str) -> None:
        nonlocal pole_seq
        lat_a, lon_a = sub_a["latitude"], sub_a["longitude"]
        lat_b, lon_b = sub_b["latitude"], sub_b["longitude"]
        dy = (lat_b - lat_a) * _M_PER_DEG_LAT
        dx = (lon_b - lon_a) * _m_per_deg_lon(lat_a)
        total_m = math.hypot(dy, dx)
        n_spans = max(2, int(total_m / span_m))
        lats = np.linspace(lat_a, lat_b, n_spans + 1)
        lons = np.linspace(lon_a, lon_b, n_spans + 1)
        # Add small road-like jitter (not perfectly straight)
        for i in range(1, len(lats) - 1):
            lats[i] += rng.normal(0, 0.0003)
            lons[i] += rng.normal(0, 0.0003)

        prev_pole_id = None
        for i in range(len(lats)):
            pid = f"{feeder_id}_P{pole_seq:04d}"
            pole_seq += 1
            pole_rows.append({
                "pole_id": pid, "feeder_id": feeder_id,
                "sub_id": sub_a["sub_id"], "latitude": float(lats[i]),
                "longitude": float(lons[i]),
                "pole_class": "class_1",
                "height_m": round(float(rng.uniform(15, 25)), 1),
                "voltage_class": voltage,
                "commissioned_year": int(rng.integers(1960, 2000)),
            })
            if prev_pole_id is not None:
                _a = pole_rows[-2]; _b = pole_rows[-1]
                dy_s = (_b["latitude"] - _a["latitude"]) * _M_PER_DEG_LAT
                dx_s = (_b["longitude"] - _a["longitude"]) * _m_per_deg_lon(_a["latitude"])
                span_rows.append({
                    "span_id": f"{feeder_id}_S{i-1:04d}", "feeder_id": feeder_id,
                    "from_pole": prev_pole_id, "to_pole": pid,
                    "lat_from": _a["latitude"], "lon_from": _a["longitude"],
                    "lat_to": _b["latitude"], "lon_to": _b["longitude"],
                    "midpoint_lat": (_a["latitude"] + _b["latitude"]) / 2,
                    "midpoint_lon": (_a["longitude"] + _b["longitude"]) / 2,
                    "span_length_m": round(math.hypot(dy_s, dx_s), 1),
                    "azimuth_deg": round((math.degrees(math.atan2(dx_s, dy_s)) + 360) % 360, 1),
                    "conductor_type": "ACSR_Linnet",
                    "voltage_class": voltage,
                })
            prev_pole_id = pid

    subs = substations.sort_values("sub_id").reset_index(drop=True)
    n = len(subs)

    # Transmission trunk: central sub → each ring sub
    central = subs.iloc[0]
    for i in range(1, n):
        _connect(central, subs.iloc[i], "transmission_115kV", f"TX_{i:02d}")

    # Sub-transmission ring: connect adjacent ring subs
    ring = subs.iloc[1:].reset_index(drop=True)
    for i in range(len(ring)):
        j = (i + 1) % len(ring)
        _connect(ring.iloc[i], ring.iloc[j], "subtransmission_34kV",
                 f"ST_{i:02d}")

    return pole_rows, span_rows


# ───────────────────────────────────────────────────────────────────────────
# 3. Distribution feeders — road-grid with laterals
# ───────────────────────────────────────────────────────────────────────────

def _build_feeder(
    origin: tuple[float, float], bearing_deg: float,
    n_poles: int, span_m: float,
    rng: np.random.Generator, domain: UtilityDomain,
) -> list[tuple[float, float]]:
    """Build a feeder trunk with lateral taps.

    Road-grid style: the trunk snaps to near-cardinal directions
    and makes 90° turns. Laterals branch off at intervals.
    """
    snap = [0, 90, 180, 270]
    bearing = math.radians(min(snap, key=lambda a: abs((a - bearing_deg + 180) % 360 - 180)))

    points: list[tuple[float, float]] = [origin]
    lat, lon = origin
    next_turn = rng.integers(10, 20)
    next_lateral = rng.integers(5, 10)
    turn_count = 0

    for i in range(1, n_poles):
        if i == next_turn and turn_count < 3:
            bearing += math.radians(rng.choice([-90, 90]))
            next_turn = i + rng.integers(12, 25)
            turn_count += 1

        b = bearing + math.radians(rng.normal(0, 1.0))
        lat, lon = _step(lat, lon, b, span_m)
        if not _in_domain(lat, lon, domain):
            break
        points.append((lat, lon))

        # Lateral branch
        if i == next_lateral:
            lb = bearing + math.radians(rng.choice([-90, 90]))
            n_lat = rng.integers(3, 8)
            ll, lo = lat, lon
            for _ in range(n_lat):
                ll, lo = _step(ll, lo, lb + math.radians(rng.normal(0, 0.8)), span_m)
                if not _in_domain(ll, lo, domain):
                    break
                points.append((ll, lo))
            next_lateral = i + rng.integers(6, 12)

    return points


def generate_poles(
    substations: pd.DataFrame,
    domain: UtilityDomain = UtilityDomain(),
    seed: int = 1002,
) -> pd.DataFrame:
    """Generate distribution poles as road-following feeders from each sub."""
    rng = np.random.default_rng(seed)

    # Start with backbone poles
    bb_poles, bb_spans = _generate_backbone(substations, domain, seed=seed + 900)

    rows = list(bb_poles)
    feeder_seq = 0
    for _, sub in substations.iterrows():
        base_bearing = rng.uniform(0, 90)
        for k in range(domain.feeders_per_sub):
            bearing = base_bearing + 360.0 * k / domain.feeders_per_sub + rng.normal(0, 10)
            path = _build_feeder(
                origin=(sub["latitude"], sub["longitude"]),
                bearing_deg=bearing, n_poles=domain.poles_per_feeder,
                span_m=domain.span_length_m, rng=rng, domain=domain,
            )
            if len(path) < 3:
                continue
            fid = f"FDR_{feeder_seq:04d}"
            feeder_seq += 1
            for i, (lat, lon) in enumerate(path):
                rows.append({
                    "pole_id": f"{fid}_P{i:03d}", "feeder_id": fid,
                    "sub_id": sub["sub_id"],
                    "latitude": float(lat), "longitude": float(lon),
                    "pole_class": rng.choice(POLE_CLASSES,
                                             p=[0.10, 0.20, 0.30, 0.25, 0.15]),
                    "height_m": round(float(rng.uniform(9.0, 14.0)), 1),
                    "voltage_class": "primary_13.2kV",
                    "commissioned_year": int(rng.integers(1960, 2025)),
                })
    return pd.DataFrame(rows)


def generate_conductors(poles: pd.DataFrame, seed: int = 1003) -> pd.DataFrame:
    """Conductor spans connecting consecutive poles within each feeder."""
    rng = np.random.default_rng(seed)
    rows = []
    for fid, g in poles.sort_values(["feeder_id", "pole_id"]).groupby("feeder_id"):
        g = g.reset_index(drop=True)
        ctype = rng.choice(CONDUCTOR_TYPES)
        for i in range(len(g) - 1):
            a, b = g.iloc[i], g.iloc[i + 1]
            dy = (b["latitude"] - a["latitude"]) * _M_PER_DEG_LAT
            dx = (b["longitude"] - a["longitude"]) * _m_per_deg_lon(a["latitude"])
            rows.append({
                "span_id": f"{fid}_S{i:03d}", "feeder_id": fid,
                "from_pole": a["pole_id"], "to_pole": b["pole_id"],
                "lat_from": a["latitude"], "lon_from": a["longitude"],
                "lat_to": b["latitude"], "lon_to": b["longitude"],
                "midpoint_lat": (a["latitude"] + b["latitude"]) / 2,
                "midpoint_lon": (a["longitude"] + b["longitude"]) / 2,
                "span_length_m": round(math.hypot(dy, dx), 1),
                "azimuth_deg": round((math.degrees(math.atan2(dx, dy)) + 360) % 360, 1),
                "conductor_type": ctype, "voltage_class": a["voltage_class"],
            })
    return pd.DataFrame(rows)


def generate_equipment(
    poles: pd.DataFrame, domain: UtilityDomain = UtilityDomain(),
    seed: int = 1004,
) -> pd.DataFrame:
    """Pole-mounted equipment on distribution poles."""
    rng = np.random.default_rng(seed)
    dist_poles = poles[poles["voltage_class"] == "primary_13.2kV"]
    n = max(1, len(dist_poles) * domain.equipment_per_100_poles // 100)
    sample = dist_poles.sample(n=min(n, len(dist_poles)),
                               random_state=seed).reset_index(drop=True)
    rows = []
    for i, p in sample.iterrows():
        rows.append({
            "equipment_id": f"EQ_{i:05d}", "pole_id": p["pole_id"],
            "feeder_id": p["feeder_id"], "sub_id": p["sub_id"],
            "latitude": p["latitude"], "longitude": p["longitude"],
            "equipment_type": rng.choice(EQUIPMENT_TYPES,
                                         p=[0.45, 0.15, 0.08, 0.07, 0.10, 0.15]),
            "install_year": int(rng.integers(1970, 2025)),
            "voltage_class": p["voltage_class"],
        })
    return pd.DataFrame(rows)


# ───────────────────────────────────────────────────────────────────────────
# Orchestrator
# ───────────────────────────────────────────────────────────────────────────

def generate_utility_network(
    domain: UtilityDomain = UtilityDomain(), seed: int = 1000,
) -> dict[str, pd.DataFrame]:
    """Build the full mock utility network."""
    substations = generate_substations(domain, seed=seed + 1)
    poles = generate_poles(substations, domain, seed=seed + 2)
    conductors = generate_conductors(poles, seed=seed + 3)
    equipment = generate_equipment(poles, domain, seed=seed + 4)
    return {
        "substations": substations, "poles": poles,
        "conductors": conductors, "equipment": equipment,
    }


# ───────────────────────────────────────────────────────────────────────────
# H3 + hazard join + exposure summary + interactive map
# ───────────────────────────────────────────────────────────────────────────

def attach_h3_index(
    df: pd.DataFrame, lat_col: str = "latitude", lon_col: str = "longitude",
    resolution: int = 9, out_col: str = "h3_index_res9",
) -> pd.DataFrame:
    if not _HAS_H3:
        raise RuntimeError("h3 library required")
    out = df.copy()
    out[out_col] = [h3.latlng_to_cell(lat, lon, resolution)
                    for lat, lon in zip(out[lat_col], out[lon_col])]
    return out


def join_hazard_to_assets(
    hazard_df: pd.DataFrame, assets_df: pd.DataFrame,
    hazard_cols: Sequence[str], h3_col: str = "h3_index_res9",
    date_col: str | None = None,
) -> pd.DataFrame:
    cols = [h3_col] + list(hazard_cols)
    if date_col is None:
        summary = hazard_df[cols].groupby(h3_col, as_index=False).mean(numeric_only=True)
        return assets_df.merge(summary, on=h3_col, how="left")
    return assets_df.merge(hazard_df[[h3_col, date_col] + list(hazard_cols)],
                           on=h3_col, how="left")


def exposure_summary(
    joined: pd.DataFrame, hazard_col: str, group_col: str = "feeder_id",
    index_breakpoints: Sequence[float] = (0.25, 0.5, 0.75),
) -> pd.DataFrame:
    bp = sorted(index_breakpoints)
    def _regime(v):
        if pd.isna(v): return "unknown"
        if v < bp[0]: return "low"
        if v < bp[1]: return "moderate"
        if v < bp[2]: return "high"
        return "severe"
    tmp = joined.copy()
    tmp["_regime"] = tmp[hazard_col].map(_regime)
    counts = tmp.groupby([group_col, "_regime"]).size().unstack(fill_value=0)
    for c in ("low", "moderate", "high", "severe", "unknown"):
        if c not in counts.columns:
            counts[c] = 0
    stats = tmp.groupby(group_col)[hazard_col].agg(["mean", "max"])
    return counts.join(stats).reset_index()


def interactive_network_map(
    poles: pd.DataFrame, conductors: pd.DataFrame,
    substations: pd.DataFrame, equipment: pd.DataFrame | None = None,
    hazard_col: str | None = None, hazard_label: str = "Hazard Index",
    title: str = "Utility Network", zoom_start: int = 12,
) -> "folium.Map":
    """Leaflet zoomable map with conductor/pole/sub/equipment layers.

    .. deprecated::
        Use :func:`hazard_platform.viz.plat_maps.network_map`, which renders the
        same layers on the GPU. Leaflet materializes one SVG node per pole and
        per span, so a feeder of any size becomes slow to pan; the GPU path
        carries no per-feature DOM nodes at all.

        Retained because it returns a ``folium.Map`` that existing notebooks
        may still manipulate directly.
    """
    import warnings

    warnings.warn(
        "interactive_network_map draws one SVG node per asset; prefer "
        "hazard_platform.viz.plat_maps.network_map, which renders on the GPU.",
        DeprecationWarning,
        stacklevel=2,
    )
    try:
        import branca.colormap as bcm
        import folium
    except ImportError as e:
        raise RuntimeError("folium required") from e

    center_lat = float(poles["latitude"].mean())
    center_lon = float(poles["longitude"].mean())
    m = folium.Map(location=[center_lat, center_lon], zoom_start=zoom_start,
                   tiles="OpenStreetMap")  # CartoDB raster now needs an API key

    color_by_hazard = hazard_col and hazard_col in poles.columns
    if color_by_hazard:
        cmap = bcm.LinearColormap(
            ["#ffffb2", "#fd8d3c", "#e31a1c", "#800026"],
            vmin=0, vmax=1, caption=hazard_label)
        cmap.add_to(m)

    if not color_by_hazard:
        import matplotlib.pyplot as _plt
        import matplotlib.colors as _mc
        _tab20 = _plt.cm.tab20
        _fids = sorted(conductors["feeder_id"].unique())
        _fcolors = {fid: _mc.to_hex(_tab20(i % 20)) for i, fid in enumerate(_fids)}

    span_layer = folium.FeatureGroup(name="Conductors", show=True)
    for _, s in conductors.iterrows():
        if color_by_hazard and hazard_col in conductors.columns:
            v = s.get(hazard_col)
            color = cmap(v) if pd.notna(v) else "#ccc"
        elif color_by_hazard:
            color = "#666"
        else:
            color = _fcolors.get(s["feeder_id"], "#666")
        w = 3 if "transmission" in str(s.get("voltage_class", "")) else (2 if "subtransmission" in str(s.get("voltage_class", "")) else 1.5)
        folium.PolyLine(
            [(s["lat_from"], s["lon_from"]), (s["lat_to"], s["lon_to"])],
            color=color, weight=w, opacity=0.8,
            tooltip=f"<b>{s['span_id']}</b><br>Feeder: {s['feeder_id']}<br>{s['conductor_type']}<br>{s['voltage_class']}<br>{s['span_length_m']}m",
        ).add_to(span_layer)
    span_layer.add_to(m)

    pole_layer = folium.FeatureGroup(name="Poles", show=True)
    for _, p in poles.iterrows():
        fill = cmap(p[hazard_col]) if color_by_hazard and pd.notna(p.get(hazard_col)) else "steelblue"
        r = 2 if p.get("voltage_class") == "primary_13.2kV" else 4
        folium.CircleMarker(
            [p["latitude"], p["longitude"]], radius=r, color="#333",
            fill=True, fill_color=fill, fill_opacity=0.7, weight=0.5,
            tooltip=f"{p['pole_id']}<br>{p.get('pole_class','')}, {p.get('height_m','')}m<br>{p.get('voltage_class','')}<br>Feeder: {p['feeder_id']}",
        ).add_to(pole_layer)
    pole_layer.add_to(m)

    if equipment is not None and len(equipment) > 0:
        eq_layer = folium.FeatureGroup(name="Equipment", show=True)
        for _, eq in equipment.iterrows():
            folium.CircleMarker(
                [eq["latitude"], eq["longitude"]], radius=5,
                color="darkorange", fill=True, fill_color="orange",
                fill_opacity=0.9, weight=1,
                tooltip=f"<b>{eq['equipment_id']}</b><br>{eq['equipment_type']}<br>Pole: {eq['pole_id']}",
            ).add_to(eq_layer)
        eq_layer.add_to(m)

    for _, sub in substations.iterrows():
        folium.Marker(
            [sub["latitude"], sub["longitude"]],
            icon=folium.Icon(color="red", icon="bolt", prefix="fa"),
            tooltip=f"<b>{sub['sub_id']}</b><br>{sub['voltage_class']}<br>{sub['capacity_mva']} MVA",
        ).add_to(m)

    folium.LayerControl().add_to(m)
    return m
