"""Direction-aware neighborhood queries for wind / hydrology.

``upwind_neighbors`` ranks immediate H3 neighbors by alignment with a
prevailing-wind bearing — the wind-exposure pipeline uses this to pick
the cells that shelter or expose a target.

``downslope_neighbors`` ranks immediate H3 neighbors by descent — the
hydrology lateral-flow pipeline uses this to route runoff to lower cells.
"""

from __future__ import annotations

import math
from typing import Mapping

import h3
import numpy as np


def _bearing_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Initial bearing from point 1 to point 2 in degrees (0=N, 90=E)."""
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dlon = math.radians(lon2 - lon1)
    x = math.sin(dlon) * math.cos(phi2)
    y = math.cos(phi1) * math.sin(phi2) - math.sin(phi1) * math.cos(phi2) * math.cos(dlon)
    brng = math.degrees(math.atan2(x, y))
    return (brng + 360.0) % 360.0


def _ring_neighbors(cell_id: str, ring: int) -> list[str]:
    return [c for c in h3.grid_ring(cell_id, ring) if c != cell_id]


def upwind_neighbors(
    cell_id: str,
    *,
    prevailing_direction_deg: float,
    k: int = 6,
    ring: int = 1,
) -> list[tuple[str, float]]:
    """Return up to k upwind H3 neighbors, ranked by directional alignment.

    A neighbor is "upwind" when the bearing *from* the source cell *to* the
    neighbor differs from the prevailing wind direction by the smallest angle.
    With the meteorological convention (direction wind blows *from*), this
    pulls neighbors that sit in the wind's source quadrant.

    Args:
        cell_id: Source H3 cell.
        prevailing_direction_deg: Wind comes *from* this bearing (0=N, 90=E).
        k: Max neighbors to return.
        ring: H3 ring radius to search.

    Returns:
        List of ``(neighbor_h3, alignment_score)`` tuples sorted by alignment.
        ``alignment_score`` is in ``[0, 1]`` where 1 = perfectly upwind.
    """
    src_lat, src_lon = h3.cell_to_latlng(cell_id)
    scored: list[tuple[str, float]] = []
    for nb in _ring_neighbors(cell_id, ring):
        nb_lat, nb_lon = h3.cell_to_latlng(nb)
        bearing = _bearing_deg(src_lat, src_lon, nb_lat, nb_lon)
        delta = abs(((bearing - prevailing_direction_deg + 180.0) % 360.0) - 180.0)
        score = 1.0 - delta / 180.0
        scored.append((nb, score))
    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:k]


def downslope_neighbors(
    cell_id: str,
    *,
    dem_lookup: Mapping[str, float],
    k: int = 3,
    ring: int = 1,
    min_drop_m: float = 0.0,
) -> list[tuple[str, float]]:
    """Return up to k downslope H3 neighbors, ranked by elevation drop.

    Args:
        cell_id: Source H3 cell. Must be present in ``dem_lookup``.
        dem_lookup: Mapping from H3 cell id to elevation (metres).
        k: Max neighbors to return.
        ring: H3 ring radius to search.
        min_drop_m: Minimum elevation drop required to qualify as downslope.

    Returns:
        List of ``(neighbor_h3, drop_m)`` tuples sorted by descent (largest
        drop first). Empty if no neighbor satisfies ``min_drop_m``.
    """
    if cell_id not in dem_lookup:
        raise KeyError(f"dem_lookup missing source cell {cell_id!r}")
    src_z = float(dem_lookup[cell_id])
    scored: list[tuple[str, float]] = []
    for nb in _ring_neighbors(cell_id, ring):
        nb_z = dem_lookup.get(nb)
        if nb_z is None:
            continue
        drop = src_z - float(nb_z)
        if drop > min_drop_m:
            scored.append((nb, drop))
    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:k]


def downslope_weights(
    cell_id: str,
    *,
    dem_lookup: Mapping[str, float],
    k: int = 6,
    ring: int = 1,
) -> dict[str, float]:
    """Multiple-flow-direction (MFD) weights for hydrology lateral routing.

    Each downslope neighbor receives a weight proportional to its drop;
    weights sum to 1.0. Cells with no downslope neighbors return ``{}``,
    leaving the caller to interpret the source as a pit / sink.
    """
    drops = downslope_neighbors(
        cell_id, dem_lookup=dem_lookup, k=k, ring=ring, min_drop_m=0.0,
    )
    if not drops:
        return {}
    arr = np.array([d for _, d in drops], dtype=np.float64)
    total = float(arr.sum())
    if total <= 0.0:
        return {}
    return {nb: float(d / total) for nb, d in drops}
