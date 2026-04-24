"""H3 hexagonal grid utilities for spatial indexing and domain generation."""

from __future__ import annotations

import h3
import numpy as np
import pandas as pd

from hazard_platform.config.models import BoundingBox


def generate_h3_cells(bbox: BoundingBox, resolution: int) -> pd.DataFrame:
    """Generate all H3 cells covering a bounding box at a given resolution.

    Args:
        bbox: Geographic bounding box in WGS84.
        resolution: H3 resolution (0-15).

    Returns:
        DataFrame with columns: h3_index, centroid_lat, centroid_lon.

    Raises:
        ValueError: If no H3 cells are found for the given bbox and resolution.
    """
    polygon = h3.LatLngPoly(
        [
            (bbox.min_lat, bbox.min_lon),
            (bbox.min_lat, bbox.max_lon),
            (bbox.max_lat, bbox.max_lon),
            (bbox.max_lat, bbox.min_lon),
        ]
    )

    cells = sorted(h3.polygon_to_cells(polygon, resolution))

    if not cells:
        raise ValueError(
            f"No H3 cells found for bbox {bbox} at resolution {resolution}. "
            "Check that the bounding box is valid."
        )

    lats = []
    lons = []
    for cell in cells:
        lat, lon = h3.cell_to_latlng(cell)
        lats.append(lat)
        lons.append(lon)

    return pd.DataFrame({
        "h3_index": cells,
        "centroid_lat": lats,
        "centroid_lon": lons,
    })


def add_parent_indices(
    df: pd.DataFrame,
    child_col: str = "h3_index",
    parent_resolutions: list[int] | None = None,
) -> pd.DataFrame:
    """Add parent H3 index columns for given resolutions.

    Args:
        df: DataFrame with an H3 index column.
        child_col: Name of the column containing H3 indices.
        parent_resolutions: List of parent resolutions to add. Defaults to [7, 8].

    Returns:
        DataFrame with additional columns named h3_res{N} for each parent resolution.
    """
    if parent_resolutions is None:
        parent_resolutions = [7, 8]

    result = df.copy()
    for res in parent_resolutions:
        col_name = f"h3_res{res}"
        result[col_name] = result[child_col].apply(lambda idx, r=res: h3.cell_to_parent(idx, r))

    return result


def h3_to_lat(h3_index: str) -> float:
    """Get the latitude of an H3 cell centroid.

    Args:
        h3_index: H3 cell index string.

    Returns:
        Latitude in degrees.
    """
    lat, _ = h3.cell_to_latlng(h3_index)
    return lat


def h3_to_lon(h3_index: str) -> float:
    """Get the longitude of an H3 cell centroid.

    Args:
        h3_index: H3 cell index string.

    Returns:
        Longitude in degrees.
    """
    _, lon = h3.cell_to_latlng(h3_index)
    return lon


def lat_lon_to_h3(lat: float, lon: float, resolution: int) -> str:
    """Convert a lat/lon coordinate to an H3 index.

    Args:
        lat: Latitude in degrees.
        lon: Longitude in degrees.
        resolution: H3 resolution (0-15).

    Returns:
        H3 cell index string.
    """
    return h3.latlng_to_cell(lat, lon, resolution)


def get_h3_neighbors(h3_index: str) -> list[str]:
    """Get the immediate neighbors of an H3 cell (ring 1, excluding center).

    Args:
        h3_index: H3 cell index string.

    Returns:
        List of neighboring H3 cell index strings.
    """
    ring = h3.grid_disk(h3_index, 1)
    return sorted(idx for idx in ring if idx != h3_index)


def build_neighbor_table(
    cells: list[str],
    computation_crs: str = "EPSG:32619",
) -> pd.DataFrame:
    """Build a neighbor relationship table with distances and weights.

    For each cell, finds its immediate H3 neighbors that are also in the
    provided cell set, computes metric distances, and normalizes weights.

    Args:
        cells: List of H3 cell indices forming the domain.
        computation_crs: CRS for metric distance computation.

    Returns:
        DataFrame with columns: h3_index, neighbor_index, distance_m, weight.
    """
    from hazard_platform.spatial.crs import transform_coords

    cell_set = set(cells)

    # Pre-compute projected coordinates for all cells
    lats = np.array([h3.cell_to_latlng(c)[0] for c in cells])
    lons = np.array([h3.cell_to_latlng(c)[1] for c in cells])
    xs, ys = transform_coords(
        np.array([h3.cell_to_latlng(c)[1] for c in cells]),
        np.array([h3.cell_to_latlng(c)[0] for c in cells]),
        "EPSG:4326",
        computation_crs,
    )
    coord_map = {c: (xs[i], ys[i]) for i, c in enumerate(cells)}

    records = []
    for cell in cells:
        cx, cy = coord_map[cell]
        neighbors = get_h3_neighbors(cell)
        valid_neighbors = [n for n in neighbors if n in cell_set]

        for nb in valid_neighbors:
            nx, ny = coord_map[nb]
            dist = float(np.sqrt((cx - nx) ** 2 + (cy - ny) ** 2))
            records.append({
                "h3_index": cell,
                "neighbor_index": nb,
                "distance_m": round(dist, 2),
            })

    df = pd.DataFrame(records)
    if len(df) == 0:
        df["weight"] = pd.Series(dtype=float)
        return df

    # Compute weights as inverse distance, normalized per cell
    df["inv_dist"] = 1.0 / df["distance_m"].clip(lower=1.0)
    group_sums = df.groupby("h3_index")["inv_dist"].transform("sum")
    df["weight"] = np.where(group_sums > 0, df["inv_dist"] / group_sums, 0.0)
    df = df.drop(columns=["inv_dist"])
    return df


def h3_cell_area_km2(resolution: int) -> float:
    """Get the average area of an H3 cell at a given resolution in km squared.

    Args:
        resolution: H3 resolution (0-15).

    Returns:
        Average cell area in square kilometers.
    """
    return h3.average_hexagon_area(resolution, unit="km^2")
