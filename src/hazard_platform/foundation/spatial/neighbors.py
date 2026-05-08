"""Higher-level neighborhood queries (skeleton).

TODO: implement upwind neighborhoods, downslope neighborhoods, and
weighted distance kernels for hydrology / wind exposure.
"""

from __future__ import annotations


def upwind_neighbors(cell_id: str, *, prevailing_direction_deg: float, k: int):
    """Return the k upwind neighbors for a given cell."""
    raise NotImplementedError("foundation/spatial/neighbors.upwind_neighbors: TODO")


def downslope_neighbors(cell_id: str, *, dem_lookup, k: int):
    """Return the k downslope neighbors using a DEM lookup."""
    raise NotImplementedError("foundation/spatial/neighbors.downslope_neighbors: TODO")
