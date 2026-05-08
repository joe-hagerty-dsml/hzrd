"""Neighbor topology builders (skeleton).

TODO: implement grid/hex k-hop neighbor graphs (h3.k_ring) and weighted
distance graphs when hydrology lateral redistribution lands in Phase 2.
"""

from __future__ import annotations


def build_grid_neighbor_graph(grid_df, *, k: int = 1):
    """Return an edge list for k-hop grid neighbors."""
    raise NotImplementedError("foundation/spatial/topology.build_grid_neighbor_graph: TODO")


def build_hex_neighbor_graph(hex_df, *, k: int = 1):
    """Return an edge list for k-hop hex neighbors (uses h3.k_ring)."""
    raise NotImplementedError("foundation/spatial/topology.build_hex_neighbor_graph: TODO")
