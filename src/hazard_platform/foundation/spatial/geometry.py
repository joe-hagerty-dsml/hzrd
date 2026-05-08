"""Geometry validation and repair (skeleton).

TODO: implement against shapely.make_valid when first hazard refactor
requires geometry repair on shared spatial inputs.
"""

from __future__ import annotations


def is_valid(geom) -> bool:
    """Return True if ``geom`` is topologically valid."""
    raise NotImplementedError("foundation/spatial/geometry.is_valid: TODO")


def make_valid(geom):
    """Return a topologically valid version of ``geom`` (or raise)."""
    raise NotImplementedError("foundation/spatial/geometry.make_valid: TODO")
