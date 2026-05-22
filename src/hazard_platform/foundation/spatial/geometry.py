"""Geometry validation and repair on shapely objects.

Thin wrapper around ``shapely.validation`` so every engine repairs
geometry through the same code path and we can keep a single QA hook.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np
from shapely.geometry.base import BaseGeometry
from shapely.validation import explain_validity, make_valid as _shapely_make_valid


def is_valid(geom: BaseGeometry) -> bool:
    """Return True if ``geom`` is topologically valid."""
    return bool(geom.is_valid)


def validity_reason(geom: BaseGeometry) -> str:
    """Return a human-readable reason for invalidity, or ``"Valid Geometry"``."""
    return explain_validity(geom)


def make_valid(geom: BaseGeometry) -> BaseGeometry:
    """Return a topologically valid version of ``geom``.

    Uses shapely's ``make_valid`` (GEOS ``MakeValid``). Already-valid
    inputs are returned unchanged.
    """
    if geom.is_valid:
        return geom
    return _shapely_make_valid(geom)


def repair_geometry_series(geoms: Iterable[BaseGeometry]) -> tuple[list[BaseGeometry], int]:
    """Apply :func:`make_valid` to every geometry; report repair count.

    Returns ``(repaired_list, n_invalid_input)``.
    """
    arr = list(geoms)
    n_invalid = int(np.sum([not g.is_valid for g in arr]))
    repaired = [make_valid(g) for g in arr]
    return repaired, n_invalid
