"""Canonical meteorology column names, and the aliases hazards accept.

Every hazard pipeline reads its met inputs by name with a fallback default,
which makes a name mismatch **silent**: the pipeline runs, the column is
missing, and the default stands in for real weather. That is exactly what
happened with relative humidity.

Four hazards - Flood, Frost Heave, Salt Spray and Wet-Dry - read
``relative_humidity_pct``, a name nothing in the platform produces. The
canonical column is ``relative_humidity_mean_pct``: it is what
``schemas.silver`` declares, what ``sources.gridmet`` derives from ``rmin``
and ``rmax``, and what the other hazards read. So those four ran on a
constant 75 % humidity in every production run through
``orchestration.state_runner`` - and for Wet-Dry and Salt Spray humidity is
not peripheral, it drives time-of-wetness, which gates the wetness term in
one and the flashover term in the other.

The fix is a resolution ORDER rather than a rename: the canonical name is
tried first, then the legacy one. That keeps any caller that supplies the old
name working - several hazard tests do - while making the production frame
resolve correctly.

:func:`first_present` is the shared accessor behaviour. Pipelines keep their
own panel-aware closures, because a panel gather differs from a row-index
take, but they resolve the NAME through these tuples so there is one place
where the aliasing lives.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

#: Mean daily relative humidity, canonical first.
RELATIVE_HUMIDITY: tuple[str, ...] = (
    "relative_humidity_mean_pct",
    "relative_humidity_pct",
)

#: Mean daily air temperature, canonical first. ``temperature_c`` is the name
#: the sensitivity manifests use, because that is what the analytical models
#: are written in.
MEAN_TEMPERATURE: tuple[str, ...] = (
    "temperature_mean_c",
    "temperature_c",
)

#: Near-surface wind speed in m/s, canonical first. Added when thermal's
#: cold arm needed wind for NWS wind chill - the label it is scored on is
#: literally "Extreme Cold/Wind Chill" and the pipeline did not read wind
#: at all. The adjusted and harmonized names are DELIBERATELY ABSENT:
#: ``wind_speed_terrain_adj_mps`` and friends are wind's own exposure
#: chain, and silently falling back to one of those would make a thermal
#: index depend on a correction applied for a different hazard.
WIND_SPEED: tuple[str, ...] = (
    "wind_speed_mps",
    "wind_speed",
    "wind_speed_10m_mps",
)

#: Downward shortwave radiation, canonical first. Flood read the legacy name
#: and so ran its SNOWMELT on a constant 200 W/m2 - the same defect as the
#: humidity one above, in a different variable.
SOLAR_RADIATION: tuple[str, ...] = (
    "radiation_wm2",
    "solar_radiation_wm2",
)


def first_present(
    names: str | Sequence[str], available: Iterable[str],
) -> str | None:
    """Return the first of ``names`` present in ``available``, else ``None``.

    ``names`` may be a single column name, so call sites can pass either a
    plain string or one of the alias tuples above without branching.
    """
    candidates = (names,) if isinstance(names, str) else tuple(names)
    have = set(available)
    for candidate in candidates:
        if candidate in have:
            return candidate
    return None
