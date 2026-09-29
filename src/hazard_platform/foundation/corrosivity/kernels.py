"""Atmospheric corrosivity in absolute units: the ISO 9223 dose-response.

Why this module exists
----------------------
The Corrosion hazard persisted only ``corrosion_hazard_index`` and a set of
dimensionless loadings. It never computed a corrosion RATE, so there was nothing
to compare against a measured mass loss, an ISO corrosivity category, or an
asset-life calculation - the model could rank cells but could not say how fast
anything corrodes.

This implements the standard: ISO 9223:2012 Annex B, the dose-response function
for carbon steel's first-year corrosion rate.

.. math::

    r_{corr} = 1.77 P_d^{0.52} e^{0.020 RH + f_{St}}
             + 0.102 S_d^{0.62} e^{0.033 RH + 0.040 T}

with ``f_St = 0.150(T-10)`` for ``T <= 10`` and ``-0.054(T-10)`` above it. The
two terms are the sulfur pathway and the chloride pathway; they add rather than
compete, which is why an industrial coastal site is worse than either alone.

The unit discipline that makes this correct
-------------------------------------------
**Every input is an ANNUAL AVERAGE and the output is a FIRST-YEAR rate.**
Evaluating this per-day with that day's humidity would be a category error - it
would return "the annual rate implied if this day lasted a year", which is not a
daily corrosion increment and is not comparable to anything measured. Callers
must pass rolling-annual means; :func:`first_year_rate_um_yr` cannot check that
for them, so it is stated here and in the pipeline that uses it.

The rate is also FIRST-YEAR. Steady-state corrosion is slower, because the
product layer is partly protective; ISO 9224 gives the long-term extrapolation
and this module does not attempt it.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

#: ISO 9223 Table C.1 upper bounds on first-year carbon-steel corrosion rate,
#: micrometres per year. C1 is the mildest; CX is the extreme marine/industrial
#: category added in the 2012 revision.
CATEGORY_UPPER_BOUNDS_UM_YR: tuple[tuple[float, str], ...] = (
    (1.3, "C1"),
    (25.0, "C2"),
    (50.0, "C3"),
    (80.0, "C4"),
    (200.0, "C5"),
    (700.0, "CX"),
)

#: Returned above CX's bound: ISO 9223 does not define a category there, and
#: naming one would invent a standard.
ABOVE_RANGE = "above-CX"

TEMPERATURE_BREAK_C = 10.0


def _temperature_term(temperature_c: NDArray[np.float64]) -> NDArray[np.float64]:
    """``f_St``: the sulfur pathway's temperature dependence, which CHANGES SIGN.

    Below 10 C the rate rises with temperature as reaction kinetics speed up;
    above 10 C it falls, because the surface dries faster and time of wetness
    drops. A single monotonic term would be wrong in one half of the range.
    """
    temps = np.asarray(temperature_c, dtype=np.float64)
    return np.where(
        temps <= TEMPERATURE_BREAK_C,
        0.150 * (temps - TEMPERATURE_BREAK_C),
        -0.054 * (temps - TEMPERATURE_BREAK_C),
    )


def first_year_rate_um_yr(
    sulfur_deposition_mg_m2_day: NDArray[np.float64],
    chloride_deposition_mg_m2_day: NDArray[np.float64],
    relative_humidity_pct: NDArray[np.float64],
    temperature_c: NDArray[np.float64],
) -> NDArray[np.float64]:
    """First-year corrosion rate for carbon steel, micrometres per year.

    All four inputs are ANNUAL AVERAGES - see the module docstring. Deposition
    rates are mg/(m^2 day), humidity is a percentage, temperature is Celsius.

    Reference points from the standard's own environment descriptions: a rural
    inland site (5 / 3 mg/m2/d, 70 %, 10 C) returns about 20 um/yr, category C2;
    a severe marine site (15 / 500, 82 %, 18 C) returns about 172, category C5.
    """
    p_d = np.maximum(np.asarray(sulfur_deposition_mg_m2_day, dtype=np.float64), 0.0)
    s_d = np.maximum(np.asarray(chloride_deposition_mg_m2_day, dtype=np.float64), 0.0)
    rh = np.asarray(relative_humidity_pct, dtype=np.float64)
    temps = np.asarray(temperature_c, dtype=np.float64)
    sulfur = 1.77 * p_d**0.52 * np.exp(0.020 * rh + _temperature_term(temps))
    chloride = 0.102 * s_d**0.62 * np.exp(0.033 * rh + 0.040 * temps)
    return sulfur + chloride


def corrosivity_category(rate_um_yr: NDArray[np.float64]) -> NDArray[np.str_]:
    """Map a first-year rate onto its ISO 9223 corrosivity category."""
    rates = np.asarray(rate_um_yr, dtype=np.float64)
    out = np.full(rates.shape, ABOVE_RANGE, dtype=object)
    # Assign from the top down so each rate lands in its lowest matching band.
    for bound, name in reversed(CATEGORY_UPPER_BOUNDS_UM_YR):
        out[rates <= bound] = name
    out[~np.isfinite(rates)] = ""
    return np.asarray(out, dtype=str)
