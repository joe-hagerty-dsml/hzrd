r"""Freezing-rain ice accretion: the Jones model, in absolute physical units.

Why this module exists
----------------------
The Ice hazard persisted only ``ice_hazard_index`` - a domain-relative min-max
composite. It never computed an ice load at all, so there was nothing absolute to
check against an engineering threshold or a measured accretion, and the hazard
was unvalidatable by construction. So was every hazard that depends on ice
weight: galloping needs the deposit that makes a conductor section unstable,
snow shedding and line slap need the load that is released.

This is the standard model - Jones (1998), "A simple model for freezing rain ice
loads", the basis of the CRREL ice-load maps and of ASCE 74's ice loading. It
converts precipitation and wind into an **equivalent radial ice thickness**, and
from that a **load per unit length** for a conductor of known diameter.

.. math::

    R_{eq} = \\frac{1}{\\pi \\rho_i} \\sum_j
             \\sqrt{P_j^2 + (3.6\\, V_j\\, W_j)^2}

Both terms inside the root are millimetres per hour of *water equivalent*: the
first is the vertical precipitation flux, the second the horizontal flux of
droplets swept onto the conductor, where ``3.6`` converts m/s times g/m^3 into
mm/hr. Summing them in quadrature rather than adding them is the model's central
assumption - the two fluxes arrive on different faces of the cylinder.

The limitation to read before using the output
----------------------------------------------
**The model is hourly and this platform's forcing is daily.** The quadrature is
non-linear in the precipitation rate, so how a day's total is distributed across
hours changes the answer, and :func:`equivalent_radial_ice_mm` therefore takes
``hours`` explicitly rather than hiding a guess.

The direction of that dependence is counterintuitive and worth stating so nobody
"fixes" it later: for a FIXED total depth, a LONGER event accretes MORE ice, not
less. Liquid water content goes as ``P^0.846``, sublinear in the rate, so the
horizontal flux integrates to ``hours^0.154`` - a gentler, longer event sweeps
more total droplet mass past the conductor than a downpour of the same depth.
With 25 mm at 10 m/s the result runs 15.7 mm over one hour to 23.0 mm over
twenty-four. That is a real sensitivity but a bounded one, a factor of 1.5 across
the whole plausible range, which limits how much the unknown duration can cost.

With no wind the result is independent of ``hours`` entirely - the wind term is
the only non-linear one. Both properties are pinned by tests.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

#: Ice density relative to water. Glaze ice from freezing rain is dense, near
#: 0.9; rime is much lighter, and this model is for glaze.
ICE_DENSITY_RELATIVE = 0.9

#: Ice density in kg/m^3, for the load conversion.
ICE_DENSITY_KG_M3 = 900.0

#: Jones' empirical liquid-water-content relation, W = a * P^b (g/m^3) with the
#: precipitation rate P in mm/hr.
LWC_COEFFICIENT = 0.067
LWC_EXPONENT = 0.846

#: m/s * g/m^3 -> mm/hr of water equivalent.
HORIZONTAL_FLUX_FACTOR = 3.6

#: Typical duration of a freezing-rain episode within a day. A default, not a
#: measurement: see the module docstring on why this cannot be inferred from
#: daily forcing.
DEFAULT_ACCRETION_HOURS = 12.0


def liquid_water_content_g_m3(
    precipitation_rate_mm_hr: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Jones' liquid water content from precipitation rate, g/m^3."""
    rate = np.maximum(np.asarray(precipitation_rate_mm_hr, dtype=np.float64), 0.0)
    return LWC_COEFFICIENT * rate**LWC_EXPONENT


def equivalent_radial_ice_mm(
    freezing_precipitation_mm: NDArray[np.float64],
    wind_speed_mps: NDArray[np.float64],
    *,
    hours: float = DEFAULT_ACCRETION_HOURS,
    ice_density_relative: float = ICE_DENSITY_RELATIVE,
) -> NDArray[np.float64]:
    """Equivalent radial ice thickness from one period's freezing precipitation.

    ``freezing_precipitation_mm`` is the liquid-equivalent depth that fell AS
    freezing rain - the caller applies the phase partition, this kernel does not
    guess it. ``hours`` is the duration that depth is spread over.

    A calm 25 mm event gives 25 / (pi * 0.9) = 8.84 mm of radial glaze, which is
    the model's closed form and a useful reference point: roughly a third of the
    liquid depth becomes radial thickness.
    """
    if hours <= 0:
        raise ValueError(f"hours must be positive, got {hours}")
    depth = np.maximum(np.asarray(freezing_precipitation_mm, dtype=np.float64), 0.0)
    wind = np.maximum(np.asarray(wind_speed_mps, dtype=np.float64), 0.0)
    rate = depth / hours
    lwc = liquid_water_content_g_m3(rate)
    horizontal = HORIZONTAL_FLUX_FACTOR * wind * lwc
    flux = np.sqrt(rate**2 + horizontal**2)
    return hours * flux / (np.pi * ice_density_relative)


def ice_load_kg_m(
    radial_ice_mm: NDArray[np.float64],
    conductor_diameter_mm: NDArray[np.float64] | float,
    *,
    ice_density_kg_m3: float = ICE_DENSITY_KG_M3,
) -> NDArray[np.float64]:
    """Ice mass per unit conductor length, kg/m.

    The ice forms an annulus of thickness ``radial_ice_mm`` around a cylinder of
    diameter ``conductor_diameter_mm``, so its cross-section is
    ``pi * R * (D + R)`` and the load scales with the conductor it forms on - the
    same radial thickness is a heavier load on a fatter conductor. A 25 mm radial
    glaze on a 28 mm conductor is about 3.7 kg/m, which is the severe end of
    ASCE 74's range.
    """
    radial = np.maximum(np.asarray(radial_ice_mm, dtype=np.float64), 0.0) * 1e-3
    diameter = np.asarray(conductor_diameter_mm, dtype=np.float64) * 1e-3
    return np.pi * ice_density_kg_m3 * radial * (diameter + radial)


def accumulate_radial_ice_mm(
    daily_radial_ice_mm: NDArray[np.float64],
    temperature_c: NDArray[np.float64],
    *,
    melt_mm_per_degree_day: float = 1.5,
    melt_threshold_c: float = 0.0,
) -> NDArray[np.float64]:
    """Run a deposit forward in time, melting it off above freezing.

    Accretion persists between days, so the load that matters to a conductor is
    the standing deposit rather than one day's increment. Ablation is a
    degree-day term: above ``melt_threshold_c`` the deposit loses
    ``melt_mm_per_degree_day`` per degree per day, floored at zero.

    A degree-day melt is a deliberate simplification - real shedding is
    mechanical as much as thermal, and is what the Snow Shedding and Line Slap
    hazards model - so this gives the thermal decay only, and will overestimate
    persistence where a deposit sheds mechanically.
    """
    increments = np.maximum(np.asarray(daily_radial_ice_mm, dtype=np.float64), 0.0)
    temps = np.asarray(temperature_c, dtype=np.float64)
    if increments.shape != temps.shape:
        raise ValueError(
            f"shape mismatch: accretion {increments.shape} vs "
            f"temperature {temps.shape}",
        )
    out = np.zeros_like(increments)
    # Along the LAST axis, so an (n_cells, n_days) panel runs per cell.
    standing = np.zeros(increments.shape[:-1] or (1,), dtype=np.float64)
    if increments.ndim == 1:
        standing = np.zeros(1, dtype=np.float64)
    n_days = increments.shape[-1]
    for day in range(n_days):
        gain = increments[..., day]
        excess = np.maximum(temps[..., day] - melt_threshold_c, 0.0)
        standing = np.maximum(
            standing + gain - melt_mm_per_degree_day * excess, 0.0,
        )
        out[..., day] = standing
    return out
