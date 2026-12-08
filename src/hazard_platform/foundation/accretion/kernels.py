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


def sleeve_collection_efficiency(
    sticking_efficiency: NDArray[np.float64],
    *,
    dry_floor: float = 0.25,
) -> NDArray[np.float64]:
    """Fraction of falling snow that joins the sleeve, in ``[dry_floor, 1]``.

    ``eta_coll = dry_floor + (1 - dry_floor) * eta_stick``

    DO NOT MULTIPLY A LOAD BY THE WET-SNOW BAND ALONE. The Snow hazard's
    ``sticking_efficiency`` contains ``wet_snow_temp_band``, which is
    ``exp(-(T-0.5)^2 / (2*1.5^2))`` - **0.0012 at -5 C**. Using it as the
    collection efficiency therefore says a snowstorm at -8 C puts
    essentially nothing on the conductor, and that is the exact defect
    :func:`hazards.snow.kernels.snow_water_equivalent` was corrected for:
    multiplying by that band made the snow composite near-blind to the
    28 % of reported snow events below -5 C, and it scored 0.667 against a
    two-line ``cold_and_wet`` baseline's 0.920.

    Measured here when this function did not exist and the accretion was
    ``SWE * eta_stick`` directly: the conformance regime that loads for 120
    days at -6 C and then thaws produced a mean standing sleeve small
    enough to give a shedding probability of 0.00049, and the regime held
    at -8 C throughout produced EXACTLY ZERO - so "a thaw after a loading
    storm" and "snow that never approaches melting" were both reduced to
    "there was no snow", and the release trigger the claim exists to test
    could not be reached.

    So wet snow adheres BEST and dry snow adheres WORSE, not never: the
    floor keeps a cold storm loading the conductor while leaving the wet
    band its advantage. CALIBRATION STATUS: ``dry_floor`` is a judgement of
    the right order, NOT fitted - dry snow is known to bond poorly and to
    be blown off more readily, and no measured conductor sleeve has been
    compared against this yet.
    """
    if not 0.0 <= dry_floor <= 1.0:
        raise ValueError("dry_floor must be in [0, 1]")
    eta = np.clip(
        np.nan_to_num(np.asarray(sticking_efficiency, dtype=np.float64)),
        0.0, 1.0,
    )
    return dry_floor + (1.0 - dry_floor) * eta


def snow_sleeve_load_kg_m2(
    daily_accretion_kg_m2: NDArray[np.float64],
    temperature_c: NDArray[np.float64],
    *,
    melt_kg_m2_per_degree_day: float = 1.5,
    melt_threshold_c: float = 0.0,
    max_load_kg_m2: float = 40.0,
) -> NDArray[np.float64]:
    """Standing wet-snow sleeve on a conductor, kg/m^2, run forward in time.

    ``L(t) = clip(L(t-1) + A(t) - m * max(T(t) - T_melt, 0), 0, L_max)``

    The sibling of :func:`accumulate_radial_ice_mm`, in the units the
    shedding hazards declare. A sleeve persists between days, so what
    matters to a conductor is the STANDING load, not one day's snowfall -
    which is the whole point of an "antecedent" load.

    ``daily_accretion_kg_m2`` is what actually adheres, not what fell:
    ``snow_water_equivalent_mm * sticking_efficiency`` from the Snow
    hazard. Both are already measured there - SWE is the mass that fell
    (mm of water equivalent, numerically kg/m^2), and the sticking
    efficiency is the wet-snow band times an RH score times a wind bell.
    Re-deriving either here would be a second place for the phase
    partition to disagree with itself.

    ONLY THERMAL ABLATION, AND THAT IS DELIBERATE. A real sleeve is lost
    mechanically as much as thermally - it slips, it is torn off by wind,
    it falls under its own weight - and **mechanical shedding is precisely
    what the Snow Shedding and Line Slap hazards exist to predict**. Taking
    it out of their own input would make the input contain the output, so
    this gives the thermal decay only. :func:`accumulate_radial_ice_mm`
    draws the same line for ice and says so.

    The consequence to keep in mind: this OVERESTIMATES persistence
    wherever a sleeve sheds mechanically, so the load is an upper bound on
    what is still up there. For a hazard asking "was there something to
    shed", an upper bound is the right side to err on - it cannot
    manufacture a release out of nothing, which a floor could.

    ``max_load_kg_m2`` binds INSIDE the recursion rather than clipping the
    result afterwards, so a capped day's load carries into the next day at
    the cap instead of the uncapped value - the same structure
    ``frost_heave.cumulative_heave_step`` uses. It defaults to the 40.0
    that ``SheddingIntensityConfig.load_saturation_kg_m2`` normalises
    against, so the two references cannot drift apart silently.

    CALIBRATION STATUS: ``melt_kg_m2_per_degree_day`` is a degree-day
    factor of the literature's order for an exposed deposit, NOT fitted to
    measured sleeve persistence. Treat the load as a relative magnitude
    until it is checked against observed conductor loads.
    """
    if melt_kg_m2_per_degree_day < 0:
        raise ValueError("melt_kg_m2_per_degree_day must be non-negative")
    if max_load_kg_m2 <= 0:
        raise ValueError("max_load_kg_m2 must be positive")
    gains = np.maximum(
        np.nan_to_num(np.asarray(daily_accretion_kg_m2, dtype=np.float64)), 0.0,
    )
    temps = np.nan_to_num(np.asarray(temperature_c, dtype=np.float64))
    if gains.shape != temps.shape:
        raise ValueError(
            f"shape mismatch: accretion {gains.shape} vs "
            f"temperature {temps.shape}",
        )
    out = np.zeros_like(gains)
    standing = np.zeros(gains.shape[:-1] or (1,), dtype=np.float64)
    for day in range(gains.shape[-1]):
        excess = np.maximum(temps[..., day] - melt_threshold_c, 0.0)
        standing = np.clip(
            standing + gains[..., day]
            - melt_kg_m2_per_degree_day * excess,
            0.0, max_load_kg_m2,
        )
        out[..., day] = standing
    return out


def sleeve_persistence_days(
    load_kg_m2: NDArray[np.float64],
    *,
    present_load_kg_m2: float = 0.1,
    max_days: int = 14,
) -> NDArray[np.float64]:
    """Consecutive days the sleeve has been standing, capped at ``max_days``.

    Counts up while a load is present and resets to zero the day it is
    gone, so it answers "how long has this been up there" rather than "how
    much is there". A long-standing sleeve has had time to bond, settle and
    refreeze, which is why the shedding precursors carry it beside the load
    itself.

    Resets rather than decaying: once the conductor is bare, the clock on
    THIS deposit has stopped, and the next sleeve is a new one.
    """
    if max_days < 1:
        raise ValueError("max_days must be at least 1")
    load = np.nan_to_num(np.asarray(load_kg_m2, dtype=np.float64))
    out = np.zeros_like(load)
    running = np.zeros(load.shape[:-1] or (1,), dtype=np.float64)
    for day in range(load.shape[-1]):
        present = load[..., day] >= present_load_kg_m2
        running = np.where(present, np.minimum(running + 1.0, max_days), 0.0)
        out[..., day] = running
    return out
