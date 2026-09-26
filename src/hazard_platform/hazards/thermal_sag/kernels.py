"""Pure-numpy kernels for the Thermal Sag Support hazard model.

Thermal Sag is a Phase-E greenfield hazard and a **support** model: it
consumes the Wind hazard's gold output alongside foundation canonicals and
scores loss of ground clearance as conductors heat, elongate and sag.

Why this is not the Thermal Stress hazard
-----------------------------------------

``hazards.thermal`` scores *air*-temperature exposure - degree days,
hot-day counts, anomalies, chronic thermal cycling on equipment. It never
computes a conductor temperature, and for sag that is the only temperature
that matters.

**A conductor is not at air temperature.** Its steady state is a heat
balance - Joule heating plus absorbed sunlight against convective and
radiative loss - and under load on a calm sunny day it runs 30-50 C above
ambient. Two consequences that a model keyed on air temperature cannot
reach:

**Wind is protective, and convective cooling is steeply nonlinear at the
low end.** Going from dead calm to 1 m/s removes far more heat than going
from 5 to 6 m/s (:func:`convective_cooling`), so the dangerous regime is
*near-calm*. A 40 C afternoon with a 5 m/s breeze is safer than a 33 C
afternoon at 0.3 m/s. The worst day of a year is hot, sunny **and still**,
and the hottest air temperature is routinely not it.

That makes this the platform's **third distinct sign on wind**, which is
worth stating plainly because the three sit next to each other:

- ``hazards.wind`` - wind is the hazard; more is worse, monotonically.
- ``hazards.wind_fatigue`` - a *moderate* steady breeze is the hazard;
  gales are harmless because they are turbulent.
- this model - wind is **protective**; calm is the hazard.

**Clearance violation is a threshold on geometry, not on temperature.**
The same conductor temperature is harmless on a short, high span and a
violation on a long, low one, because sag grows with the square of span
length while the clearance budget does not grow at all
(:func:`sag_from_temperature`, :func:`clearance_margin`). Ranking cells by
temperature alone therefore mis-orders them.

On solving the heat balance
---------------------------

The balance is implicit: cooling depends on the conductor temperature being
solved for. :func:`conductor_temperature` resolves it by fixed-point
iteration, which is an *inner* solve at each timestep rather than a
recursion through time - so it is fully vectorized over a whole panel and
the pipeline still has no day loop. Iteration count is fixed rather than
convergence-tested so the cost is deterministic; the residual is returned
so a caller can check it.

Foundation delegations
----------------------

- ``mean_temperature`` / ``diurnal_range``
                                    -> ``foundation.energy_balance.kernels.*``
- ``net_radiation_proxy``           -> ``foundation.energy_balance.kernels``
                                      ``.net_radiation_proxy``
- ``roughness_length``              -> ``foundation.terrain.kernels``
                                      ``.roughness_length``
- ``rolling_mean`` / ``rolling_max`` / ``rolling_sum``
  / ``rolling_exceedance_count``    -> ``foundation.temporal.rolling.*``
- ``sag_exceedance_days``           -> ``foundation.temporal.rolling``
                                      ``.rolling_exceedance_count_partial``
- ``chronic_sag_functional``        -> ``foundation.temporal.rolling``
                                      ``.rolling_cumulative_exposure``
- monthly climatology / anomaly / percentile
                                    -> ``foundation.climatology.kernels.*``

Kept local: the IEEE-738-shaped convective, radiative, solar and Joule
terms, the fixed-point conductor-temperature solve, the thermal elongation,
the catenary sag, the ground clearance and margin, the violation risk, the
favorability composite and the final index.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from hazard_platform.foundation.climatology import kernels as _climatology_kernels
from hazard_platform.foundation.energy_balance import kernels as _eb_kernels
from hazard_platform.foundation.temporal import rolling as _temporal_rolling
from hazard_platform.foundation.terrain import kernels as _terrain_kernels

_STEFAN_BOLTZMANN = 5.670e-8  # W m^-2 K^-4
_KELVIN = 273.15

# ===========================================================================
# Section 1 - Validation
# ===========================================================================


def validate_range(
    x: NDArray[np.float64], lo: float, hi: float,
) -> NDArray[np.float64]:
    """Null out physically impossible values, leaving NaN as NaN."""
    arr = np.asarray(x, dtype=np.float64)
    return np.where((arr < lo) | (arr > hi), np.nan, arr)


# ===========================================================================
# Section 2 - Heat-balance terms (IEEE 738 shaped)
# ===========================================================================


def wind_direction_factor(
    wind_direction_deg: NDArray[np.float64],
    line_bearing_deg: NDArray[np.float64],
    *,
    parallel_floor: float,
) -> NDArray[np.float64]:
    """Cooling effectiveness of the wind's angle to the line, in ``[0, 1]``.

    Wind blowing *across* a conductor cools it far better than wind blowing
    along it, because a parallel flow sits in the conductor's own wake. The
    factor is ``|sin(angle)|`` floored at ``parallel_floor`` - a parallel
    wind still cools somewhat, just much less.

    This is why line orientation matters to ratings: two identical circuits
    in the same weather can run tens of degrees apart if one is crosswind
    and the other is along the prevailing flow.
    """
    if not 0.0 <= parallel_floor <= 1.0:
        raise ValueError("parallel_floor must be in [0, 1]")
    wind = np.nan_to_num(
        np.asarray(wind_direction_deg, dtype=np.float64), nan=0.0,
    )
    line = np.asarray(line_bearing_deg, dtype=np.float64)
    angle = np.deg2rad(wind - line)
    return np.clip(
        parallel_floor + (1.0 - parallel_floor) * np.abs(np.sin(angle)),
        0.0, 1.0,
    )


def convective_cooling(
    t_conductor_c: NDArray[np.float64],
    t_air_c: NDArray[np.float64],
    wind_mps: NDArray[np.float64],
    direction_factor: NDArray[np.float64],
    diameter_m: NDArray[np.float64],
    *,
    natural_coefficient: float,
    forced_coefficient: float,
    forced_exponent: float,
) -> NDArray[np.float64]:
    """Convective heat loss per unit length, in W/m.

    ``q_c = max(natural, forced) * D * (T_c - T_a)`` with

    - ``natural = k_n * (T_c - T_a) ** 0.25`` - free convection, which is
      what remains in dead calm, and
    - ``forced = k_f * dir * (U / D) ** n`` with ``n`` about 0.6.

    Taking the **maximum** rather than the sum is the IEEE 738 convention:
    the two mechanisms do not superpose, the stronger governs.

    The exponent below 1 is the load-bearing detail. Because ``U ** 0.6``
    rises fastest near zero, the first metre per second of wind removes far
    more heat than the sixth - so conductor temperature is acutely sensitive
    to the difference between calm and nearly calm, and comparatively
    insensitive to whether a breeze is 5 or 10 m/s. Any model that treats
    wind linearly, or ignores it, misses where the risk actually lives.
    """
    if natural_coefficient <= 0 or forced_coefficient <= 0:
        raise ValueError("convection coefficients must be positive")
    if forced_exponent <= 0:
        raise ValueError("forced_exponent must be positive")
    delta = np.maximum(
        np.asarray(t_conductor_c, dtype=np.float64)
        - np.asarray(t_air_c, dtype=np.float64),
        0.0,
    )
    u = np.maximum(
        np.nan_to_num(np.asarray(wind_mps, dtype=np.float64), nan=0.0), 0.0,
    )
    d = np.maximum(np.asarray(diameter_m, dtype=np.float64), 1e-6)
    dir_factor = np.clip(
        np.asarray(direction_factor, dtype=np.float64), 0.0, 1.0,
    )
    natural = natural_coefficient * delta ** 0.25
    forced = forced_coefficient * dir_factor * (u / d) ** forced_exponent
    return np.maximum(natural, forced) * d * delta


def radiative_cooling(
    t_conductor_c: NDArray[np.float64],
    t_air_c: NDArray[np.float64],
    diameter_m: NDArray[np.float64],
    *,
    emissivity: float,
) -> NDArray[np.float64]:
    """Radiative heat loss per unit length, in W/m.

    ``q_r = pi * D * eps * sigma * (T_c^4 - T_a^4)`` in kelvin.

    Small next to convection while any wind is blowing, but it is the term
    that stops the conductor running away in dead calm, so it cannot be
    dropped from a model whose critical regime *is* dead calm.
    """
    if not 0.0 < emissivity <= 1.0:
        raise ValueError("emissivity must be in (0, 1]")
    tc = np.asarray(t_conductor_c, dtype=np.float64) + _KELVIN
    ta = np.asarray(t_air_c, dtype=np.float64) + _KELVIN
    d = np.maximum(np.asarray(diameter_m, dtype=np.float64), 0.0)
    return np.pi * d * emissivity * _STEFAN_BOLTZMANN * (tc ** 4 - ta ** 4)


def solar_heat_gain(
    radiation_w_m2: NDArray[np.float64],
    diameter_m: NDArray[np.float64],
    *,
    absorptivity: float,
) -> NDArray[np.float64]:
    """Absorbed solar heat per unit length, in W/m.

    ``q_s = alpha * Q * D`` - the projected area of a cylinder per unit
    length is simply its diameter.
    """
    if not 0.0 < absorptivity <= 1.0:
        raise ValueError("absorptivity must be in (0, 1]")
    q = np.maximum(
        np.nan_to_num(np.asarray(radiation_w_m2, dtype=np.float64), nan=0.0),
        0.0,
    )
    d = np.maximum(np.asarray(diameter_m, dtype=np.float64), 0.0)
    return absorptivity * q * d


def joule_heating(
    current_a: NDArray[np.float64],
    t_conductor_c: NDArray[np.float64],
    *,
    resistance_ohm_per_m_at_20c: float,
    temperature_coefficient: float,
) -> NDArray[np.float64]:
    """Resistive heat per unit length, in W/m.

    ``q_j = I^2 * R_20 * (1 + alpha_R * (T_c - 20))``

    Resistance rises with temperature, so Joule heating is itself a
    positive feedback on conductor temperature - modest for aluminium but
    real, and part of why the heat balance has to be solved rather than
    evaluated.
    """
    if resistance_ohm_per_m_at_20c <= 0:
        raise ValueError("resistance must be positive")
    i = np.maximum(
        np.nan_to_num(np.asarray(current_a, dtype=np.float64), nan=0.0), 0.0,
    )
    tc = np.asarray(t_conductor_c, dtype=np.float64)
    resistance = resistance_ohm_per_m_at_20c * (
        1.0 + temperature_coefficient * (tc - 20.0)
    )
    return i ** 2 * np.maximum(resistance, 0.0)


def conductor_temperature(
    t_air_c: NDArray[np.float64],
    wind_mps: NDArray[np.float64],
    direction_factor: NDArray[np.float64],
    radiation_w_m2: NDArray[np.float64],
    current_a: NDArray[np.float64],
    diameter_m: NDArray[np.float64],
    *,
    natural_coefficient: float,
    forced_coefficient: float,
    forced_exponent: float,
    emissivity: float,
    absorptivity: float,
    resistance_ohm_per_m_at_20c: float,
    temperature_coefficient: float,
    iterations: int,
    relaxation: float,
    max_rise_c: float,
) -> dict[str, NDArray[np.float64]]:
    """Steady-state conductor temperature in deg C, by fixed-point iteration.

    Solves ``q_j(T_c) + q_s = q_c(T_c) + q_r(T_c)``.

    The balance is implicit - both cooling terms and the Joule term depend
    on the temperature being solved for - so it is iterated rather than
    evaluated. This is an **inner** solve at each timestep, not a recursion
    through time, so it stays fully vectorized across a panel and the
    pipeline needs no day loop.

    ``iterations`` is fixed rather than convergence-tested so the cost is
    deterministic and identical for every cell; ``relaxation`` under 1 damps
    the Joule feedback, which would otherwise make the iteration ring.
    The returned ``residual_w_m`` lets a caller confirm convergence instead
    of assuming it - worth checking, because a silently unconverged solve
    would bias every downstream sag.

    Returns ``temperature_c``, ``rise_c`` (above air) and ``residual_w_m``.
    """
    if iterations < 1:
        raise ValueError("iterations must be at least 1")
    if not 0.0 < relaxation <= 1.0:
        raise ValueError("relaxation must be in (0, 1]")
    if max_rise_c <= 0:
        raise ValueError("max_rise_c must be positive")

    air = np.nan_to_num(np.asarray(t_air_c, dtype=np.float64), nan=20.0)
    d = np.maximum(np.asarray(diameter_m, dtype=np.float64), 1e-6)
    q_s = solar_heat_gain(radiation_w_m2, d, absorptivity=absorptivity)

    # Seed a few degrees above air so the natural-convection term, which
    # goes as delta**0.25, has a nonzero gradient to work with.
    t_c = air + 1.0
    for _ in range(iterations):
        q_j = joule_heating(
            current_a, t_c,
            resistance_ohm_per_m_at_20c=resistance_ohm_per_m_at_20c,
            temperature_coefficient=temperature_coefficient,
        )
        q_in = q_j + q_s
        # Conductance per degree implied by the current cooling terms, used
        # to turn the residual into a temperature step.
        delta = np.maximum(t_c - air, 1e-6)
        q_out = convective_cooling(
            t_c, air, wind_mps, direction_factor, d,
            natural_coefficient=natural_coefficient,
            forced_coefficient=forced_coefficient,
            forced_exponent=forced_exponent,
        ) + radiative_cooling(t_c, air, d, emissivity=emissivity)
        conductance = np.maximum(q_out / delta, 1e-9)
        target = air + q_in / conductance
        t_c = t_c + relaxation * (target - t_c)
        t_c = np.clip(t_c, air, air + max_rise_c)

    q_j = joule_heating(
        current_a, t_c,
        resistance_ohm_per_m_at_20c=resistance_ohm_per_m_at_20c,
        temperature_coefficient=temperature_coefficient,
    )
    q_out = convective_cooling(
        t_c, air, wind_mps, direction_factor, d,
        natural_coefficient=natural_coefficient,
        forced_coefficient=forced_coefficient,
        forced_exponent=forced_exponent,
    ) + radiative_cooling(t_c, air, d, emissivity=emissivity)
    return {
        "temperature_c": t_c,
        "rise_c": t_c - air,
        "residual_w_m": q_j + q_s - q_out,
    }


# ===========================================================================
# Section 3 - Sag and clearance
# ===========================================================================


def thermal_elongation(
    t_conductor_c: NDArray[np.float64],
    *,
    reference_temp_c: float,
    expansion_coefficient_per_c: float,
) -> NDArray[np.float64]:
    """Fractional length increase from thermal expansion.

    ``dL/L = alpha * (T_c - T_ref)``. Small - order 1e-3 over a 60 C rise -
    but sag amplifies it, which is the point of the next kernel.
    """
    if expansion_coefficient_per_c <= 0:
        raise ValueError("expansion_coefficient_per_c must be positive")
    tc = np.asarray(t_conductor_c, dtype=np.float64)
    return expansion_coefficient_per_c * (tc - reference_temp_c)


def sag_from_temperature(
    span_m: NDArray[np.float64],
    elongation: NDArray[np.float64],
    *,
    reference_sag_fraction: float,
) -> NDArray[np.float64]:
    """Mid-span sag in metres.

    ``S = L * sqrt((3/8) * (8/3 * s_0^2 + dL/L))``

    From the parabolic approximation ``L_c/L ~= 1 + (8/3)(S/L)^2``: adding
    thermal strain to the conductor length and re-solving for sag gives this
    form, with ``s_0 = S_0/L`` the reference sag ratio at ``T_ref``.

    The geometry is what makes this a span-level rather than a
    temperature-level hazard. Sag scales with span **length**, so the same
    conductor temperature produces a few centimetres of extra sag on a
    100 m span and most of a metre on a 400 m one. Two cells with identical
    weather rank differently purely on geometry, which is why the model
    carries span and attachment height rather than stopping at temperature.
    """
    if reference_sag_fraction <= 0:
        raise ValueError("reference_sag_fraction must be positive")
    span = np.maximum(np.asarray(span_m, dtype=np.float64), 0.0)
    strain = np.asarray(elongation, dtype=np.float64)
    inner = (8.0 / 3.0) * reference_sag_fraction ** 2 + strain
    return span * np.sqrt(np.maximum((3.0 / 8.0) * inner, 0.0))


def ground_clearance(
    attachment_height_m: NDArray[np.float64],
    sag_m: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Clearance from the lowest point of the span to ground, in metres."""
    height = np.asarray(attachment_height_m, dtype=np.float64)
    sag = np.maximum(np.asarray(sag_m, dtype=np.float64), 0.0)
    return np.maximum(height - sag, 0.0)


def clearance_margin(
    clearance_m: NDArray[np.float64],
    design_clearance_m: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Metres of clearance above the design minimum; negative is a violation."""
    return (
        np.asarray(clearance_m, dtype=np.float64)
        - np.asarray(design_clearance_m, dtype=np.float64)
    )


def clearance_violation_risk(
    margin_m: NDArray[np.float64],
    *,
    scale_m: float,
) -> NDArray[np.float64]:
    """Probability-like violation risk in ``[0, 1]`` from the margin.

    ``R = sigmoid(-margin / scale)``: a half at zero margin, rising as the
    span encroaches and falling away as it clears.

    Smooth rather than a hard step because the inputs are daily aggregates
    and the real margin varies within the day and along the span - a cell
    sitting at nominally zero margin is genuinely about as likely to violate
    as not, and a hard threshold would throw that information away.
    """
    if scale_m <= 0:
        raise ValueError("scale_m must be positive")
    margin = np.asarray(margin_m, dtype=np.float64)
    return np.clip(sigmoid(-margin / scale_m), 0.0, 1.0)


# ===========================================================================
# Section 4 - Composite and index
# ===========================================================================


def thermal_sag_favorability(
    rise_norm: NDArray[np.float64],
    calm: NDArray[np.float64],
    solar_norm: NDArray[np.float64],
    *,
    w_rise: float,
    w_calm: float,
    w_solar: float,
) -> NDArray[np.float64]:
    """Daily sag-favorability in ``[0, 1]``.

    A weighted blend of the three conditions that have to coincide - a hot
    conductor, still air, and sun. Kept additive so the column reads as "how
    sag-prone was today" independently of the geometry, which enters through
    the clearance terms instead.
    """
    total = w_rise + w_calm + w_solar
    if total <= 0:
        raise ValueError("favorability weights must sum to a positive value")
    rise = np.clip(np.asarray(rise_norm, dtype=np.float64), 0.0, 1.0)
    still = np.clip(np.asarray(calm, dtype=np.float64), 0.0, 1.0)
    solar = np.clip(np.asarray(solar_norm, dtype=np.float64), 0.0, 1.0)
    return np.clip(
        (w_rise * rise + w_calm * still + w_solar * solar) / total, 0.0, 1.0,
    )


def calm_index(
    wind_mps: NDArray[np.float64], *, reference_mps: float,
) -> NDArray[np.float64]:
    """How still the air is, in ``[0, 1]``.

    ``calm = 1 / (1 + U / U_ref)``, steep near zero to match the convective
    term it stands in for. This is the column that makes the wind sign
    explicit in the output: high values are dangerous here, and would be
    protective in ``hazards.wind``.
    """
    if reference_mps <= 0:
        raise ValueError("reference_mps must be positive")
    u = np.maximum(
        np.nan_to_num(np.asarray(wind_mps, dtype=np.float64), nan=0.0), 0.0,
    )
    return np.clip(1.0 / (1.0 + u / reference_mps), 0.0, 1.0)


def thermal_sag_index(
    violation_risk: NDArray[np.float64],
    favorability: NDArray[np.float64],
    sag_norm: NDArray[np.float64],
    exceedance_norm: NDArray[np.float64],
    chronic_norm: NDArray[np.float64],
    anomaly_norm: NDArray[np.float64],
    *,
    c1: float,
    c2: float,
    c3: float,
    c4: float,
    c5: float,
    c6: float,
    scale: float,
    center: float,
) -> NDArray[np.float64]:
    """Composite thermal-sag hazard index in ``[0, 1]``.

    Violation risk carries the most weight - it is the operational question
    - with the raw sag kept separate because a span can be sagging hard and
    still be comfortably clear if it was built high.
    """
    total = c1 + c2 + c3 + c4 + c5 + c6
    if total <= 0:
        raise ValueError("hazard-index weights must sum to a positive value")

    def _u(x: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.clip(
            np.nan_to_num(np.asarray(x, dtype=np.float64), nan=0.0), 0.0, 1.0,
        )

    z = (
        c1 * _u(violation_risk)
        + c2 * _u(favorability)
        + c3 * _u(sag_norm)
        + c4 * _u(exceedance_norm)
        + c5 * _u(chronic_norm)
        + c6 * _u(anomaly_norm)
    ) / total
    return np.clip(sigmoid((z - center) / scale), 0.0, 1.0)


def sigmoid(z: NDArray[np.float64]) -> NDArray[np.float64]:
    """Numerically stable logistic function."""
    arr = np.asarray(z, dtype=np.float64)
    return np.where(
        arr >= 0,
        1.0 / (1.0 + np.exp(-np.clip(arr, -700, 700))),
        np.exp(np.clip(arr, -700, 700)) / (1.0 + np.exp(np.clip(arr, -700, 700))),
    )


def min_max_normalize(
    x: NDArray[np.float64], axis: int | None = None,
) -> NDArray[np.float64]:
    """Min-max normalize, over the whole array or along one axis.

    ``axis=None`` (the default) is the whole-array form the domain-wide
    normalization before the hazard index needs. ``axis=-1`` normalizes
    each series against its own range, which is what a
    ``(n_cells, n_days)`` panel needs so that one cell's extremes cannot
    move another cell's normalized values.

    Both paths are bitwise identical per series: min and max are exact
    selections, and the subtract/divide that follow are single IEEE
    operations.
    """
    if axis is None:
        valid = x[~np.isnan(x)]
        if len(valid) == 0:
            return np.full_like(x, np.nan)
        x_min, x_max = np.min(valid), np.max(valid)
        denom = x_max - x_min
        if denom < 1e-10:
            return np.where(np.isnan(x), np.nan, 0.5)
        return (x - x_min) / denom

    arr = np.asarray(x, dtype=np.float64)
    nan_mask = np.isnan(arr)
    x_min = np.where(nan_mask, np.inf, arr).min(axis=axis, keepdims=True)
    x_max = np.where(nan_mask, -np.inf, arr).max(axis=axis, keepdims=True)
    denom = x_max - x_min
    degenerate = denom < 1e-10
    scaled = (arr - x_min) / np.where(degenerate, 1.0, denom)
    out = np.where(degenerate, np.where(nan_mask, np.nan, 0.5), scaled)
    all_nan = nan_mask.all(axis=axis, keepdims=True)
    return np.where(all_nan, np.nan, out)


# ===========================================================================
# Foundation delegations - thin wrappers
# ===========================================================================


def mean_temperature(
    t_min: NDArray[np.float64], t_max: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Wrapper around :func:`foundation.energy_balance.kernels.mean_temperature`."""
    return _eb_kernels.mean_temperature(t_min, t_max)


def diurnal_range(
    t_min: NDArray[np.float64], t_max: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Wrapper around :func:`foundation.energy_balance.kernels.diurnal_range`."""
    return _eb_kernels.diurnal_range(t_min, t_max)


def net_radiation_proxy(
    sw_in_w_m2: NDArray[np.float64],
    *,
    albedo: NDArray[np.float64],
    t_mean_c: NDArray[np.float64],
    humidity_proxy: NDArray[np.float64],
    absorbed_fraction: float,
    longwave_temperature_coef: float,
    longwave_humidity_coef: float,
) -> NDArray[np.float64]:
    """Wrapper around :func:`foundation.energy_balance.kernels.net_radiation_proxy`."""
    return _eb_kernels.net_radiation_proxy(
        sw_in_w_m2,
        albedo=albedo,
        t_mean_c=t_mean_c,
        humidity_proxy=humidity_proxy,
        absorbed_fraction=absorbed_fraction,
        longwave_temperature_coef=longwave_temperature_coef,
        longwave_humidity_coef=longwave_humidity_coef,
    )


def roughness_length(
    nlcd_class: NDArray[np.int64], table: dict[int, float], default: float,
) -> NDArray[np.float64]:
    """Wrapper around :func:`foundation.terrain.kernels.roughness_length`."""
    return _terrain_kernels.roughness_length(nlcd_class, table, default)


def rolling_mean(x: NDArray[np.float64], window: int) -> NDArray[np.float64]:
    """Wrapper around :func:`foundation.temporal.rolling.rolling_mean`."""
    return _temporal_rolling.rolling_mean(x, window=window)


def rolling_max(x: NDArray[np.float64], window: int) -> NDArray[np.float64]:
    """Wrapper around :func:`foundation.temporal.rolling.rolling_max`."""
    return _temporal_rolling.rolling_max(x, window=window)


def rolling_sum(x: NDArray[np.float64], window: int) -> NDArray[np.float64]:
    """Wrapper around :func:`foundation.temporal.rolling.rolling_sum`."""
    return _temporal_rolling.rolling_sum(x, window=window)


def rolling_exceedance_count(
    x: NDArray[np.float64], window: int, threshold: float,
) -> NDArray[np.float64]:
    """Wrapper around :func:`foundation.temporal.rolling.rolling_exceedance_count`."""
    return _temporal_rolling.rolling_exceedance_count(
        x, window=window, threshold=threshold,
    )


def sag_exceedance_days(
    sag_increase_m: NDArray[np.float64], window: int, threshold_m: float,
) -> NDArray[np.float64]:
    """Trailing count of sag-exceedance days, accumulating partial windows.

    Wrapper around
    :func:`foundation.temporal.rolling.rolling_exceedance_count_partial`.

    The *partial* variant is required rather than preferred. A plain
    trailing count is NaN for its first ``window - 1`` samples, and because
    this count feeds the composite index through
    ``GeometryConfig.exceedance_window_days`` /
    ``HazardIndexConfig.c4_exceedance`` an undefined count reads as zero
    exceedances - so the index STEPS UP on the day the 30-day window first
    fills, an artifact of how much record precedes a day rather than of that
    day's weather. Measured at 0.095 of index before the fix, against
    ~0.001 for an ordinary day.
    """
    return _temporal_rolling.rolling_exceedance_count_partial(
        sag_increase_m, window, threshold_m,
    )


def chronic_sag_functional(
    favorability: NDArray[np.float64], kappa: float = 1.5,
) -> NDArray[np.float64]:
    """``D_sag(x,t) = cumsum(F^kappa)`` for ``tau <= t``.

    Thin wrapper around
    :func:`foundation.temporal.rolling.rolling_cumulative_exposure` with
    ``exponent=kappa``. Negatives are clipped to 0 so the fractional
    exponent stays real-valued.
    """
    arr = np.maximum(
        np.nan_to_num(np.asarray(favorability, dtype=np.float64), nan=0.0), 0.0,
    )
    return _temporal_rolling.rolling_cumulative_exposure(arr, exponent=kappa)


# ---------------------------------------------------------------------------
# Climatology - dict-keyed and panel forms
# ---------------------------------------------------------------------------


def monthly_climatology(
    values: NDArray[np.float64], months: NDArray[np.int32],
) -> dict[int, float]:
    """Wrapper around :func:`foundation.climatology.kernels.monthly_climatology_dict`."""
    return _climatology_kernels.monthly_climatology_dict(values, months)


def monthly_climatology_std(
    values: NDArray[np.float64], months: NDArray[np.int32], min_obs: int = 2,
) -> dict[int, float]:
    """Wrapper around the foundation kernel.

    See :func:`foundation.climatology.kernels.monthly_climatology_std_dict`.
    """
    return _climatology_kernels.monthly_climatology_std_dict(
        values, months, min_obs=min_obs,
    )


def anomaly(
    values: NDArray[np.float64],
    months: NDArray[np.int32],
    clim_mean: dict[int, float],
) -> NDArray[np.float64]:
    """Wrapper around :func:`foundation.climatology.kernels.anomaly_from_dict`."""
    return _climatology_kernels.anomaly_from_dict(values, months, clim_mean)


def empirical_percentile_rank(
    values: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Wrapper around the foundation kernel.

    See :func:`foundation.climatology.kernels.empirical_percentile_rank_100`.
    """
    return _climatology_kernels.empirical_percentile_rank_100(values)


def monthly_climatology_panel(
    values: NDArray[np.float64], months: NDArray[np.int32],
) -> NDArray[np.float64]:
    """Wrapper around :func:`foundation.climatology.kernels.monthly_climatology_panel`."""
    return _climatology_kernels.monthly_climatology_panel(values, months)


def monthly_climatology_std_panel(
    values: NDArray[np.float64], months: NDArray[np.int32], min_obs: int = 2,
) -> NDArray[np.float64]:
    """Wrapper around the foundation kernel.

    See :func:`foundation.climatology.kernels.monthly_climatology_std_panel`.
    """
    return _climatology_kernels.monthly_climatology_std_panel(
        values, months, min_obs=min_obs,
    )


def monthly_climatology_series_panel(
    climatology: NDArray[np.float64], months: NDArray[np.int32],
) -> NDArray[np.float64]:
    """Wrapper around the foundation kernel.

    See :func:`foundation.climatology.kernels.monthly_climatology_series_panel`.
    """
    return _climatology_kernels.monthly_climatology_series_panel(
        climatology, months,
    )


def anomaly_panel(
    values: NDArray[np.float64],
    months: NDArray[np.int32],
    climatology: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Wrapper around :func:`foundation.climatology.kernels.anomaly_from_panel`."""
    return _climatology_kernels.anomaly_from_panel(values, months, climatology)


def normalized_anomaly_panel(
    anomaly_values: NDArray[np.float64],
    months: NDArray[np.int32],
    climatology_std: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Wrapper around the foundation kernel.

    See :func:`foundation.climatology.kernels.normalized_anomaly_from_panel`.
    """
    return _climatology_kernels.normalized_anomaly_from_panel(
        anomaly_values, months, climatology_std,
    )


def empirical_percentile_rank_panel(
    values: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Wrapper around the foundation kernel.

    See :func:`foundation.climatology.kernels.empirical_percentile_rank_100_panel`.
    """
    return _climatology_kernels.empirical_percentile_rank_100_panel(values)
