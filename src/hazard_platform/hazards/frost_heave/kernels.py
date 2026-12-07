"""Pure-numpy kernels for the Frost Heave Support hazard model.

Frost Heave is a Phase-E greenfield hazard: it consumes foundation
canonicals from the start and never reimplements shared physics. The
surface-temperature proxy, the freeze/thaw energetics, the soil frost
susceptibility and frozen-state supports, the soil-water balance, the
shallow-groundwater recursion, the terrain wetness index and every
rolling primitive come from ``foundation.*``.

What stays here is the ice-lens physics, which no other hazard needs.

The model is organised around the frost-heave triad: heave requires a
**frost-susceptible soil**, a **freezing front moving through it**, and
**water supplied to that front** - all three at once. Any one missing
and there is no heave, which is why the composite is multiplicative
rather than a weighted sum.

The non-obvious part, and the reason this is not just a cold-weather
threshold, is the rate dependence. Per Konrad & Morgenstern's
segregation-potential theory, heave is **maximised at moderate freezing
rates**, not the coldest ones. A fast-advancing front freezes pore water
where it sits and produces little heave; a slowly advancing front draws
water to itself by cryosuction and grows thick ice lenses. So
:func:`segregation_potential` *penalises* rapid frost penetration, and
the coldest day of the year is usually not the most damaging one.

For utility assets the damage arrives twice: as heave lifting pole
foundations and pad-mounted equipment, and then as **thaw weakening**,
when ice-rich soil thaws to a saturated, low-strength state and lets
those same foundations settle or lean. :func:`thaw_weakening_index`
scores the second, which is generally the more destructive.

Foundation delegations
----------------------

- ``mean_temperature`` / ``diurnal_range``
                                    -> ``foundation.energy_balance.kernels.*``
- ``surface_temperature_proxy``     -> ``foundation.energy_balance.kernels``
                                       ``.surface_temperature_proxy``
- ``net_radiation_proxy`` / ``solar_warming_support``
  / ``wind_cooling_support`` / ``wetness_cooling_support``
                                    -> ``foundation.energy_balance.kernels.*``
- ``thaw_support`` / ``warming_rate``
                                    -> ``foundation.energy_balance.kernels.*``
- ``freeze_thaw_transition_support``
                                    -> ``foundation.energy_balance.kernels``
                                       ``.freeze_thaw_transition_support``
- ``frost_susceptibility`` / ``frozen_state_support``
                                    -> ``foundation.soil_state.kernels.*``
- ``drainage_limitation``           - consumed as *support*, i.e. the
  ``foundation.soil_drainage_limitation`` engine output, rather than
  recomputed per hazard
- ``moisture_cycle_amplitude``      -> ``foundation.soil_state.kernels.moisture_cycle_amplitude``
- ``storage_capacity`` / ``soil_saturation`` / ``actual_infiltration``
  / ``drainage_above_field_capacity`` / ``actual_evapotranspiration``
  / ``update_soil_storage``         -> ``foundation.hydrology.kernels.*``
- ``shallow_groundwater_proxy``     -> ``foundation.hydrology.kernels``
                                       ``.shallow_groundwater_proxy``
- ``reference_et_hargreaves``       -> ``foundation.energy_balance.kernels``
                                       ``.reference_et_hargreaves``
- ``topographic_wetness_index``     -> ``foundation.terrain.kernels.topographic_wetness_index``
- ``liquid_fraction`` / ``wet_bulb_proxy_stull``
                                    -> ``foundation.phase.kernels.*``
- ``rolling_sum`` / ``rolling_mean`` / ``rolling_max``
  / ``rolling_exceedance_count``    -> ``foundation.temporal.rolling.*``
- ``chronic_frost_heave_functional``
                                    -> ``foundation.temporal.rolling``
                                       ``.rolling_cumulative_exposure``
- monthly climatology / anomaly / percentile
                                    -> ``foundation.climatology.kernels.*``

Frost-heave-specific physics kept local: freezing / thawing degree-days,
the frost-depth front with thaw retreat, the capillary water supply to
the front, the segregation potential, the heave rate and its seasonal
accumulation, the thaw-weakening index, the favorability composite and
the final hazard index.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from hazard_platform.foundation.climatology import kernels as _climatology_kernels
from hazard_platform.foundation.energy_balance import kernels as _eb_kernels
from hazard_platform.foundation.hydrology import kernels as _hydro_kernels
from hazard_platform.foundation.numerics import kernels as _numerics_kernels
from hazard_platform.foundation.phase import kernels as _phase_kernels
from hazard_platform.foundation.soil_state import kernels as _soil_state_kernels
from hazard_platform.foundation.temporal import rolling as _temporal_rolling
from hazard_platform.foundation.terrain import kernels as _terrain_kernels

# ===========================================================================
# Section 1 - Validation
# ===========================================================================


def validate_range(
    x: NDArray[np.float64], lo: float, hi: float,
) -> NDArray[np.float64]:
    """Null out physically impossible values, leaving NaN as NaN."""
    arr = np.asarray(x, dtype=np.float64)
    return np.where((arr < lo) | (arr > hi), np.nan, arr)


def validate_precipitation(
    precip_mm: NDArray[np.float64], precip_max_mm: float,
) -> NDArray[np.float64]:
    """Clamp precipitation to ``[0, precip_max_mm]``; NaN becomes 0."""
    arr = np.nan_to_num(np.asarray(precip_mm, dtype=np.float64), nan=0.0)
    return np.clip(arr, 0.0, precip_max_mm)


# ===========================================================================
# Section 2 - Degree days and the freezing index
# ===========================================================================


def freezing_degree_days(
    t_surface_c: NDArray[np.float64], t_ref_c: float = 0.0,
) -> NDArray[np.float64]:
    """``FDD(t) = max(0, T_ref - T_surface(t))`` in degree-days.

    The standard driver of frost penetration. NaN temperatures contribute
    0, so a gap in the record neither freezes nor thaws the profile.
    """
    ts = np.nan_to_num(np.asarray(t_surface_c, dtype=np.float64), nan=t_ref_c)
    return np.maximum(t_ref_c - ts, 0.0)


def thawing_degree_days(
    t_surface_c: NDArray[np.float64], t_ref_c: float = 0.0,
) -> NDArray[np.float64]:
    """``TDD(t) = max(0, T_surface(t) - T_ref)`` in degree-days."""
    ts = np.nan_to_num(np.asarray(t_surface_c, dtype=np.float64), nan=t_ref_c)
    return np.maximum(ts - t_ref_c, 0.0)


def air_freezing_index(
    fdd: NDArray[np.float64], window: int,
) -> NDArray[np.float64]:
    """Trailing accumulation of freezing degree-days over ``window`` days.

    A windowed AFI rather than an open-ended one, so the index relaxes
    through a thaw instead of ratcheting up forever.

    **Partial windows accumulate** rather than returning NaN. This is
    deliberately not a plain
    :func:`foundation.temporal.rolling.rolling_sum`, which yields NaN for
    the first ``window - 1`` samples: with a 60-day window that would
    blind the model for its first two months, and on a single-winter
    record the cold days land in exactly that blind spot - the freezing
    index stays undefined, the equilibrium frost depth reads as zero, and
    no front ever forms. The freezing index at day 10 of a record is
    simply the sum of those ten days, which is what this returns.

    Implemented as a difference of cumulative sums along the time (last)
    axis, so it accepts panels and matches ``rolling_sum`` exactly once
    ``t >= window``.
    """
    if window < 1:
        raise ValueError("window must be a positive int")
    arr = np.nan_to_num(np.asarray(fdd, dtype=np.float64), nan=0.0)
    cumulative = np.cumsum(arr, axis=-1)
    if arr.shape[-1] <= window:
        return cumulative
    lagged = np.concatenate(
        [
            np.zeros((*arr.shape[:-1], window), dtype=np.float64),
            cumulative[..., :-window],
        ],
        axis=-1,
    )
    return cumulative - lagged


# ===========================================================================
# Section 3 - The freezing front
# ===========================================================================


def frost_depth_from_index(
    afi: NDArray[np.float64],
    *,
    coefficient_m_per_sqrt_dd: float,
    max_depth_m: float,
) -> NDArray[np.float64]:
    """Equilibrium frost depth from the freezing index, in metres.

    ``z_f = C * sqrt(AFI)``, capped at ``max_depth_m``. This is the
    Stefan / modified-Berggren square-root form: penetration slows as the
    frozen layer thickens and insulates what is below it. ``C`` lumps
    thermal conductivity, latent heat and water content into one
    calibration constant.

    NaN AFI (insufficient history for the window) yields NaN depth.
    """
    if coefficient_m_per_sqrt_dd <= 0:
        raise ValueError("coefficient_m_per_sqrt_dd must be positive")
    if max_depth_m <= 0:
        raise ValueError("max_depth_m must be positive")
    arr = np.asarray(afi, dtype=np.float64)
    depth = coefficient_m_per_sqrt_dd * np.sqrt(np.maximum(arr, 0.0))
    return np.minimum(depth, max_depth_m)


def frost_depth_step(
    depth_prev_m: NDArray[np.float64],
    *,
    equilibrium_depth_m: NDArray[np.float64],
    freezing_degree_days: NDArray[np.float64],
    thawing_degree_days: NDArray[np.float64],
    advance_fraction: float,
    thaw_retreat_m_per_dd: float,
    max_depth_m: float,
) -> NDArray[np.float64]:
    """Advance or retreat the freezing front by one day, in metres.

    ``z(t) = clip(z(t-1) + a*(z_eq - z(t-1))^+ * [FDD>0] - r*TDD(t), 0, z_max)``

    The front approaches its equilibrium depth at ``advance_fraction``
    per day, but **only on days that are actually freezing**, and retreats
    from the surface in proportion to thawing degree-days.

    The ``FDD > 0`` gate matters more than it looks. The equilibrium
    depth comes from a trailing freezing index and from snow damping,
    both of which can jump upward on a warm day - when a spring snowpack
    melts off, the damping disappears and the target depth leaps. Without
    the gate the front would chase that target *downward into thawing
    ground*, reporting its deepest frost of the year during the spring
    melt.

    The retreat term is what makes this a seasonal cycle rather than a
    ratchet. Without it the front would only ever deepen, the profile
    would stay frozen through the summer, and every downstream quantity
    that depends on being frozen - segregation potential, thaw weakening -
    would stay pinned at its winter value for the rest of the record.
    """
    if not 0.0 < advance_fraction <= 1.0:
        raise ValueError("advance_fraction must be in (0, 1]")
    if thaw_retreat_m_per_dd < 0:
        raise ValueError("thaw_retreat_m_per_dd must be non-negative")
    prev = np.asarray(depth_prev_m, dtype=np.float64)
    target = np.nan_to_num(
        np.asarray(equilibrium_depth_m, dtype=np.float64), nan=0.0,
    )
    fdd = np.asarray(freezing_degree_days, dtype=np.float64)
    tdd = np.asarray(thawing_degree_days, dtype=np.float64)
    freezing = (fdd > 0.0).astype(np.float64)
    advance = advance_fraction * np.maximum(target - prev, 0.0) * freezing
    retreat = thaw_retreat_m_per_dd * tdd
    return np.clip(prev + advance - retreat, 0.0, max_depth_m)


def frost_penetration_rate(
    depth_m: NDArray[np.float64], depth_prev_m: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Downward advance of the front in mm/day; retreat clamps to 0.

    Only advance matters for ice-lens growth, so a retreating front
    reports zero rate rather than a negative one.
    """
    d = np.asarray(depth_m, dtype=np.float64)
    p = np.asarray(depth_prev_m, dtype=np.float64)
    return np.maximum(d - p, 0.0) * 1000.0


def thermal_gradient(
    t_surface_c: NDArray[np.float64],
    depth_m: NDArray[np.float64],
    *,
    base_temp_c: float,
    min_depth_m: float,
) -> NDArray[np.float64]:
    """Temperature gradient across the frozen layer, in deg C per metre.

    ``grad = (T_base - T_surface) / max(z_f, z_min)``, clamped at zero:
    a warmer surface than the soil base drives no downward freezing. The
    ``min_depth_m`` floor keeps a just-forming front from producing an
    unbounded gradient.
    """
    if min_depth_m <= 0:
        raise ValueError("min_depth_m must be positive")
    ts = np.nan_to_num(np.asarray(t_surface_c, dtype=np.float64), nan=base_temp_c)
    z = np.maximum(np.asarray(depth_m, dtype=np.float64), min_depth_m)
    return np.maximum((base_temp_c - ts) / z, 0.0)


# ===========================================================================
# Section 4 - Water supply to the front
# ===========================================================================


def capillary_water_supply(
    saturation: NDArray[np.float64],
    groundwater_proxy: NDArray[np.float64],
    frost_depth_m: NDArray[np.float64],
    *,
    capillary_rise_m: float,
    saturation_weight: float,
    groundwater_weight: float,
) -> NDArray[np.float64]:
    """Water available to the freezing front, in ``[0, 1]``.

    Two sources, combined as a weighted sum and capped:

    - pore water already in the freezing zone (``saturation``), and
    - water drawn up from the water table, which only reaches the front
      if the front is within ``capillary_rise_m`` of it. That reach term
      decays linearly with how far the front has outrun the capillary
      fringe.

    An unsaturated soil with a deep water table starves the front however
    cold it gets, which is why frost-susceptible *and* wet is the
    dangerous combination rather than frost-susceptible alone.
    """
    if capillary_rise_m <= 0:
        raise ValueError("capillary_rise_m must be positive")
    sat = np.clip(np.asarray(saturation, dtype=np.float64), 0.0, 1.0)
    gw = np.clip(np.asarray(groundwater_proxy, dtype=np.float64), 0.0, 1.0)
    z = np.maximum(np.asarray(frost_depth_m, dtype=np.float64), 0.0)
    # gw is 1 at the surface and 0 deep, so (1 - gw) reads as depth.
    distance_m = np.maximum((1.0 - gw) * capillary_rise_m * 2.0 - z, 0.0)
    reach = np.clip(1.0 - distance_m / capillary_rise_m, 0.0, 1.0)
    return np.clip(
        saturation_weight * sat + groundwater_weight * gw * reach, 0.0, 1.0,
    )


# ===========================================================================
# Section 5 - Segregation potential and heave
# ===========================================================================


def segregation_potential(
    frost_susceptibility: NDArray[np.float64],
    water_supply: NDArray[np.float64],
    penetration_rate_mm_day: NDArray[np.float64],
    *,
    optimal_rate_mm_day: float,
    rate_sigma_mm_day: float,
) -> NDArray[np.float64]:
    """Segregation potential in ``[0, 1]`` - the ice-lensing rate factor.

    ``SP = FS * W * exp(-(rate - rate_opt)^2 / (2*sigma^2))``

    The Gaussian rate term is the whole point, and it is why this model
    is not a cold threshold. Following Konrad & Morgenstern, ice lenses
    grow fastest at a **moderate** rate of frost penetration:

    - Too slow, and the front barely advances - little new soil freezes.
    - Too fast, and pore water freezes in place. There is no time for
      cryosuction to draw water to the lens, so the soil freezes hard but
      does not heave.

    A frozen-solid arctic profile therefore heaves less than a soil that
    freezes gently and steadily with water beneath it, and the most
    damaging day of a winter is rarely its coldest.
    """
    if rate_sigma_mm_day <= 0:
        raise ValueError("rate_sigma_mm_day must be positive")
    fs = np.clip(np.asarray(frost_susceptibility, dtype=np.float64), 0.0, 1.0)
    w = np.clip(np.asarray(water_supply, dtype=np.float64), 0.0, 1.0)
    rate = np.maximum(np.asarray(penetration_rate_mm_day, dtype=np.float64), 0.0)
    rate_term = np.exp(
        -((rate - optimal_rate_mm_day) ** 2) / (2.0 * rate_sigma_mm_day ** 2),
    )
    return np.clip(fs * w * rate_term, 0.0, 1.0)


def heave_rate(
    segregation_potential: NDArray[np.float64],
    thermal_gradient_c_per_m: NDArray[np.float64],
    frozen_state: NDArray[np.float64],
    *,
    scale_mm_per_day: float,
    gradient_ref_c_per_m: float,
) -> NDArray[np.float64]:
    """Daily heave in mm/day.

    ``dh/dt = scale * SP * (grad / grad_ref) * FZ``

    The segregation-potential form: heave rate is the product of the
    soil's lensing capacity and the thermal gradient driving water to the
    lens. The foundation frozen-state support gates it, so a soil that is
    not actually frozen contributes nothing regardless of its texture.
    """
    if scale_mm_per_day <= 0:
        raise ValueError("scale_mm_per_day must be positive")
    if gradient_ref_c_per_m <= 0:
        raise ValueError("gradient_ref_c_per_m must be positive")
    sp = np.clip(np.asarray(segregation_potential, dtype=np.float64), 0.0, 1.0)
    grad = np.maximum(
        np.asarray(thermal_gradient_c_per_m, dtype=np.float64), 0.0,
    )
    fz = np.clip(np.asarray(frozen_state, dtype=np.float64), 0.0, 1.0)
    return scale_mm_per_day * sp * (grad / gradient_ref_c_per_m) * fz


def cumulative_heave_step(
    heave_prev_mm: NDArray[np.float64],
    *,
    heave_rate_mm_day: NDArray[np.float64],
    thawing_degree_days: NDArray[np.float64],
    relaxation_mm_per_dd: float,
    max_heave_mm: float,
) -> NDArray[np.float64]:
    """Accumulate heave for one day, in mm, with thaw relaxation.

    ``h(t) = clip(h(t-1) + dh/dt - relax*TDD(t), 0, h_max)``

    The relaxation term settles accumulated heave back down as the ice
    lenses melt. Without it the column would record every millimetre ever
    heaved as still standing, so a cell would read as permanently heaved
    from its first winter onward and the seasonal signal - which is the
    signal - would vanish under the accumulated offset.
    """
    if relaxation_mm_per_dd < 0:
        raise ValueError("relaxation_mm_per_dd must be non-negative")
    if max_heave_mm <= 0:
        raise ValueError("max_heave_mm must be positive")
    prev = np.asarray(heave_prev_mm, dtype=np.float64)
    rate = np.nan_to_num(
        np.asarray(heave_rate_mm_day, dtype=np.float64), nan=0.0,
    )
    tdd = np.asarray(thawing_degree_days, dtype=np.float64)
    return np.clip(
        prev + rate - relaxation_mm_per_dd * tdd, 0.0, max_heave_mm,
    )


# ===========================================================================
# Section 6 - Thaw weakening
# ===========================================================================


def ice_richness(
    cumulative_heave_mm: NDArray[np.float64], *, reference_mm: float,
) -> NDArray[np.float64]:
    """Accumulated ice content as a unit index.

    ``IR = clip(h / h_ref, 0, 1)``. Stands in for how much segregated ice
    the profile is holding, which is what will turn into excess water on
    thaw.
    """
    if reference_mm <= 0:
        raise ValueError("reference_mm must be positive")
    h = np.maximum(np.asarray(cumulative_heave_mm, dtype=np.float64), 0.0)
    return np.clip(h / reference_mm, 0.0, 1.0)


def thaw_weakening_index(
    thaw_support: NDArray[np.float64],
    ice_richness: NDArray[np.float64],
    saturation: NDArray[np.float64],
    drainage_limitation: NDArray[np.float64],
    *,
    ice_exponent: float,
    w_saturation: float,
    w_drainage: float,
) -> NDArray[np.float64]:
    """Spring thaw-weakening index in ``[0, 1]``.

    ``TW = thaw * IR^p * (w_s*Sat + w_d*DL) / (w_s + w_d)``

    Multiplicative in **both** the thaw energetics and the ice richness,
    because thaw weakening needs all three of: something thawing, ice
    actually present to melt, and drainage poor enough that the meltwater
    cannot escape. Melting segregated ice releases more water than the
    pores held before freezing; if it cannot drain, the soil loses
    bearing capacity - the mechanism behind settling pole foundations and
    spring load restrictions on roads.

    The ice gate is what separates this from "wet soil in summer". A warm
    July day over a saturated, poorly drained profile scores near zero
    here, as it should: there is no segregated ice to melt. Making ice
    richness merely one additive term among three would leave a
    substantial summer signal on exactly those cells, which is the wrong
    answer for a frost hazard.

    ``ice_exponent`` sets how sharply the gate closes; ``p > 1`` demands
    a genuinely ice-rich profile before the index responds.

    This is usually the more damaging half of the frost cycle, so it
    enters the hazard index with its own weight rather than being folded
    into the heave term.
    """
    if ice_exponent <= 0:
        raise ValueError("ice_exponent must be positive")
    total = w_saturation + w_drainage
    if total <= 0:
        raise ValueError("thaw-weakening weights must sum to a positive value")
    thaw = np.clip(np.asarray(thaw_support, dtype=np.float64), 0.0, 1.0)
    ir = np.clip(np.asarray(ice_richness, dtype=np.float64), 0.0, 1.0)
    sat = np.clip(np.asarray(saturation, dtype=np.float64), 0.0, 1.0)
    dl = np.clip(np.asarray(drainage_limitation, dtype=np.float64), 0.0, 1.0)
    impedance = (w_saturation * sat + w_drainage * dl) / total
    return np.clip(thaw * ir ** ice_exponent * impedance, 0.0, 1.0)


def cyclic_loosening_index(
    freeze_thaw_cycles: NDArray[np.float64],
    susceptibility: NDArray[np.float64],
    *,
    window_days: int,
) -> NDArray[np.float64]:
    """Freeze-thaw cycling damage as a unit index, GATED on the soil.

    ``CL = clip(cycles / window, 0, 1) * susceptibility``

    Repeated cycling loosens soil independently of how far any single
    cycle heaved, which is why the cycle count earns a weight of its own
    rather than being folded into the heave term. But the count is a
    property of the AIR, not of the ground: it comes from
    :func:`freeze_thaw_transition_support`, which reads surface
    temperature and nothing else. Ungated it therefore asserts a frost
    hazard on frost-immune ground.

    MEASURED, on the conformance fixture: a clean sand and a lensing silt
    under the SAME weather both scored ``1.25`` cycles per 30 days - a
    ratio of exactly 1.00, which in this repository is the signature of
    comparing something with itself. The term then supplied **80 % of the
    sand regime's whole index**, and because it entered both sides of
    every ratio equally it compressed the model's central susceptibility
    claim from 34.2x to 7.5x against a physical 29.1x. The weight was not
    too large; the quantity was not a soil quantity.

    ``susceptibility`` is :func:`frost_susceptibility` - the already
    declared silt/clay weighting in ``[0, 1]`` - so the gate is the same
    statement the heave arm makes about which soils can lens at all, and
    it is STATIC per cell, which leaves the term's time variation as the
    cycle count itself. The ice gate on
    :func:`thaw_weakening_index` is the same pattern.

    The raw ``freeze_thaw_cycles_30d`` column is unchanged and still
    emitted: as a weather diagnostic the ungated count is the honest
    number, and it is only as an index TERM that it needs the gate.
    """
    if window_days <= 0:
        raise ValueError("window_days must be positive")
    cycles = np.maximum(np.asarray(freeze_thaw_cycles, dtype=np.float64), 0.0)
    gate = np.clip(np.asarray(susceptibility, dtype=np.float64), 0.0, 1.0)
    return np.clip(cycles / float(window_days), 0.0, 1.0) * gate


# ===========================================================================
# Section 7 - Composite and index
# ===========================================================================


def frost_heave_favorability(
    segregation_potential: NDArray[np.float64],
    frozen_state: NDArray[np.float64],
    thermal_gradient_norm: NDArray[np.float64],
    *,
    gradient_weight: float,
) -> NDArray[np.float64]:
    """Daily frost-heave favorability in ``[0, 1]``.

    ``F = SP * FZ * (1 - gw + gw * grad_norm)``

    Multiplicative in the triad terms: no susceptibility, no water, or no
    frozen state each independently zero the result, which is the
    physical statement that heave needs all three at once. The gradient
    enters as a modulator rather than a third factor so that a shallow
    but active front is not erased.
    """
    if not 0.0 <= gradient_weight <= 1.0:
        raise ValueError("gradient_weight must be in [0, 1]")
    sp = np.clip(np.asarray(segregation_potential, dtype=np.float64), 0.0, 1.0)
    fz = np.clip(np.asarray(frozen_state, dtype=np.float64), 0.0, 1.0)
    gn = np.clip(np.asarray(thermal_gradient_norm, dtype=np.float64), 0.0, 1.0)
    return np.clip(
        sp * fz * (1.0 - gradient_weight + gradient_weight * gn), 0.0, 1.0,
    )


def frost_heave_index(
    heave_norm: NDArray[np.float64],
    favorability: NDArray[np.float64],
    thaw_weakening: NDArray[np.float64],
    cycle_norm: NDArray[np.float64],
    chronic_norm: NDArray[np.float64],
    anomaly_norm: NDArray[np.float64],
    *,
    c1: float,
    c2: float,
    c3: float,
    c4: float,
    c5: float,
    c6: float,
) -> NDArray[np.float64]:
    """Composite frost-heave hazard index in ``[0, 1]``.

    Weighted mean of the normalised drivers. The heave magnitude and the
    thaw-weakening term both carry substantial weight because they are
    distinct failure modes on the same asset, and the freeze-thaw cycle
    count enters separately because repeated cycling loosens soil
    independently of how far any single cycle heaved.

    ``cycle_norm`` must be the GATED :func:`cyclic_loosening_index`, not
    the raw count: ungated it reads identically on a frost-immune sand
    and a lensing silt, and measured it then supplied 80 % of the sand
    regime's index. See that function.

    NO LOGISTIC SQUASH. ``z`` is a weighted mean of quantities already
    clipped to ``[0, 1]`` divided by the weight total, so it is in
    ``[0, 1]`` by construction and a sigmoid has nothing left to bound.
    It also cost the index its zero: ``sigmoid((0 - 0.42) / 0.18)`` is
    0.0884, so a regime with EVERY term exactly zero still read 0.0884
    and an infinite conformance ratio collapsed to 1.32. Removed in
    eec7f5b; the ``scale`` and ``center`` parameters went with it, having
    stayed in this signature unused and so tunable to no effect.
    """
    total = c1 + c2 + c3 + c4 + c5 + c6
    if total <= 0:
        raise ValueError("hazard-index weights must sum to a positive value")

    def _u(x: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.clip(
            np.nan_to_num(np.asarray(x, dtype=np.float64), nan=0.0), 0.0, 1.0,
        )

    z = (
        c1 * _u(heave_norm)
        + c2 * _u(favorability)
        + c3 * _u(thaw_weakening)
        + c4 * _u(cycle_norm)
        + c5 * _u(chronic_norm)
        + c6 * _u(anomaly_norm)
    ) / total
    return np.clip(z, 0.0, 1.0)


def sigmoid(z: NDArray[np.float64]) -> NDArray[np.float64]:
    """Logistic sigmoid, two-branch form clipped to +-700.

    Wrapper around :func:`foundation.numerics.kernels.logistic_stable`. This
    hazard shipped with the stable form, which is NOT bitwise equal to the
    plain ``logistic`` ten other hazards use.
    """
    return _numerics_kernels.logistic_stable(z)


def min_max_normalize(
    x: NDArray[np.float64], axis: int | None = None,
) -> NDArray[np.float64]:
    """Min-max normalize, over the whole array or along one axis.

    Wrapper around :func:`foundation.numerics.kernels.min_max_normalize`;
    ``axis=-1`` is the per-series form a ``(n_cells, n_days)`` panel needs.
    """
    return _numerics_kernels.min_max_normalize(x, axis=axis)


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


def solar_warming_support(
    solar_exposure: NDArray[np.float64], sw_in_w_m2: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Wrapper around :func:`foundation.energy_balance.kernels.solar_warming_support`."""
    return _eb_kernels.solar_warming_support(solar_exposure, sw_in_w_m2)


def wind_cooling_support(
    wind_mps: NDArray[np.float64], z0_m: NDArray[np.float64], *, scale_mps: float,
) -> NDArray[np.float64]:
    """Wrapper around :func:`foundation.energy_balance.kernels.wind_cooling_support`."""
    return _eb_kernels.wind_cooling_support(wind_mps, z0_m, scale_mps=scale_mps)


def wetness_cooling_support(
    saturation: NDArray[np.float64], time_of_wetness: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Wrapper around :func:`foundation.energy_balance.kernels.wetness_cooling_support`."""
    return _eb_kernels.wetness_cooling_support(saturation, time_of_wetness)


def surface_temperature_proxy(
    t_mean_c: NDArray[np.float64],
    *,
    radiation_norm: NDArray[np.float64],
    solar_exposure: NDArray[np.float64],
    wind_cooling: NDArray[np.float64],
    wetness_cooling: NDArray[np.float64],
    land_cover_modifier: NDArray[np.float64],
    b1: float,
    b2: float,
    b3: float,
    b4: float,
    b5: float,
) -> NDArray[np.float64]:
    """Wrapper around the foundation kernel.

    See :func:`foundation.energy_balance.kernels.surface_temperature_proxy`.
    """
    return _eb_kernels.surface_temperature_proxy(
        t_mean_c,
        radiation_norm=radiation_norm,
        solar_exposure=solar_exposure,
        wind_cooling=wind_cooling,
        wetness_cooling=wetness_cooling,
        land_cover_modifier=land_cover_modifier,
        b1=b1, b2=b2, b3=b3, b4=b4, b5=b5,
    )


def warming_rate(t_surface_c: NDArray[np.float64]) -> NDArray[np.float64]:
    """Wrapper around :func:`foundation.energy_balance.kernels.warming_rate`."""
    return _eb_kernels.warming_rate(t_surface_c)


def thaw_support(
    t_surface_c: NDArray[np.float64],
    *,
    radiation_norm: NDArray[np.float64],
    warming_rate_c_per_day: NDArray[np.float64],
    temp_scale_c: float,
    rad_weight: float,
    warming_weight: float,
) -> NDArray[np.float64]:
    """Wrapper around :func:`foundation.energy_balance.kernels.thaw_support`."""
    return _eb_kernels.thaw_support(
        t_surface_c,
        radiation_norm=radiation_norm,
        warming_rate_c_per_day=warming_rate_c_per_day,
        temp_scale_c=temp_scale_c,
        rad_weight=rad_weight,
        warming_weight=warming_weight,
    )


def freeze_thaw_transition_support(
    t_surface_c: NDArray[np.float64], *, sigma_c: float,
) -> NDArray[np.float64]:
    """Wrapper around the foundation kernel.

    See :func:`foundation.energy_balance.kernels.freeze_thaw_transition_support`.
    """
    return _eb_kernels.freeze_thaw_transition_support(t_surface_c, sigma_c=sigma_c)


def reference_et_hargreaves(
    *,
    t_mean_c: NDArray[np.float64],
    t_min_c: NDArray[np.float64],
    t_max_c: NDArray[np.float64],
    extraterrestrial_radiation_mj_m2_day: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Wrapper around :func:`foundation.energy_balance.kernels.reference_et_hargreaves`."""
    return _eb_kernels.reference_et_hargreaves(
        t_mean_c=t_mean_c,
        t_min_c=t_min_c,
        t_max_c=t_max_c,
        extraterrestrial_radiation_mj_m2_day=extraterrestrial_radiation_mj_m2_day,
    )


def frost_susceptibility(
    *,
    silt_fraction: NDArray[np.float64],
    clay_fraction: NDArray[np.float64],
    silt_weight: float,
    clay_weight: float,
) -> NDArray[np.float64]:
    """Wrapper around :func:`foundation.soil_state.kernels.frost_susceptibility`."""
    return _soil_state_kernels.frost_susceptibility(
        silt_fraction=silt_fraction,
        clay_fraction=clay_fraction,
        silt_weight=silt_weight,
        clay_weight=clay_weight,
    )


def frozen_state_support(
    *,
    soil_temp_c: NDArray[np.float64],
    saturation: NDArray[np.float64],
    temp_slope: float,
) -> NDArray[np.float64]:
    """Wrapper around :func:`foundation.soil_state.kernels.frozen_state_support`."""
    return _soil_state_kernels.frozen_state_support(
        soil_temp_c=soil_temp_c, saturation=saturation, temp_slope=temp_slope,
    )


def moisture_cycle_amplitude(
    saturation: NDArray[np.float64], *, window: int,
) -> NDArray[np.float64]:
    """Wrapper around ``soil_state.kernels.moisture_cycle_amplitude_partial``.

    The *partial* variant: the plain form is NaN for its first ``window - 1``
    samples and the composite reads that as zero amplitude.
    """
    return _soil_state_kernels.moisture_cycle_amplitude_partial(saturation, window=window)


def storage_capacity(awc_mm: NDArray[np.float64]) -> NDArray[np.float64]:
    """Wrapper around :func:`foundation.hydrology.kernels.storage_capacity`."""
    return _hydro_kernels.storage_capacity(awc_mm)


def soil_saturation(
    storage_mm: NDArray[np.float64], capacity_mm: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Wrapper around :func:`foundation.hydrology.kernels.soil_saturation`."""
    return _hydro_kernels.soil_saturation(storage_mm, capacity_mm)


def actual_infiltration(
    *,
    p_eff_mm: NDArray[np.float64],
    i_cap_mm: NDArray[np.float64],
    capacity_remaining_mm: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Wrapper around :func:`foundation.hydrology.kernels.actual_infiltration`."""
    return _hydro_kernels.actual_infiltration(
        p_eff_mm=p_eff_mm,
        i_cap_mm=i_cap_mm,
        capacity_remaining_mm=capacity_remaining_mm,
    )


def drainage_above_field_capacity(
    storage_mm: NDArray[np.float64],
    *,
    field_capacity_mm: NDArray[np.float64],
    k_drain: float,
) -> NDArray[np.float64]:
    """Wrapper around the foundation kernel.

    See :func:`foundation.hydrology.kernels.drainage_above_field_capacity`.
    """
    return _hydro_kernels.drainage_above_field_capacity(
        storage_mm, field_capacity_mm=field_capacity_mm, k_drain=k_drain,
    )


def actual_evapotranspiration(
    et0_mm: NDArray[np.float64], saturation: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Wrapper around :func:`foundation.hydrology.kernels.actual_evapotranspiration`."""
    return _hydro_kernels.actual_evapotranspiration(et0_mm, saturation)


def update_soil_storage(
    storage_prev_mm: NDArray[np.float64],
    *,
    infiltration_mm: NDArray[np.float64],
    eta_mm: NDArray[np.float64],
    drain_mm: NDArray[np.float64],
    lateral_net_mm: NDArray[np.float64],
    capacity_mm: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Wrapper around :func:`foundation.hydrology.kernels.update_soil_storage`."""
    return _hydro_kernels.update_soil_storage(
        storage_prev_mm,
        infiltration_mm=infiltration_mm,
        eta_mm=eta_mm,
        drain_mm=drain_mm,
        lateral_net_mm=lateral_net_mm,
        capacity_mm=capacity_mm,
    )


def shallow_groundwater_proxy(
    gw_prev: NDArray[np.float64],
    *,
    saturation: NDArray[np.float64],
    drainage_mm: NDArray[np.float64],
    twi: NDArray[np.float64],
    alpha: float,
) -> NDArray[np.float64]:
    """Wrapper around :func:`foundation.hydrology.kernels.shallow_groundwater_proxy`."""
    return _hydro_kernels.shallow_groundwater_proxy(
        gw_prev, saturation=saturation, drainage_mm=drainage_mm, twi=twi,
        alpha=alpha,
    )


def topographic_wetness_index(
    flow_accumulation: NDArray[np.float64],
    slope_deg: NDArray[np.float64],
    epsilon: float,
) -> NDArray[np.float64]:
    """Wrapper around :func:`foundation.terrain.kernels.topographic_wetness_index`."""
    return _terrain_kernels.topographic_wetness_index(
        flow_accumulation, slope_deg, epsilon,
    )


def wet_bulb_proxy_stull(
    t_air_c: NDArray[np.float64], rh_pct: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Wrapper around :func:`foundation.phase.kernels.wet_bulb_proxy_stull`."""
    return _phase_kernels.wet_bulb_proxy_stull(t_air_c, rh_pct)


def liquid_fraction(
    t_wetbulb_c: NDArray[np.float64], *, t_phase_c: float, slope: float,
) -> NDArray[np.float64]:
    """Wrapper around :func:`foundation.phase.kernels.liquid_fraction`."""
    return _phase_kernels.liquid_fraction(
        t_wetbulb_c, t_phase_c=t_phase_c, slope=slope,
    )


def rolling_sum(
    x: NDArray[np.float64], window: int,
) -> NDArray[np.float64]:
    """Wrapper around :func:`foundation.temporal.rolling.rolling_sum`."""
    return _temporal_rolling.rolling_sum(x, window=window)


def rolling_mean(
    x: NDArray[np.float64], window: int,
) -> NDArray[np.float64]:
    """Wrapper around :func:`foundation.temporal.rolling.rolling_mean`."""
    return _temporal_rolling.rolling_mean(x, window=window)


def rolling_max(
    x: NDArray[np.float64], window: int,
) -> NDArray[np.float64]:
    """Wrapper around :func:`foundation.temporal.rolling.rolling_max`."""
    return _temporal_rolling.rolling_max(x, window=window)


def rolling_exceedance_count(
    x: NDArray[np.float64], window: int, threshold: float,
) -> NDArray[np.float64]:
    """Wrapper around :func:`foundation.temporal.rolling.rolling_exceedance_count`."""
    return _temporal_rolling.rolling_exceedance_count(
        x, window=window, threshold=threshold,
    )


def rolling_mean_partial(
    x: NDArray[np.float64], window: int,
) -> NDArray[np.float64]:
    """Wrapper around :func:`foundation.temporal.rolling.rolling_mean_partial`."""
    return _temporal_rolling.rolling_mean_partial(x, window=window)


def rolling_exceedance_count_partial(
    x: NDArray[np.float64], window: int, threshold: float,
) -> NDArray[np.float64]:
    """Wrapper around ``foundation.temporal.rolling``'s partial counter.

    The *partial* variant: NaN through spin-up reads as zero exceedances in
    the composite index and steps it when the window fills.
    """
    return _temporal_rolling.rolling_exceedance_count_partial(
        x, window=window, threshold=threshold,
    )


def chronic_frost_heave_functional(
    favorability: NDArray[np.float64], kappa: float = 1.5,
) -> NDArray[np.float64]:
    """``D_frost(x,t) = cumsum(F^kappa)`` for ``tau <= t``.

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
