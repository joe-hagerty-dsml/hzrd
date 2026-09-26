"""Pure-numpy kernels for the Wet-Dry Cycling hazard model.

Wet-Dry Cycling is a Phase-E greenfield hazard: it consumes foundation
canonicals from the start and never reimplements shared physics. The
soil-water balance, the surface wetness and drying proxies, the
shrink-swell susceptibility, the moisture-cycle amplitude and every
rolling primitive come from ``foundation.*``.

What stays here is the cyclic-fatigue accounting, which no other hazard
needs.

How this differs from the hazards it sounds like
------------------------------------------------

Three models in this platform touch moisture cycling, and they are not
the same thing:

- **Corrosion** counts transitions of a *binary surface* wetness flag,
  because what drives atmospheric electrochemistry is how often the
  electrolyte film forms and breaks.
- **Drought** scores *sustained, one-directional* drying - cumulative
  water deficit and the shrink-swell exposure of a soil while it is dry.
- **Wet-Dry Cycling** - this model - scores the **cyclic fatigue of the
  swing itself**: how far the soil moves between wet and dry, how often,
  and what that repeated strain does to what is buried in it.

The distinguishing physics
--------------------------

**Damage scales with cycle amplitude, not cycle count.** A swing from
30% to 90% saturation does far more work on a clay soil than one from
70% to 80%, yet a binary-threshold counter scores them identically -
one cycle each. This is a fatigue problem, so the accounting follows the
fatigue analogue: extract turning points from the saturation series with
a deadband (:func:`turning_point_step`), take the *range* of each
half-cycle, and accumulate damage as ``(strain / strain_ref) ** m``
(:func:`cycle_damage_increment`). With ``m > 1`` a handful of large
swings dominate thousands of small ones, which is the observed behaviour
of expansive-soil foundation damage and is exactly what a cycle count
cannot express.

**Desiccation cracking is a ratchet with positive feedback.** Deep
drying opens cracks; cracks then admit water faster on the next wetting
front, which makes the *next* swing larger still
(:func:`crack_enhanced_infiltration`). So crack depth accumulates,
amplifies subsequent cycles, and closes only slowly as the soil swells
shut. A model without the feedback under-predicts exactly the cells that
fail - the ones that have already been cycling for years.

Foundation delegations
----------------------

- ``storage_capacity`` / ``soil_saturation`` / ``actual_infiltration``
  / ``drainage_above_field_capacity`` / ``actual_evapotranspiration``
  / ``update_soil_storage`` / ``effective_precipitation``
                                    -> ``foundation.hydrology.kernels.*``
- ``wetness_indicator`` / ``time_of_wetness``
                                    -> ``foundation.moisture.kernels.*``
- ``wet_dry_cycle_count``           -> ``foundation.moisture.kernels``
                                       ``.wet_dry_cycle_count``
  (kept for the *surface* material signal, and as the naive baseline the
  amplitude accounting is compared against)
- ``drying_rate_proxy`` / ``surface_retention``
                                    -> ``foundation.moisture.kernels.*``
- ``shrink_swell_susceptibility``   -> ``foundation.soil_state.kernels``
                                       ``.shrink_swell_susceptibility``
- ``moisture_cycle_amplitude``      -> ``foundation.soil_state.kernels``
                                       ``.moisture_cycle_amplitude``
- ``mean_temperature`` / ``reference_et_hargreaves``
                                    -> ``foundation.energy_balance.kernels.*``
- ``rolling_sum`` / ``rolling_mean`` / ``rolling_max``
  / ``rolling_exceedance_count``    -> ``foundation.temporal.rolling.*``
- ``chronic_wet_dry_functional``    -> ``foundation.temporal.rolling``
                                       ``.rolling_cumulative_exposure``
- monthly climatology / anomaly / percentile
                                    -> ``foundation.climatology.kernels.*``

Wet-dry-specific physics kept local: the deadband turning-point
extraction, the swell strain per half-cycle, the Miner-style
amplitude-weighted damage increment, the desiccation crack depth with
its infiltration feedback, the material-cycling term, the favorability
composite and the final hazard index.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from hazard_platform.foundation.climatology import kernels as _climatology_kernels
from hazard_platform.foundation.energy_balance import kernels as _eb_kernels
from hazard_platform.foundation.hydrology import kernels as _hydro_kernels
from hazard_platform.foundation.moisture import kernels as _moisture_kernels
from hazard_platform.foundation.soil_state import kernels as _soil_state_kernels
from hazard_platform.foundation.temporal import rolling as _temporal_rolling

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
# Section 2 - Amplitude-resolved cycle extraction
# ===========================================================================


def turning_point_step(
    value: NDArray[np.float64],
    *,
    last_turning_point: NDArray[np.float64],
    running_extreme: NDArray[np.float64],
    direction: NDArray[np.float64],
    deadband: float,
) -> dict[str, NDArray[np.float64]]:
    """Advance a deadband turning-point detector by one sample.

    This is the heart of the model. Rather than asking "did the soil
    cross a wetness threshold today", it tracks where the saturation
    series actually reverses, and reports the **range** of each completed
    half-cycle. That range is what the damage accounting needs: a 30% to
    90% swing and a 70% to 80% swing are one cycle each to a threshold
    counter, but they are not remotely the same load.

    The ``deadband`` is what makes this usable on noisy daily data. A
    reversal only counts once the series has retraced by more than the
    deadband, so day-to-day jitter does not manufacture thousands of
    spurious micro-cycles. It is the same role the gate plays in
    rainflow counting.

    State carried between steps:

    - ``last_turning_point`` - the value at the previous confirmed
      reversal, i.e. the other end of the half-cycle now forming.
    - ``running_extreme`` - the most extreme value seen since then.
    - ``direction`` - ``+1`` rising, ``-1`` falling, ``0`` not yet known.

    Returns the updated state plus ``half_cycle_range``, which is the
    completed range on days where a reversal confirmed and ``0`` on every
    other day. Each element is elementwise over cells, so a whole panel
    advances together.
    """
    if deadband <= 0:
        raise ValueError("deadband must be positive")
    x = np.nan_to_num(np.asarray(value, dtype=np.float64), nan=0.0)
    tp = np.asarray(last_turning_point, dtype=np.float64)
    extreme = np.asarray(running_extreme, dtype=np.float64)
    direction = np.asarray(direction, dtype=np.float64)

    rising = direction > 0.0
    falling = direction < 0.0
    unknown = direction == 0.0

    # Extend the current run: a new high while rising, a new low while
    # falling. Crucially this does NOT apply while the direction is still
    # unknown - the extreme stays pinned at the seed so that the adoption
    # test below measures the *cumulative* move away from it. Extending
    # during the unknown phase would make the test a single-day increment,
    # which on gradually varying data never exceeds the deadband: the
    # detector would never adopt a direction, never confirm a reversal, and
    # report zero cycles however hard the series actually swung.
    extend_up = rising & (x > extreme)
    extend_down = falling & (x < extreme)

    # Confirm a reversal once the retrace from the running extreme exceeds
    # the deadband.
    reverse_from_peak = rising & ((extreme - x) > deadband)
    reverse_from_valley = falling & ((x - extreme) > deadband)
    reversed_now = reverse_from_peak | reverse_from_valley

    # A direction-less detector adopts one as soon as it has moved far
    # enough from its seed to tell, without emitting a half-cycle for it.
    adopt_up = unknown & ((x - extreme) > deadband)
    adopt_down = unknown & ((extreme - x) > deadband)
    adopted = adopt_up | adopt_down

    half_cycle_range = np.where(reversed_now, np.abs(extreme - tp), 0.0)
    # On a reversal the old extreme becomes the new turning point and the
    # current sample starts the next run. On adoption the seed stays the
    # turning point and the current sample starts the first run.
    out_tp = np.where(reversed_now, extreme, tp)
    out_extreme = np.where(
        reversed_now | adopted,
        x,
        np.where(extend_up | extend_down, x, extreme),
    )
    out_direction = np.where(
        reverse_from_peak | adopt_down, -1.0,
        np.where(reverse_from_valley | adopt_up, 1.0, direction),
    )
    return {
        "last_turning_point": out_tp,
        "running_extreme": out_extreme,
        "direction": out_direction,
        "half_cycle_range": half_cycle_range,
    }


def swell_strain(
    half_cycle_range: NDArray[np.float64],
    susceptibility: NDArray[np.float64],
    *,
    strain_per_unit_saturation: float,
) -> NDArray[np.float64]:
    """Volumetric strain from one moisture half-cycle, dimensionless.

    ``eps = SS * range * strain_per_unit_saturation``

    The static shrink-swell susceptibility (clay-driven, from
    foundation.soil_state) scales the moisture swing into a strain. A
    sand cycles just as often as a clay and moves almost nothing, which
    is why susceptibility multiplies rather than adds.
    """
    if strain_per_unit_saturation <= 0:
        raise ValueError("strain_per_unit_saturation must be positive")
    rng = np.maximum(np.asarray(half_cycle_range, dtype=np.float64), 0.0)
    ss = np.clip(np.asarray(susceptibility, dtype=np.float64), 0.0, 1.0)
    return ss * rng * strain_per_unit_saturation


def cycle_damage_increment(
    strain: NDArray[np.float64],
    *,
    strain_reference: float,
    exponent: float,
) -> NDArray[np.float64]:
    """Miner-style damage increment from one half-cycle.

    ``dD = (eps / eps_ref) ** m``, with the half-cycle counted as half a
    cycle of damage.

    ``m > 1`` is the whole point. Under a linear count, a thousand small
    swings and ten large ones look comparable; under an exponent of 2-3
    the large ones dominate by orders of magnitude. That superlinearity
    matches how expansive-soil foundation damage actually accumulates,
    and it is the property a transition count structurally cannot
    represent.
    """
    if strain_reference <= 0:
        raise ValueError("strain_reference must be positive")
    if exponent <= 0:
        raise ValueError("exponent must be positive")
    eps = np.maximum(np.asarray(strain, dtype=np.float64), 0.0)
    return 0.5 * (eps / strain_reference) ** exponent


# ===========================================================================
# Section 3 - Desiccation cracking and its feedback
# ===========================================================================


def desiccation_crack_step(
    depth_prev: NDArray[np.float64],
    *,
    saturation: NDArray[np.float64],
    susceptibility: NDArray[np.float64],
    crack_threshold: float,
    open_rate: float,
    close_rate: float,
    max_depth: float,
) -> NDArray[np.float64]:
    """Advance the desiccation crack-depth index by one day, in ``[0, 1]``.

    ``c(t) = clip(c(t-1) + open*SS*dryness - close*wetness, 0, max)``

    where the two drives are normalised to ``[0, 1]`` against the room
    available on their side of ``crack_threshold``::

        dryness = (thr - Sat)^+ / thr
        wetness = (Sat - thr)^+ / (1 - thr)

    Normalising matters more than it looks. With raw differences the two
    terms are on wildly different scales - a soil can dry 0.35 below the
    threshold but, in a climate that never saturates, rise only 0.04
    above it. A closing term written against the raw difference then
    computes a rate near zero, so cracks open in a single dry season and
    **never close for the rest of the record**, pinning the infiltration
    feedback at maximum forever. The recovery term was present but too
    weak to act, which is the same failure as having none.

    Expressed this way each rate reads as "fraction of full depth per day
    at full drive", so the asymmetry that actually matters - cracks
    persist through ordinary rain because soils spend little time near
    saturation, not because the closing coefficient is small - is a
    property of the climate rather than a buried scale mismatch.
    """
    if open_rate < 0 or close_rate < 0:
        raise ValueError("crack open/close rates must be non-negative")
    if max_depth <= 0:
        raise ValueError("max_depth must be positive")
    if not 0.0 < crack_threshold < 1.0:
        raise ValueError("crack_threshold must be in (0, 1)")
    prev = np.asarray(depth_prev, dtype=np.float64)
    sat = np.clip(np.asarray(saturation, dtype=np.float64), 0.0, 1.0)
    ss = np.clip(np.asarray(susceptibility, dtype=np.float64), 0.0, 1.0)
    dryness = np.maximum(crack_threshold - sat, 0.0) / crack_threshold
    wetness = np.maximum(sat - crack_threshold, 0.0) / (1.0 - crack_threshold)
    return np.clip(
        prev + open_rate * ss * dryness - close_rate * wetness, 0.0, max_depth,
    )


def crack_enhanced_infiltration(
    infiltration_capacity_mm_day: NDArray[np.float64],
    crack_depth: NDArray[np.float64],
    *,
    max_enhancement: float,
) -> NDArray[np.float64]:
    """Raise infiltration capacity where the soil is cracked.

    ``I_cap' = I_cap * (1 + max_enhancement * c)``

    This is the feedback that makes cycling self-amplifying. Open cracks
    are preferential flow paths: the next storm reaches depth far faster
    than the matrix alone would allow, so the soil wets up further and
    the *next* half-cycle is larger. Cells that have been cycling for
    years are therefore more sensitive, not less - which is the opposite
    of what a model with a fixed infiltration capacity predicts, and it
    is the reason the worst cells are the ones with a history.
    """
    if max_enhancement < 0:
        raise ValueError("max_enhancement must be non-negative")
    cap = np.maximum(
        np.asarray(infiltration_capacity_mm_day, dtype=np.float64), 0.0,
    )
    c = np.clip(np.asarray(crack_depth, dtype=np.float64), 0.0, 1.0)
    return cap * (1.0 + max_enhancement * c)


# ===========================================================================
# Section 4 - Material cycling
# ===========================================================================


def material_cycling_damage(
    surface_cycles: NDArray[np.float64],
    drying_rate: NDArray[np.float64],
    retention: NDArray[np.float64],
    *,
    cycle_reference: float,
    severity_weight: float,
) -> NDArray[np.float64]:
    """Coating / timber wet-dry cycling severity in ``[0, 1]``.

    Distinct from the soil term: what damages a coating or a timber pole
    is the surface cycling the *structure* sees, and a cycle that swings
    between saturated and bone-dry is harsher than one that stays damp
    throughout. So the normalised surface cycle count is modulated by how
    hard the drying half is (``drying_rate``) and how wet the wet half
    gets (``retention``).
    """
    if cycle_reference <= 0:
        raise ValueError("cycle_reference must be positive")
    cycles = np.maximum(
        np.nan_to_num(np.asarray(surface_cycles, dtype=np.float64), nan=0.0), 0.0,
    )
    dry = np.clip(np.asarray(drying_rate, dtype=np.float64), 0.0, 1.0)
    wet = np.clip(np.asarray(retention, dtype=np.float64), 0.0, 1.0)
    count_norm = np.clip(cycles / cycle_reference, 0.0, 1.0)
    severity = 1.0 - severity_weight + severity_weight * np.sqrt(dry * wet)
    return np.clip(count_norm * severity, 0.0, 1.0)


# ===========================================================================
# Section 5 - Composite and index
# ===========================================================================


def wet_dry_favorability(
    amplitude: NDArray[np.float64],
    susceptibility: NDArray[np.float64],
    crack_depth: NDArray[np.float64],
    *,
    w_amplitude: float,
    w_crack: float,
) -> NDArray[np.float64]:
    """Daily wet-dry cycling favorability in ``[0, 1]``.

    ``F = SS * (w_a*amplitude + w_c*crack) / (w_a + w_c)``

    Multiplicative in susceptibility - a non-expansive soil cycles
    harmlessly however wildly its moisture swings - and additive between
    the two damage routes, which can each operate without the other:
    a soil can swing widely without having cracked yet, and a cracked
    soil keeps its cracks through a quiet spell.
    """
    total = w_amplitude + w_crack
    if total <= 0:
        raise ValueError("favorability weights must sum to a positive value")
    amp = np.clip(np.asarray(amplitude, dtype=np.float64), 0.0, 1.0)
    ss = np.clip(np.asarray(susceptibility, dtype=np.float64), 0.0, 1.0)
    crack = np.clip(np.asarray(crack_depth, dtype=np.float64), 0.0, 1.0)
    return np.clip(
        ss * (w_amplitude * amp + w_crack * crack) / total, 0.0, 1.0,
    )


def wet_dry_index(
    damage_norm: NDArray[np.float64],
    favorability: NDArray[np.float64],
    material_norm: NDArray[np.float64],
    amplitude_norm: NDArray[np.float64],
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
    """Composite wet-dry cycling hazard index in ``[0, 1]``.

    Weighted sum of the normalised drivers through a logistic squash. The
    accumulated amplitude-weighted damage carries the most weight - it is
    the quantity the model exists to estimate - with the material term
    kept separate because it scores a different asset class from the same
    forcing.
    """
    total = c1 + c2 + c3 + c4 + c5 + c6
    if total <= 0:
        raise ValueError("hazard-index weights must sum to a positive value")

    def _u(x: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.clip(
            np.nan_to_num(np.asarray(x, dtype=np.float64), nan=0.0), 0.0, 1.0,
        )

    z = (
        c1 * _u(damage_norm)
        + c2 * _u(favorability)
        + c3 * _u(material_norm)
        + c4 * _u(amplitude_norm)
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


def reference_et_hargreaves(
    *,
    t_mean_c: NDArray[np.float64],
    t_min_c: NDArray[np.float64],
    t_max_c: NDArray[np.float64],
    extraterrestrial_radiation_mj_m2_day: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Wrapper around the foundation kernel.

    See :func:`foundation.energy_balance.kernels.reference_et_hargreaves`.
    """
    return _eb_kernels.reference_et_hargreaves(
        t_mean_c=t_mean_c,
        t_min_c=t_min_c,
        t_max_c=t_max_c,
        extraterrestrial_radiation_mj_m2_day=extraterrestrial_radiation_mj_m2_day,
    )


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


def wetness_indicator(
    rh_pct: NDArray[np.float64],
    precip_mm: NDArray[np.float64],
    *,
    rh_wet_threshold_pct: float,
    precip_wet_threshold_mm: float,
) -> NDArray[np.float64]:
    """Wrapper around :func:`foundation.moisture.kernels.wetness_indicator`."""
    return _moisture_kernels.wetness_indicator(
        rh_pct, precip_mm,
        rh_wet_threshold_pct=rh_wet_threshold_pct,
        precip_wet_threshold_mm=precip_wet_threshold_mm,
    )


def time_of_wetness(
    wetness: NDArray[np.float64], window: int,
) -> NDArray[np.float64]:
    """Wrapper around :func:`foundation.moisture.kernels.time_of_wetness_partial`.

    The *partial* variant, so the first month of a record reads as the wet
    fraction of however much history exists rather than NaN. Time of
    wetness feeds the favorability composite, and a NaN there propagates
    into the index.
    """
    return _moisture_kernels.time_of_wetness_partial(wetness, window)


def wet_dry_cycle_count(
    wetness: NDArray[np.float64], window: int,
) -> NDArray[np.float64]:
    """Wrapper around :func:`foundation.moisture.kernels.wet_dry_cycle_count`.

    The *surface* cycle count, used for the material term and as the
    naive baseline that the amplitude-weighted soil accounting is
    deliberately not.

    Counted over PARTIAL windows during spin-up - see
    :func:`foundation.moisture.kernels.wet_dry_cycle_count_partial`.
    """
    return _moisture_kernels.wet_dry_cycle_count_partial(wetness, window)


def drying_rate_proxy(
    *,
    vpd_kpa: NDArray[np.float64],
    wind_mps: NDArray[np.float64],
    sw_in_w_m2: NDArray[np.float64],
    t_surface_c: NDArray[np.float64],
    vpd_coef: float,
    wind_coef: float,
    radiation_coef: float,
    temp_coef: float,
    intercept: float,
) -> NDArray[np.float64]:
    """Wrapper around :func:`foundation.moisture.kernels.drying_rate_proxy`."""
    return _moisture_kernels.drying_rate_proxy(
        vpd_kpa=vpd_kpa,
        wind_mps=wind_mps,
        sw_in_w_m2=sw_in_w_m2,
        t_surface_c=t_surface_c,
        vpd_coef=vpd_coef,
        wind_coef=wind_coef,
        radiation_coef=radiation_coef,
        temp_coef=temp_coef,
        intercept=intercept,
    )


def surface_retention(
    *,
    wetness: NDArray[np.float64],
    rh_pct: NDArray[np.float64],
    wind_mps: NDArray[np.float64],
    sw_in_w_m2: NDArray[np.float64],
    canopy_fraction: NDArray[np.float64],
    canopy_weight: float,
) -> NDArray[np.float64]:
    """Wrapper around :func:`foundation.moisture.kernels.surface_retention`."""
    return _moisture_kernels.surface_retention(
        wetness=wetness,
        rh_pct=rh_pct,
        wind_mps=wind_mps,
        sw_in_w_m2=sw_in_w_m2,
        canopy_fraction=canopy_fraction,
        canopy_weight=canopy_weight,
    )


def shrink_swell_susceptibility(
    clay_fraction: NDArray[np.float64],
    *,
    clay_threshold: float,
    clay_scale: float,
) -> NDArray[np.float64]:
    """Wrapper around the foundation kernel.

    See :func:`foundation.soil_state.kernels.shrink_swell_susceptibility`.
    """
    return _soil_state_kernels.shrink_swell_susceptibility(
        clay_fraction, clay_threshold=clay_threshold, clay_scale=clay_scale,
    )


def moisture_cycle_amplitude(
    saturation: NDArray[np.float64], *, window: int,
) -> NDArray[np.float64]:
    """Wrapper around ``soil_state.kernels.moisture_cycle_amplitude_partial``.

    The *partial* variant is required rather than preferred: the amplitude
    feeds the composite index through ``HazardIndexConfig.c4_amplitude``,
    and the plain form is NaN for its first ``window - 1`` samples - 89 of
    them on the default 90-day window. The composite reads that as zero
    amplitude, so the index STEPS UP on the day the window first fills -
    an artifact of how much record precedes a day rather than of its
    moisture history. Measured at 0.157 of index before the fix.
    """
    return _soil_state_kernels.moisture_cycle_amplitude_partial(
        saturation, window=window,
    )


def rolling_sum(x: NDArray[np.float64], window: int) -> NDArray[np.float64]:
    """Wrapper around :func:`foundation.temporal.rolling.rolling_sum`."""
    return _temporal_rolling.rolling_sum(x, window=window)


def rolling_mean(x: NDArray[np.float64], window: int) -> NDArray[np.float64]:
    """Wrapper around :func:`foundation.temporal.rolling.rolling_mean`."""
    return _temporal_rolling.rolling_mean(x, window=window)


def rolling_max(x: NDArray[np.float64], window: int) -> NDArray[np.float64]:
    """Wrapper around :func:`foundation.temporal.rolling.rolling_max`."""
    return _temporal_rolling.rolling_max(x, window=window)


def rolling_exceedance_count(
    x: NDArray[np.float64], window: int, threshold: float,
) -> NDArray[np.float64]:
    """Wrapper around :func:`foundation.temporal.rolling.rolling_exceedance_count`."""
    return _temporal_rolling.rolling_exceedance_count(
        x, window=window, threshold=threshold,
    )


def chronic_wet_dry_functional(
    favorability: NDArray[np.float64], kappa: float = 1.5,
) -> NDArray[np.float64]:
    """``D_wd(x,t) = cumsum(F^kappa)`` for ``tau <= t``.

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
