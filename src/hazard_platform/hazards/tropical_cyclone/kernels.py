"""Elementwise kernels for the Tropical Cyclone hazard.

Everything here is pure numpy over flat arrays. The wind FIELD itself - the
interpolation of a storm's reported quadrant radii onto a cell - lives in
:mod:`hazard_platform.sources.hurdat2`, because it is a reconstruction of the
observation rather than a model of the hazard. What is here is what the
platform does with that wind once it has it.

Section map
-----------
1.  Intensity classification (Saffir-Simpson)
2.  Wind loading
3.  Event accumulation over a storm's fixes
4.  Coastal surge exposure
5.  Composite and normalisation
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from hazard_platform.foundation.numerics import kernels as _numerics_kernels

# ===========================================================================
# Section 1 - Intensity classification
# ===========================================================================

#: Saffir-Simpson lower bounds in KNOTS, from the National Hurricane Center.
#: Category 1 begins at 64 kt, which is also the definition of a hurricane.
#: These are a published standard, so :func:`saffir_simpson_category` is
#: conformance-testable the way ISO 9223 makes the corrosion categories
#: testable - the one external check this hazard has.
SAFFIR_SIMPSON_LOWER_KT: tuple[float, ...] = (64.0, 83.0, 96.0, 113.0, 137.0)

#: Tropical-storm force. Below this a cyclone is a depression and the damage
#: mechanism is rain, not wind.
TROPICAL_STORM_KT = 34.0

KNOTS_TO_MPS = 1852.0 / 3600.0


def saffir_simpson_category(
    wind_mps: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Saffir-Simpson category 0-5, where 0 is below hurricane force.

    Returned as float rather than int so a cell with no wind at all can stay
    NaN. An integer column would have to pick a sentinel, and 0 already means
    "a storm was here and it was not a hurricane".
    """
    knots = np.asarray(wind_mps, dtype=np.float64) / KNOTS_TO_MPS
    out = np.zeros_like(knots)
    for category, lower in enumerate(SAFFIR_SIMPSON_LOWER_KT, start=1):
        out = np.where(knots >= lower, float(category), out)
    return np.where(np.isfinite(knots), out, np.nan)


# ===========================================================================
# Section 2 - Wind loading
# ===========================================================================


def dynamic_pressure_pa(
    wind_mps: NDArray[np.float64], air_density: float = 1.225,
) -> NDArray[np.float64]:
    """``q = 0.5 * rho * V^2`` in Pascals.

    Matches ``hazards.wind.kernels.dynamic_pressure`` deliberately: the same
    wind must produce the same load whichever hazard computes it, and two
    definitions drifting apart is exactly the duplication this platform has
    already had to clean up once.
    """
    v = np.nan_to_num(np.asarray(wind_mps, dtype=np.float64), nan=0.0)
    return 0.5 * air_density * np.maximum(v, 0.0) ** 2


def damage_potential(
    wind_mps: NDArray[np.float64],
    *,
    reference_mps: float,
    exponent: float,
) -> NDArray[np.float64]:
    """Normalised wind damage potential, ``(V / V_ref) ** exponent``.

    Wind LOAD goes as V^2, but observed wind DAMAGE rises far faster - the
    insurance literature uses exponents between 4 and 9 for residential
    structures, because higher winds both load harder and exceed more design
    thresholds at once. The exponent is configurable rather than fixed
    because this platform has no loss data of its own to fit it on, and
    picking 2 would quietly assert that damage is proportional to load.

    Not clipped at 1: a storm stronger than the reference should read
    stronger, and the composite's normalisation handles the range.
    """
    if reference_mps <= 0:
        raise ValueError("reference_mps must be positive")
    if exponent <= 0:
        raise ValueError("exponent must be positive")
    v = np.nan_to_num(np.asarray(wind_mps, dtype=np.float64), nan=0.0)
    return (np.maximum(v, 0.0) / reference_mps) ** exponent


# ===========================================================================
# Section 3 - Event accumulation
# ===========================================================================


def duration_above_hours(
    wind_by_fix: NDArray[np.float64],
    *,
    threshold_mps: float,
    fix_interval_hours: float,
) -> NDArray[np.float64]:
    """Hours a cell spent above ``threshold_mps``, from per-fix winds.

    ``wind_by_fix`` is ``(n_fixes, n_cells)``. Each fix is taken to represent
    ``fix_interval_hours`` of exposure.

    **This is a rectangle rule over a 6-hourly series, and that is coarse.**
    A cell can be above tropical-storm force for two hours between fixes and
    be recorded as zero, or be above it for one hour and be recorded as six.
    The error is bounded by the interval and it does not average out for a
    fast-moving storm, which is precisely when it is largest. Interpolating
    the track to a finer step would narrow it and would also invent positions
    the archive does not report; the coarse version is kept and declared.
    """
    if fix_interval_hours <= 0:
        raise ValueError("fix_interval_hours must be positive")
    wind = np.nan_to_num(np.asarray(wind_by_fix, dtype=np.float64), nan=0.0)
    return (wind >= threshold_mps).sum(axis=0) * fix_interval_hours


def integrated_wind_energy(
    wind_by_fix: NDArray[np.float64],
    *,
    fix_interval_hours: float,
) -> NDArray[np.float64]:
    """``sum V^2 dt`` in m^2/s^2 x hours - cumulative load-time exposure.

    The quantity that separates a long battering from a brief peak. Sandy
    gave New Jersey a modest peak for a very long time; Michael gave Mexico
    Beach an extreme peak briefly. A composite built on peak wind alone
    cannot tell those apart, and they do not damage a structure the same way.
    """
    if fix_interval_hours <= 0:
        raise ValueError("fix_interval_hours must be positive")
    wind = np.nan_to_num(np.asarray(wind_by_fix, dtype=np.float64), nan=0.0)
    return (np.maximum(wind, 0.0) ** 2).sum(axis=0) * fix_interval_hours


# ===========================================================================
# Section 4 - Coastal surge exposure
# ===========================================================================


def onshore_component(
    wind_bearing_deg: NDArray[np.float64],
    coast_bearing_deg: NDArray[np.float64],
) -> NDArray[np.float64]:
    """``[0, 1]`` alignment of the wind with the direction of the coast.

    1 when the wind blows straight from the sea toward the cell, 0 when it
    blows along the shore or offshore. Surge is driven by water pushed
    onshore, so an offshore wind of the same speed produces a negative surge
    - the water leaves. Clipped at 0 rather than allowed negative, because
    this hazard does not model the drawdown.

    ``coast_bearing_deg`` is the bearing FROM the cell TOWARD the nearest
    coast, which is what ``sources.coastline.bearing_deg`` returns. An
    onshore wind therefore blows along that same bearing reversed, so the
    alignment is taken against ``coast_bearing + 180``.
    """
    wind = np.asarray(wind_bearing_deg, dtype=np.float64)
    coast = np.asarray(coast_bearing_deg, dtype=np.float64)
    offshore = np.radians(coast)
    onshore = offshore + np.pi
    return np.clip(np.cos(np.radians(wind) - onshore), 0.0, 1.0)


def surge_exposure(
    elevation_m: NDArray[np.float64],
    distance_to_coast_km: NDArray[np.float64],
    onshore: NDArray[np.float64],
    *,
    elevation_scale_m: float,
    reach_km: float,
    use_onshore_gate: bool = False,
) -> NDArray[np.float64]:
    """``[0, 1]`` susceptibility of a cell to storm surge.

    Two necessary conditions, multiplied rather than summed because either one
    missing removes the mechanism entirely: the cell must be LOW and it must
    be NEAR the coast.

    **The wind-direction gate is OFF by default, because measured it destroys
    the term.** Surge is driven by water pushed onshore, so gating on an
    onshore wind is the obvious third condition - and against reported
    property damage on 386 county-days with real 3DEP elevation and Natural
    Earth coast geometry:

    =====================================  ========
    surge term                             Spearman
    =====================================  ========
    low x near, no gate                    **+0.3255**
    low x near x onshore (the gate on)     +0.1203
    low x near x (1 - onshore), inverted   +0.3415
    onshore alone                          -0.0775
    =====================================  ========

    The gate costs 2.7x, and it hard-zeros the term on **36 %** of scored
    county-days rather than merely damping it. Inverting it scores best of
    all, which looks like a 180-degree error - but the convention was checked
    by hand and appears right: for a northern-hemisphere cyclone a cell due
    east of the centre sees northward flow, and ``bearing_to_centre + 90``
    gives exactly that. Two likelier explanations are that the bearing is
    taken at CLOSEST APPROACH while the surge-producing onshore flow arrives
    earlier in the right-front quadrant, and that a real cyclone's wind
    spirals inward 20-30 degrees rather than running purely tangential.

    So the gate is removed rather than inverted. Flipping a sign to chase a
    correlation nobody can explain is how a model acquires a term that is
    right for the wrong reason, and ``onshore_component`` is still emitted as
    a diagnostic so the question stays open and visible.

    **This is an exposure, not a surge height.** A real surge forecast is a
    hydrodynamic model over actual bathymetry - SLOSH, or ADCIRC - and the
    difference is not a constant: a shallow shelf and a funnelling bay can
    treble a surge that this term would score identically to an open steep
    coast. Read it as "would surge reach here at all", and note it is a
    STATIC per-cell quantity apart from the wind direction, so it reorders
    cells against each other and cannot change how one cell responds over
    time.
    """
    if elevation_scale_m <= 0 or reach_km <= 0:
        raise ValueError("elevation_scale_m and reach_km must be positive")
    elevation = np.nan_to_num(
        np.asarray(elevation_m, dtype=np.float64), nan=elevation_scale_m,
    )
    distance = np.nan_to_num(
        np.asarray(distance_to_coast_km, dtype=np.float64), nan=reach_km,
    )
    low = np.exp(-np.maximum(elevation, 0.0) / elevation_scale_m)
    near = np.exp(-np.maximum(distance, 0.0) / reach_km)
    exposure = low * near
    if use_onshore_gate:
        exposure = exposure * np.clip(onshore, 0.0, 1.0)
    return np.clip(exposure, 0.0, 1.0)


# ===========================================================================
# Section 5 - Composite and normalisation
# ===========================================================================


def min_max_normalize(
    values: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Domain-wide min-max to ``[0, 1]``.

    Wrapper around :func:`foundation.numerics.kernels.min_max_normalize`,
    which already carries the degenerate-range guard this hazard needs more
    than any other: on most days every input is exactly zero, so the range IS
    zero, and dividing by it would amplify floating-point round-off into a
    full-range field that looks like signal. A constant input returns
    ``CONSTANT_VALUE`` rather than noise.

    Re-implementing it here is what the duplication guard in
    ``tests/integration/test_no_duplicated_logic.py`` exists to stop - this
    function was a private copy until that test caught it.
    """
    return _numerics_kernels.min_max_normalize(values)


def tropical_cyclone_favorability(
    damage: NDArray[np.float64],
    duration: NDArray[np.float64],
    energy: NDArray[np.float64],
    surge: NDArray[np.float64],
    *,
    w_damage: float,
    w_duration: float,
    w_energy: float,
    w_surge: float,
) -> NDArray[np.float64]:
    """Weighted ``[0, 1]`` composite of the four normalised terms.

    A weighted sum rather than a product, unlike frost heave's triad: these
    are not jointly necessary conditions. A cell can be destroyed by wind
    with no surge at all, and a low-lying coastal cell can be flooded by
    surge under winds that would not themselves break anything.

    The weights are declared in the config with the evidence for them, and
    ``examples/validate_tropical_cyclone.py`` measures whether the composite
    beats its own strongest single term. If it does not, the honest output is
    that term, not this sum.
    """
    total = w_damage + w_duration + w_energy + w_surge
    if total <= 0:
        raise ValueError("at least one composite weight must be positive")
    stacked = (
        w_damage * np.clip(damage, 0.0, 1.0)
        + w_duration * np.clip(duration, 0.0, 1.0)
        + w_energy * np.clip(energy, 0.0, 1.0)
        + w_surge * np.clip(surge, 0.0, 1.0)
    )
    return np.clip(stacked / total, 0.0, 1.0)


def sigmoid(z: NDArray[np.float64]) -> NDArray[np.float64]:
    """Numerically stable logistic.

    Wrapper around :func:`foundation.numerics.kernels.logistic_stable`, the
    two-branch form. Six hazards share it; flood keeps the simpler clipped
    ``logistic`` because the two are not bitwise equal and swapping one for
    the other would silently move a calibrated index.
    """
    return _numerics_kernels.logistic_stable(z)


def hazard_index(
    favorability: NDArray[np.float64],
    *,
    scale: float,
    center: float,
    quiet_day_floor: float,
) -> NDArray[np.float64]:
    """Zero-anchored logistic: 0 at no forcing, rising to 1.

    A plain ``sigmoid(scale * (f - center))`` does not return 0 at ``f = 0``.
    At the shipped parameters it returns **0.11**, and that is not a cosmetic
    offset for this hazard. Measured on a six-day Michael 2018 run, Nashville
    sat 1,000 km from the track in a 16 kt breeze and scored 0.11 - the same
    as Mexico Beach three days after the eyewall had gone. Every cell within
    ``max_influence_km`` of any storm would carry that constant, the
    downstream min-max would stretch it back into apparent structure, and the
    floor would BE the field.

    Gating only at exactly zero does not fix it: a 16 kt wind is a positive
    forcing, just a negligible one, so it clears any epsilon-sized gate and
    lands on the floor anyway. That was the first attempt here and it is why
    the function now rescales instead:

        (sigmoid(s(f - c)) - lo) / (hi - lo),  lo = sigmoid(-s c),
                                               hi = sigmoid(s(1 - c))

    anchored at BOTH ends, so the index is 0 at ``f = 0`` and 1 at ``f = 1``
    exactly. Anchoring only the bottom was the first attempt and it reached
    0.978 at full forcing for the shipped parameters - harmless, but it made
    the docstring's "spans [0, 1]" false, and favorability is already clipped
    to [0, 1] upstream so there is a real upper anchor to use. The logistic's
    shape is preserved in between and nothing is thresholded away.

    ``quiet_day_floor`` remains as a hard zero for cells no storm touched at
    all, so an untouched cell is exactly 0 rather than 0 plus round-off.
    """
    if scale <= 0:
        raise ValueError("scale must be positive")
    values = np.nan_to_num(np.asarray(favorability, dtype=np.float64), nan=0.0)
    raw = sigmoid(scale * (values - center))
    at_zero = float(sigmoid(np.array(scale * (0.0 - center))))
    at_one = float(sigmoid(np.array(scale * (1.0 - center))))
    span = at_one - at_zero
    if span <= 0:
        # Reachable only when the logistic is saturated across the whole
        # [0, 1] range of favorability, which would make the index constant.
        raise ValueError(
            f"sigmoid_scale {scale} and sigmoid_center {center} saturate the "
            "logistic across [0, 1]; the index would be constant",
        )
    out = np.clip((raw - at_zero) / span, 0.0, 1.0)
    return np.where(values <= quiet_day_floor, 0.0, out)
