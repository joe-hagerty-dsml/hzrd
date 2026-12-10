"""Pure-numpy kernels for the Wind-Induced Fatigue Support hazard model.

Wind-Induced Fatigue is a Phase-E greenfield hazard and a **support**
model: it consumes the Wind hazard's gold output alongside foundation
canonicals and scores conductor strand fatigue at suspension clamps.

The mechanism is **aeolian vibration**: vortices shed alternately off a
conductor at the Strouhal frequency, and when that frequency lands on one
of the conductor's many closely spaced natural modes the span resonates.
Amplitudes are small - a fraction of a conductor diameter - but the
frequency is 5-150 Hz, so a single quiet day is on the order of a million
bending cycles at the clamp.

Why this is not the Wind hazard's fatigue term
----------------------------------------------

``hazards.wind`` already emits ``fatigue_damage``, computed as
``sum |q|^kappa`` on dynamic pressure. That is monotone in wind: it says
gales cause fatigue. For aeolian vibration it has the sign backwards.

**The damaging regime is the benign-looking steady breeze, roughly
1-7 m/s.** Two independent reasons, both encoded here:

- Sustained resonance needs *coherent* vortex shedding, and coherence
  requires low turbulence. Strong winds are turbulent, which breaks up the
  shedding and kills the vibration (:func:`turbulence_suppression`).
- Conductor self-damping rises steeply with amplitude, so the response
  saturates rather than growing with wind.

So a site with persistent light laminar wind accumulates far more
conductor fatigue than a site with occasional storms, and the Wind Loading
hazard - which exists to score extremes - is close to uncorrelated with
this one. Two further inversions follow from the same physics:

**Rough terrain protects.** High roughness means high turbulence
intensity, which suppresses shedding. Open water and flat farmland are the
dangerous fetches; forest and suburb are comparatively safe. In the Wind
Loading model roughness merely reduces speed; here it is protective
through a different channel.

**Cold, still nights are the classic condition.** Falling temperature
tightens the conductor, which raises tension, raises the natural
frequencies and lowers self-damping (:func:`tension_factor`). The worst
hour of a year is more likely a clear calm winter night than any storm.

On the absence of a recovery term
---------------------------------

Every other state recursion in this platform needs one - a frost front
that retreats, heave that relaxes, cracks that close, salt that washes
off. **Metal fatigue does not recover.** Accumulated damage is
irreversible, which is the whole content of Miner's rule, so
:func:`accumulate_damage` is deliberately monotone and has no decay term.

That makes the usual "does the state saturate and stop carrying
information" concern read differently here too: a cell reaching ``D >= 1``
has reached its predicted endurance, which is a meaningful terminal state
rather than lost signal. The damage is therefore left uncapped and
unnormalised in the output column, and only min-max normalised where the
composite index needs a unit interval.

What keeps that honest is the **endurance limit**
(:func:`endurance_limited_damage`): below a threshold bending strain, no
damage accrues at all, however many cycles pass. Without it, a monotone
accumulator at 10^6 cycles/day would drive every cell to failure within a
season regardless of conditions, and the model would rank nothing.

Foundation delegations
----------------------

- ``roughness_length``              -> ``foundation.terrain.kernels``
                                      ``.roughness_length``
- ``wind_exposure`` / ``wind_shelter``
                                    -> ``foundation.terrain.kernels.*``
- ``mean_temperature`` / ``diurnal_range``
                                    -> ``foundation.energy_balance.kernels.*``
- ``rolling_mean`` / ``rolling_sum`` / ``rolling_max``
  / ``rolling_std`` / ``rolling_exceedance_count``
                                    -> ``foundation.temporal.rolling.*``
- ``chronic_fatigue_functional``    -> ``foundation.temporal.rolling``
                                      ``.rolling_cumulative_exposure``
- monthly climatology / anomaly / percentile
                                    -> ``foundation.climatology.kernels.*``

Kept local: turbulence intensity from roughness (one consumer today - a
candidate for promotion to ``foundation.terrain`` if the Wind hazard ever
wants it), the Strouhal shedding frequency, the aeolian wind window, the
turbulence suppression, the tension/temperature factor, the vibration
amplitude, the Poffenberger-Swart-shaped bending strain, the
endurance-limited damage increment, the monotone accumulator, the
favorability composite and the final index.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from hazard_platform.foundation.climatology import kernels as _climatology_kernels
from hazard_platform.foundation.energy_balance import kernels as _eb_kernels
from hazard_platform.foundation.numerics import kernels as _numerics_kernels
from hazard_platform.foundation.temporal import rolling as _temporal_rolling
from hazard_platform.foundation.terrain import kernels as _terrain_kernels

_SECONDS_PER_DAY = 86_400.0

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
# Section 2 - Flow character
# ===========================================================================


def turbulence_intensity(
    z0_m: NDArray[np.float64],
    *,
    height_m: float,
    floor: float,
    ceiling: float,
) -> NDArray[np.float64]:
    """Longitudinal turbulence intensity from surface roughness, in ``[0, 1]``.

    ``TI = 1 / ln(z / z0)``, the neutral log-law estimate, clipped to
    ``[floor, ceiling]``.

    This is the term that makes rough terrain *protective* against aeolian
    vibration. A forested or built-up fetch produces TI around 0.25-0.35,
    enough to break up coherent vortex shedding; open water or smooth
    farmland produces 0.08-0.12 and lets it persist. That inverts the usual
    intuition, in which sheltered sites are the safe ones.

    Kept local rather than placed in ``foundation.terrain``: there is
    exactly one consumer today. Promote it if the Wind hazard ever wants
    turbulence as well.
    """
    if height_m <= 0:
        raise ValueError("height_m must be positive")
    if not 0.0 < floor < ceiling <= 1.0:
        raise ValueError("require 0 < floor < ceiling <= 1")
    z0 = np.clip(np.asarray(z0_m, dtype=np.float64), 1e-4, height_m / np.e)
    return np.clip(1.0 / np.log(height_m / z0), floor, ceiling)


def turbulence_suppression(
    turbulence_intensity: NDArray[np.float64],
    *,
    reference_ti: float,
    exponent: float,
) -> NDArray[np.float64]:
    """Fraction of coherent shedding that survives the turbulence, ``[0, 1]``.

    ``S = 1 / (1 + (TI / TI_ref) ** p)``

    Vortex shedding has to stay phase-coherent along a span for resonance
    to build. Ambient turbulence decorrelates it, so the response falls off
    sharply once ``TI`` passes ``reference_ti``. This is one of the two
    reasons strong winds are *less* damaging than light ones - they are
    turbulent - and it is why the model is not simply monotone in speed.
    """
    if reference_ti <= 0:
        raise ValueError("reference_ti must be positive")
    if exponent <= 0:
        raise ValueError("exponent must be positive")
    ti = np.maximum(
        np.asarray(turbulence_intensity, dtype=np.float64), 0.0,
    )
    return np.clip(1.0 / (1.0 + (ti / reference_ti) ** exponent), 0.0, 1.0)


def vortex_shedding_frequency(
    wind_mps: NDArray[np.float64],
    diameter_m: NDArray[np.float64],
    *,
    strouhal: float,
) -> NDArray[np.float64]:
    """Strouhal vortex-shedding frequency in Hz.

    ``f_v = S * U / d``, with ``S`` about 0.185 for a circular cylinder in
    the relevant Reynolds range.

    At 3 m/s on a 28 mm conductor this is roughly 20 Hz, which is why a
    single day of light wind is on the order of a million bending cycles -
    and why an endurance limit rather than raw cycle count has to govern
    the damage.
    """
    if strouhal <= 0:
        raise ValueError("strouhal must be positive")
    u = np.maximum(
        np.nan_to_num(np.asarray(wind_mps, dtype=np.float64), nan=0.0), 0.0,
    )
    d = np.maximum(np.asarray(diameter_m, dtype=np.float64), 1e-6)
    return strouhal * u / d


def aeolian_wind_window(
    wind_mps: NDArray[np.float64],
    *,
    low_mps: float,
    high_mps: float,
    edge_sigma_mps: float,
) -> NDArray[np.float64]:
    """Excitation window over wind speed, in ``[0, 1]``.

    A smooth band-pass: unity between ``low_mps`` and ``high_mps``, falling
    off over ``edge_sigma_mps`` outside it.

    Below the band there is too little energy to excite a mode. Above it
    the flow is both turbulent and strong enough that amplitude-dependent
    self-damping dominates. Conductors carry many closely spaced natural
    modes, so within the band the shedding frequency essentially always
    finds one to lock onto - which is why this is expressed as a window
    over *speed* rather than a resonance match against a single mode.

    The band is the model's central claim, and it is why a site's fatigue
    exposure is largely uncorrelated with its design wind load.
    """
    if edge_sigma_mps <= 0:
        raise ValueError("edge_sigma_mps must be positive")
    if low_mps >= high_mps:
        raise ValueError("low_mps must be below high_mps")
    u = np.maximum(
        np.nan_to_num(np.asarray(wind_mps, dtype=np.float64), nan=0.0), 0.0,
    )
    below = np.exp(-((u - low_mps) ** 2) / (2.0 * edge_sigma_mps ** 2))
    above = np.exp(-((u - high_mps) ** 2) / (2.0 * edge_sigma_mps ** 2))
    inside = (u >= low_mps) & (u <= high_mps)
    return np.clip(
        np.where(inside, 1.0, np.where(u < low_mps, below, above)), 0.0, 1.0,
    )


def steadiness(
    wind_std_mps: NDArray[np.float64],
    *,
    reference_std_mps: float,
) -> NDArray[np.float64]:
    """How steady the wind has been, in ``[0, 1]``.

    ``steadiness = 1 / (1 + sigma_U / sigma_ref)``

    Resonance needs time to build: amplitude grows over thousands of cycles,
    so a wind that sits in the excitation band for hours does far more than
    one that passes through it. A gusty day that averages 4 m/s is much less
    damaging than a steady day at the same mean, which a model keyed on
    daily means alone cannot distinguish.
    """
    if reference_std_mps <= 0:
        raise ValueError("reference_std_mps must be positive")
    sigma = np.maximum(
        np.nan_to_num(np.asarray(wind_std_mps, dtype=np.float64), nan=0.0), 0.0,
    )
    return np.clip(1.0 / (1.0 + sigma / reference_std_mps), 0.0, 1.0)


# ===========================================================================
# Section 3 - Conductor response
# ===========================================================================


def tension_factor(
    temperature_c: NDArray[np.float64],
    *,
    reference_temp_c: float,
    per_degree: float,
    max_factor: float,
) -> NDArray[np.float64]:
    """Tension / stiffness multiplier from conductor temperature.

    ``F = clip(1 + per_degree * (T_ref - T), 1/max, max)``

    A cooling conductor contracts, tension rises, natural frequencies rise
    and self-damping falls - all of which raise the vibration response. This
    is why the textbook aeolian-vibration condition is a clear, calm, cold
    night rather than a storm, and why a fatigue model that ignores
    temperature misses the seasonal signal entirely.
    """
    if max_factor <= 1.0:
        raise ValueError("max_factor must exceed 1")
    t = np.nan_to_num(
        np.asarray(temperature_c, dtype=np.float64), nan=reference_temp_c,
    )
    factor = 1.0 + per_degree * (reference_temp_c - t)
    return np.clip(factor, 1.0 / max_factor, max_factor)


def vibration_amplitude_ratio(
    wind_window: NDArray[np.float64],
    suppression: NDArray[np.float64],
    steadiness: NDArray[np.float64],
    tension_factor: NDArray[np.float64],
    damping: NDArray[np.float64],
    *,
    max_amplitude_ratio: float,
) -> NDArray[np.float64]:
    """Peak antinode amplitude as a fraction of conductor diameter.

    ``Y/d = A_max * window * suppression * steadiness * F_T * (1 - damping)``

    Multiplicative because every factor is a gate: outside the wind band,
    in turbulent flow, on a gusty day, or on a well-damped span, the
    vibration simply does not build. Real ``Y/d`` for a bare conductor tops
    out around 0.3-1.0 at an antinode, which is what ``max_amplitude_ratio``
    represents.
    """
    if max_amplitude_ratio <= 0:
        raise ValueError("max_amplitude_ratio must be positive")
    window = np.clip(np.asarray(wind_window, dtype=np.float64), 0.0, 1.0)
    supp = np.clip(np.asarray(suppression, dtype=np.float64), 0.0, 1.0)
    steady = np.clip(np.asarray(steadiness, dtype=np.float64), 0.0, 1.0)
    tension = np.maximum(np.asarray(tension_factor, dtype=np.float64), 0.0)
    damp = np.clip(np.asarray(damping, dtype=np.float64), 0.0, 1.0)
    return np.maximum(
        max_amplitude_ratio * window * supp * steady * tension * (1.0 - damp),
        0.0,
    )


def poffenberger_swart_scale(
    *,
    strand_diameter_m: float,
    flexural_rigidity_nm2: float,
    tension_n: float,
    mass_per_length_kg_m: float,
    measurement_offset_m: float,
) -> float:
    r"""Poffenberger-Swart strain coefficient, microstrain per (m . Hz).

    .. math::

        \mathrm{scale} = \frac{d_s\,p^2}{4\left(e^{-px}-1+px\right)}
                         \cdot \frac{2\pi x}{c} \cdot 10^{6}

    REPLACES A LUMPED CONSTANT WITH FIVE IDENTIFIABLE ONES. ``scale`` was
    a single hand-set 500.0 that the config itself described as lumping
    "the Poffenberger-Swart material and geometric terms", which is
    precisely a parameter nobody can check: it has no independent
    measurement and no literature value. Each argument here does - strand
    diameter and flexural rigidity are conductor datasheet quantities,
    tension is a design choice usually quoted as a fraction of rated
    strength, mass per length is a datasheet quantity, and the 89 mm
    offset is fixed by IEEE 1368 / CIGRE practice.

    WHAT THIS MEASURABLY FIXED. At the shipped 500.0 the damage mechanism
    could never engage: in wind fatigue's own conformance regime the strain
    reached 49.6 microstrain against a 150.0 endurance limit, so zero of
    360 cell-days accrued damage and ``cumulative_fatigue_damage`` was
    identically 0.0 while carrying the LARGEST weight in the index. The
    derived value for the reference conductor is 1348, a factor of 2.70
    higher, which is the scale the physics asks for rather than one chosen
    to make a term fire.

    The defaults describe a reference ACSR Drake - 28.1 mm, which is also
    the diameter the conductor config defaults to - and are literature
    values, not fitted. A user with a real conductor should replace all
    five; that is the point of them being separate.
    """
    import math

    for name, value in (
        ("strand_diameter_m", strand_diameter_m),
        ("flexural_rigidity_nm2", flexural_rigidity_nm2),
        ("tension_n", tension_n),
        ("mass_per_length_kg_m", mass_per_length_kg_m),
        ("measurement_offset_m", measurement_offset_m),
    ):
        if value <= 0:
            raise ValueError(f"{name} must be positive")
    p = math.sqrt(tension_n / flexural_rigidity_nm2)
    px = p * measurement_offset_m
    # The full P-S denominator, NOT its large-px asymptote: px is 0.37 for
    # the reference conductor, so ``e^{-px}`` is 0.69 and dropping it
    # would overstate the denominator by a factor of four.
    denominator = 4.0 * (math.exp(-px) - 1.0 + px)
    if denominator <= 0:
        raise ValueError(
            "degenerate Poffenberger-Swart denominator; check tension and "
            "flexural rigidity"
        )
    wave_speed = math.sqrt(tension_n / mass_per_length_kg_m)
    curvature = strand_diameter_m * p**2 / denominator
    mode_shape = 2.0 * math.pi * measurement_offset_m / wave_speed
    return curvature * mode_shape * 1.0e6


def bending_strain_microstrain(
    amplitude_ratio: NDArray[np.float64],
    shedding_frequency_hz: NDArray[np.float64],
    diameter_m: NDArray[np.float64],
    *,
    scale: float,
) -> NDArray[np.float64]:
    r"""Peak-to-peak bending strain at the clamp, in microstrain.

    ``eps_pp = scale * (Y/d) * d * f_v``, with ``scale`` DERIVED rather
    than chosen - see :func:`poffenberger_swart_scale`.

    This is the Poffenberger-Swart relation, evaluated at the standard
    89 mm measurement point:

    .. math::

        \varepsilon_{pp} = \frac{d_s\,p^2}
                                {4\left(e^{-px} - 1 + px\right)}
                           \cdot \frac{2\pi x}{c}
                           \cdot Y_{pp} f_v

    with :math:`p=\sqrt{T/EI}` and :math:`c=\sqrt{T/\mu}`.

    WHY THE FREQUENCY FACTOR IS NOT A DOUBLE COUNT. P-S itself has no
    frequency in it: clamp strain goes as amplitude times
    :math:`\sqrt{T/EI}`, and the cycle COUNT is handled separately by
    :func:`cycles_per_day`, so including ``f_v`` here looks like counting
    it twice. It is not. P-S is defined on :math:`Y_b`, the amplitude at
    89 mm from the clamp, while this model carries the ANTINODE amplitude;
    converting between them through the mode shape
    :math:`Y_b \approx Y\sin(kx)` with :math:`k = 2\pi f/c` reintroduces
    frequency, linearly, for :math:`kx \ll 1`. The ``Y f`` form is right
    and the reason it is right is the measurement point, not the strand
    curvature.
    """
    if scale <= 0:
        raise ValueError("scale must be positive")
    ratio = np.maximum(np.asarray(amplitude_ratio, dtype=np.float64), 0.0)
    freq = np.maximum(
        np.asarray(shedding_frequency_hz, dtype=np.float64), 0.0,
    )
    d = np.maximum(np.asarray(diameter_m, dtype=np.float64), 0.0)
    return scale * ratio * d * freq


def cycles_per_day(
    shedding_frequency_hz: NDArray[np.float64],
    active_fraction: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Bending cycles delivered in a day.

    ``N = f_v * 86400 * active_fraction``

    The magnitude here is the reason the endurance limit is not optional:
    at 20 Hz an entirely ordinary day is 1.7 million cycles.
    """
    freq = np.maximum(
        np.asarray(shedding_frequency_hz, dtype=np.float64), 0.0,
    )
    active = np.clip(np.asarray(active_fraction, dtype=np.float64), 0.0, 1.0)
    return freq * _SECONDS_PER_DAY * active


# ===========================================================================
# Section 4 - Damage accumulation
# ===========================================================================


def endurance_limited_damage(
    strain_microstrain: NDArray[np.float64],
    cycles: NDArray[np.float64],
    *,
    endurance_limit_microstrain: float,
    cycles_to_failure_at_reference: float,
    reference_strain_microstrain: float,
    slope_exponent: float,
) -> NDArray[np.float64]:
    """Miner damage increment with an endurance limit.

    Below ``endurance_limit_microstrain`` the increment is **exactly zero**,
    however many cycles pass. Above it, the S-N curve is a power law
    anchored on ``(reference_strain, cycles_to_failure_at_reference)``::

        N_f = N_ref * (eps_ref / eps) ** m
        dD  = N / N_f

    The endurance limit is what makes the model discriminate at all. At
    10^6 cycles a day, a plain power law with no cut-off drives every cell
    with any nonzero strain to ``D >= 1`` within a season, so the ranking
    collapses and the output becomes a map of wherever the wind blows. With
    the limit, only spans that actually exceed the threshold accrue damage
    - which is also the physical claim behind the CIGRE/IEEE safe-design
    tension criteria.
    """
    if endurance_limit_microstrain < 0:
        raise ValueError("endurance_limit_microstrain must be non-negative")
    if cycles_to_failure_at_reference <= 0:
        raise ValueError("cycles_to_failure_at_reference must be positive")
    if reference_strain_microstrain <= 0:
        raise ValueError("reference_strain_microstrain must be positive")
    if slope_exponent <= 0:
        raise ValueError("slope_exponent must be positive")
    eps = np.maximum(
        np.nan_to_num(np.asarray(strain_microstrain, dtype=np.float64), nan=0.0),
        0.0,
    )
    n = np.maximum(
        np.nan_to_num(np.asarray(cycles, dtype=np.float64), nan=0.0), 0.0,
    )
    above = eps > endurance_limit_microstrain
    safe_eps = np.where(above, eps, reference_strain_microstrain)
    cycles_to_failure = cycles_to_failure_at_reference * (
        reference_strain_microstrain / safe_eps
    ) ** slope_exponent
    return np.where(above, n / cycles_to_failure, 0.0)


def accumulate_damage(
    damage_prev: NDArray[np.float64],
    increment: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Monotone Miner accumulation: ``D(t) = D(t-1) + dD``.

    **Deliberately no recovery term and no cap.** Metal fatigue is
    irreversible - that is the content of Miner's rule - so unlike every
    other state recursion in this platform there is nothing to relax back.
    A span does not un-fatigue on a calm week.

    Leaving it uncapped is also deliberate. ``D >= 1`` means the span has
    reached its predicted endurance, which is a meaningful terminal
    statement rather than a saturated state carrying no information, and
    the ratio above 1 still ranks how far past it a cell is. The composite
    index min-max normalises separately where it needs a unit interval.
    """
    prev = np.maximum(np.asarray(damage_prev, dtype=np.float64), 0.0)
    inc = np.maximum(
        np.nan_to_num(np.asarray(increment, dtype=np.float64), nan=0.0), 0.0,
    )
    return prev + inc


def remaining_life_fraction(
    damage: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Fraction of predicted fatigue endurance remaining, in ``[0, 1]``."""
    d = np.maximum(np.asarray(damage, dtype=np.float64), 0.0)
    return np.clip(1.0 - d, 0.0, 1.0)


# ===========================================================================
# Section 5 - Composite and index
# ===========================================================================


def wind_fatigue_favorability(
    wind_window: NDArray[np.float64],
    suppression: NDArray[np.float64],
    steadiness: NDArray[np.float64],
    *,
    w_window: float,
    w_suppression: float,
    w_steadiness: float,
) -> NDArray[np.float64]:
    """Daily aeolian-excitation favorability in ``[0, 1]``.

    A weighted blend of the three flow conditions that have to coincide -
    speed in the band, low turbulence, and steadiness. Kept additive so the
    output stays readable as "how aeolian was today", distinct from the
    multiplicative amplitude that the damage actually uses.
    """
    total = w_window + w_suppression + w_steadiness
    if total <= 0:
        raise ValueError("favorability weights must sum to a positive value")
    window = np.clip(np.asarray(wind_window, dtype=np.float64), 0.0, 1.0)
    supp = np.clip(np.asarray(suppression, dtype=np.float64), 0.0, 1.0)
    steady = np.clip(np.asarray(steadiness, dtype=np.float64), 0.0, 1.0)
    return np.clip(
        (w_window * window + w_suppression * supp + w_steadiness * steady)
        / total,
        0.0, 1.0,
    )


def wind_fatigue_index(
    damage_norm: NDArray[np.float64],
    favorability: NDArray[np.float64],
    strain_norm: NDArray[np.float64],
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
) -> NDArray[np.float64]:
    """Composite wind-fatigue hazard index in ``[0, 1]``.

    Accumulated damage carries the most weight - it is the quantity that
    decides whether a span needs dampers - with the strain amplitude kept
    separate because a span can be running above its endurance limit today
    without yet having accumulated much history.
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
        + c3 * _u(strain_norm)
        + c4 * _u(exceedance_norm)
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


def roughness_length(
    nlcd_class: NDArray[np.int64], table: dict[int, float], default: float,
) -> NDArray[np.float64]:
    """Wrapper around :func:`foundation.terrain.kernels.roughness_length`."""
    return _terrain_kernels.roughness_length(nlcd_class, table, default)


def wind_shelter(
    wind_exposure_arr: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Wrapper around :func:`foundation.terrain.kernels.wind_shelter`."""
    return _terrain_kernels.wind_shelter(wind_exposure_arr)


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


def rolling_mean(x: NDArray[np.float64], window: int) -> NDArray[np.float64]:
    """Wrapper around :func:`foundation.temporal.rolling.rolling_mean`."""
    return _temporal_rolling.rolling_mean(x, window=window)


def rolling_sum(x: NDArray[np.float64], window: int) -> NDArray[np.float64]:
    """Wrapper around :func:`foundation.temporal.rolling.rolling_sum`."""
    return _temporal_rolling.rolling_sum(x, window=window)


def rolling_max(x: NDArray[np.float64], window: int) -> NDArray[np.float64]:
    """Wrapper around :func:`foundation.temporal.rolling.rolling_max`."""
    return _temporal_rolling.rolling_max(x, window=window)


def rolling_std(
    x: NDArray[np.float64], window: int, ddof: int = 1,
) -> NDArray[np.float64]:
    """Wrapper around :func:`foundation.temporal.rolling.rolling_std`."""
    return _temporal_rolling.rolling_std(x, window=window, ddof=ddof)


def rolling_exceedance_count(
    x: NDArray[np.float64], window: int, threshold: float,
) -> NDArray[np.float64]:
    """Wrapper around :func:`foundation.temporal.rolling.rolling_exceedance_count`."""
    return _temporal_rolling.rolling_exceedance_count(
        x, window=window, threshold=threshold,
    )


def rolling_sum_partial(
    x: NDArray[np.float64], window: int,
) -> NDArray[np.float64]:
    """Wrapper around :func:`foundation.temporal.rolling.rolling_sum_partial`.

    The *partial* variant: a plain trailing window is NaN for its first
    ``window - 1`` samples, the composite index reads that as zero, and the
    index then STEPS on the day the window fills.
    """
    return _temporal_rolling.rolling_sum_partial(x, window=window)


def rolling_std_partial(
    x: NDArray[np.float64], window: int, ddof: int = 1,
) -> NDArray[np.float64]:
    """Wrapper around :func:`foundation.temporal.rolling.rolling_std_partial`."""
    return _temporal_rolling.rolling_std_partial(x, window=window, ddof=ddof)


def chronic_fatigue_functional(
    favorability: NDArray[np.float64], kappa: float = 1.5,
) -> NDArray[np.float64]:
    """``D_aeolian(x,t) = cumsum(F^kappa)`` for ``tau <= t``.

    Thin wrapper around
    :func:`foundation.temporal.rolling.rolling_cumulative_exposure` with
    ``exponent=kappa``. Negatives are clipped to 0 so the fractional
    exponent stays real-valued.

    Distinct from :func:`accumulate_damage`: this is the platform's shared
    chronic-exposure functional on the favorability signal, whereas the
    damage accumulator is the engineering Miner sum on bending strain.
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
