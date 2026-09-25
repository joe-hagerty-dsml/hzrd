"""Pure-numpy kernels for the Galloping Support hazard model.

Galloping is a Phase-E greenfield hazard and a **support** model: it
consumes the Ice and Wind hazards' gold outputs alongside foundation
canonicals and scores self-excited, large-amplitude conductor oscillation.

Galloping is a low-frequency (0.1-1 Hz), **high-amplitude** motion - whole
metres at mid-span - driven by negative aerodynamic damping on an
ice-deformed conductor. It causes phase-to-phase flashover, conductor
clashing and shock loading on hardware and structures.

How this differs from the three hazards it sits between
-------------------------------------------------------

- **Ice Accretion** scores how much ice forms. Galloping needs ice, but the
  worst galloping is not the worst ice - see below.
- **Wind Loading** scores static pressure. Galloping needs wind in a band
  and, decisively, needs ice *as well*.
- **Line Slap / Dynamic Release** scores ice **leaving**: a shed triggers a
  single jump. Galloping is the opposite - ice **staying** on the conductor
  for hours while the wind feeds a sustained oscillation. Same failure mode
  (phase contact), opposite trigger and opposite duration.

The distinguishing physics
--------------------------

**Galloping is an ice phenomenon, not a wind one.** A bare conductor is
essentially circular and aerodynamically stable; it does not gallop however
hard the wind blows. Instability requires an ice deposit that turns the
section into a crude aerofoil, so the hazard is a *coincidence* of ice and
wind and is far rarer than either alone.

**More ice is not worse - the deposit SHAPE governs.** The Den Hartog
criterion makes instability depend on the lift slope, which depends on how
asymmetric the section is (:func:`ice_eccentricity`,
:func:`den_hartog_margin`). Wet glaze accreting near 0 C forms a thin
eccentric crescent on the windward side: highly unstable. Cold dry rime
forms a thick, nearly symmetric sleeve: comparatively stable. So a heavy
rime load at -15 C can be safer than a light glaze deposit at -2 C, and
ranking cells by ice mass gets the order wrong. This is the reason the
model exists separately from Ice Accretion rather than reading its index.

**The wind has to be a crosswind, and in a band.** Only the component
normal to the conductor feeds the instability
(:func:`crosswind_component`); too little and there is no energy, too much
and the section blows out of its unstable angle of attack
(:func:`galloping_wind_window`).

**Amplitude is a span property, contact is a spacing property.** A long
slack span galloping at the same instability reaches far greater amplitude,
and whether that amplitude actually closes on the next phase depends on
conductor spacing (:func:`galloping_amplitude`,
:func:`phase_contact_risk`).

Foundation delegations
----------------------

- ``mean_temperature`` / ``diurnal_range``
                                    -> ``foundation.energy_balance.kernels.*``
- ``near_freezing_support``          -> ``foundation.phase.kernels``
                                      ``.near_freezing_support``
- ``wind_shelter``                  -> ``foundation.terrain.kernels.wind_shelter``
- ``rolling_max`` / ``rolling_mean`` / ``rolling_sum``
  / ``rolling_exceedance_count``    -> ``foundation.temporal.rolling.*``
- ``chronic_galloping_functional``   -> ``foundation.temporal.rolling``
                                      ``.rolling_cumulative_exposure``
- monthly climatology / anomaly / percentile
                                    -> ``foundation.climatology.kernels.*``

Kept local: the ice eccentricity, the Den Hartog stability margin, the
crosswind component and excitation window, the onset gate, the amplitude
and phase-contact risk, the favorability composite and the final index.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from hazard_platform.foundation.climatology import kernels as _climatology_kernels
from hazard_platform.foundation.energy_balance import kernels as _eb_kernels
from hazard_platform.foundation.phase import kernels as _phase_kernels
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


# ===========================================================================
# Section 2 - Ice deposit shape
# ===========================================================================


def ice_eccentricity(
    temperature_c: NDArray[np.float64],
    wind_mps: NDArray[np.float64],
    *,
    glaze_temp_c: float,
    glaze_sigma_c: float,
    wind_reference_mps: float,
) -> NDArray[np.float64]:
    """Asymmetry of the ice deposit, in ``[0, 1]``.

    ``e = exp(-(T - T_glaze)^2 / (2*sigma^2)) * (U / (U + U_ref))``

    This is the term that makes galloping an ice-*shape* problem rather than
    an ice-*mass* problem.

    Wet growth near 0 C runs liquid around the conductor before it freezes
    and builds a thin eccentric crescent on the windward face - a crude
    aerofoil with a steep lift slope. Cold dry growth well below freezing
    rimes up as a thick, nearly symmetric sleeve, which stays
    aerodynamically close to the circular cylinder it started as.

    Wind enters because it takes airflow to bias the deposit to one side at
    all: ice accreting in still air is symmetric whatever the temperature.
    """
    if glaze_sigma_c <= 0:
        raise ValueError("glaze_sigma_c must be positive")
    if wind_reference_mps <= 0:
        raise ValueError("wind_reference_mps must be positive")
    t = np.nan_to_num(
        np.asarray(temperature_c, dtype=np.float64), nan=glaze_temp_c,
    )
    u = np.maximum(
        np.nan_to_num(np.asarray(wind_mps, dtype=np.float64), nan=0.0), 0.0,
    )
    thermal = np.exp(-((t - glaze_temp_c) ** 2) / (2.0 * glaze_sigma_c ** 2))
    bias = u / (u + wind_reference_mps)
    return np.clip(thermal * bias, 0.0, 1.0)


def den_hartog_margin(
    eccentricity: NDArray[np.float64],
    ice_load: NDArray[np.float64],
    *,
    lift_slope_gain: float,
    drag_coefficient: float,
    load_reference: float,
    thickness_symmetry_scale: float,
) -> NDArray[np.float64]:
    """Den Hartog stability margin; **negative means unstable**.

    ``margin = C_D - gain * e * shape(load)``

    The Den Hartog criterion for vertical galloping is
    ``dC_L/dalpha + C_D < 0``: instability when the lift slope is
    sufficiently negative to overcome profile drag. The lift slope here is
    modelled as proportional to the deposit eccentricity and to a *shape*
    factor in ice load,

    ``shape(load) = (load/L_ref) * exp(-load / thickness_symmetry_scale)``,

    which rises then falls. That non-monotonicity is the physical claim:
    you need enough ice to deform the section, but a very thick deposit
    tends toward a symmetric sleeve and loses the lift slope again. So the
    margin is most negative at *moderate* ice, and both a trace and a heavy
    rime load are comparatively stable.

    A model that used ice mass monotonically would rank the heaviest icing
    day as the worst galloping day, which is the wrong answer.
    """
    if lift_slope_gain <= 0:
        raise ValueError("lift_slope_gain must be positive")
    if load_reference <= 0:
        raise ValueError("load_reference must be positive")
    if thickness_symmetry_scale <= 0:
        raise ValueError("thickness_symmetry_scale must be positive")
    e = np.clip(np.asarray(eccentricity, dtype=np.float64), 0.0, 1.0)
    load = np.maximum(
        np.nan_to_num(np.asarray(ice_load, dtype=np.float64), nan=0.0), 0.0,
    )
    shape = (load / load_reference) * np.exp(-load / thickness_symmetry_scale)
    return drag_coefficient - lift_slope_gain * e * shape


def instability(
    margin: NDArray[np.float64], *, scale: float,
) -> NDArray[np.float64]:
    """Convert a Den Hartog margin into a unit-interval instability.

    ``I = sigmoid(-margin / scale)``: a half at neutral stability, rising as
    the margin goes negative. Smooth rather than a hard sign test because
    the inputs are daily aggregates and the real margin varies along the
    span and through the day.
    """
    if scale <= 0:
        raise ValueError("scale must be positive")
    return np.clip(sigmoid(-np.asarray(margin, dtype=np.float64) / scale), 0.0, 1.0)


# ===========================================================================
# Section 3 - Wind excitation
# ===========================================================================


def crosswind_component(
    wind_mps: NDArray[np.float64],
    wind_direction_deg: NDArray[np.float64],
    line_bearing_deg: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Wind component normal to the conductor, in m/s.

    ``U_n = U * |sin(theta_wind - theta_line)|``

    Only the crosswind feeds galloping: a wind blowing along the span does
    not change the angle of attack on the iced section, so an otherwise
    ideal ice deposit in a parallel gale stays stable.
    """
    u = np.maximum(
        np.nan_to_num(np.asarray(wind_mps, dtype=np.float64), nan=0.0), 0.0,
    )
    wind = np.nan_to_num(
        np.asarray(wind_direction_deg, dtype=np.float64), nan=0.0,
    )
    line = np.asarray(line_bearing_deg, dtype=np.float64)
    return u * np.abs(np.sin(np.deg2rad(wind - line)))


def galloping_wind_window(
    crosswind_mps: NDArray[np.float64],
    *,
    low_mps: float,
    high_mps: float,
    edge_sigma_mps: float,
) -> NDArray[np.float64]:
    """Excitation window over crosswind speed, in ``[0, 1]``.

    Unity between ``low_mps`` and ``high_mps``, falling off over
    ``edge_sigma_mps`` outside. Below the band there is too little energy to
    sustain the oscillation against structural damping; above it the section
    is driven out of the unstable angle-of-attack range and the motion
    subsides.

    Note this band sits *higher* than the aeolian band in
    ``hazards.wind_fatigue`` - galloping needs real wind - which is why the
    two ice-free and ice-bearing wind hazards do not co-locate.

    The lower tail is a Gaussian SHIFTED AND RESCALED so that it reaches
    exactly zero at zero crosswind, rather than the bare Gaussian. That
    matters: with a 5 m/s band edge and a 4 m/s width, a bare Gaussian still
    returns ~0.46 at zero crosswind, so a wind blowing exactly along the
    line - or a dead calm - would read as half-excited. There is no
    aerodynamic forcing without a crosswind component, so the window has to
    vanish there, and orientation has to be able to remove the hazard
    outright. The upper tail needs no such treatment; it decays away from a
    real wind speed.
    """
    if edge_sigma_mps <= 0:
        raise ValueError("edge_sigma_mps must be positive")
    if low_mps >= high_mps:
        raise ValueError("low_mps must be below high_mps")
    u = np.maximum(np.asarray(crosswind_mps, dtype=np.float64), 0.0)
    gauss_below = np.exp(-((u - low_mps) ** 2) / (2.0 * edge_sigma_mps ** 2))
    at_zero = np.exp(-(low_mps ** 2) / (2.0 * edge_sigma_mps ** 2))
    below = np.where(
        at_zero < 1.0, (gauss_below - at_zero) / (1.0 - at_zero), gauss_below,
    )
    above = np.exp(-((u - high_mps) ** 2) / (2.0 * edge_sigma_mps ** 2))
    inside = (u >= low_mps) & (u <= high_mps)
    return np.clip(
        np.where(inside, 1.0, np.where(u < low_mps, below, above)), 0.0, 1.0,
    )


# ===========================================================================
# Section 4 - Onset, amplitude and contact
# ===========================================================================


def galloping_onset(
    instability: NDArray[np.float64],
    wind_window: NDArray[np.float64],
    ice_presence: NDArray[np.float64],
    shelter: NDArray[np.float64],
    *,
    shelter_weight: float,
) -> NDArray[np.float64]:
    """Probability-like galloping onset in ``[0, 1]``.

    ``onset = I * W * P_ice * (1 - shelter_weight * shelter)``

    Multiplicative, and that is the model's central structural statement:
    galloping needs an unstable section **and** wind in the band **and** ice
    actually present. Any one missing and there is no galloping, which is
    why galloping events are far rarer than either icing or windstorms and
    why neither parent hazard predicts them on its own.
    """
    if not 0.0 <= shelter_weight <= 1.0:
        raise ValueError("shelter_weight must be in [0, 1]")
    i = np.clip(np.asarray(instability, dtype=np.float64), 0.0, 1.0)
    w = np.clip(np.asarray(wind_window, dtype=np.float64), 0.0, 1.0)
    p = np.clip(np.asarray(ice_presence, dtype=np.float64), 0.0, 1.0)
    sh = np.clip(np.asarray(shelter, dtype=np.float64), 0.0, 1.0)
    return np.clip(i * w * p * (1.0 - shelter_weight * sh), 0.0, 1.0)


def galloping_amplitude(
    onset: NDArray[np.float64],
    span_m: NDArray[np.float64],
    sag_fraction: NDArray[np.float64],
    *,
    amplitude_coefficient: float,
    max_amplitude_m: float,
) -> NDArray[np.float64]:
    """Peak-to-peak mid-span amplitude, in metres.

    ``A = k * onset * L * sqrt(sag_fraction)``, capped.

    Amplitude scales with span because a longer span has lower natural
    frequencies and more stored length to move, and with sag because a
    slacker conductor is freer to swing. Observed single-loop galloping runs
    to several metres on long transmission spans, which is what the cap
    represents.

    The consequence is that instability alone does not rank cells: the same
    onset on a short taut span produces centimetres and on a long slack one
    produces metres.
    """
    if amplitude_coefficient <= 0:
        raise ValueError("amplitude_coefficient must be positive")
    if max_amplitude_m <= 0:
        raise ValueError("max_amplitude_m must be positive")
    o = np.clip(np.asarray(onset, dtype=np.float64), 0.0, 1.0)
    span = np.maximum(np.asarray(span_m, dtype=np.float64), 0.0)
    sag = np.maximum(np.asarray(sag_fraction, dtype=np.float64), 0.0)
    return np.minimum(
        amplitude_coefficient * o * span * np.sqrt(sag), max_amplitude_m,
    )


def phase_contact_risk(
    amplitude_m: NDArray[np.float64],
    phase_spacing_m: NDArray[np.float64],
    *,
    scale_m: float,
) -> NDArray[np.float64]:
    """Risk of phase-to-phase contact in ``[0, 1]``.

    ``R = sigmoid((A - spacing) / scale)``

    Contact is a *spacing* threshold, not an amplitude one. A four-metre
    gallop is harmless on a span with generous phase separation and a
    flashover on a compact one, so amplitude has to be read against the
    geometry it is moving in.
    """
    if scale_m <= 0:
        raise ValueError("scale_m must be positive")
    a = np.maximum(np.asarray(amplitude_m, dtype=np.float64), 0.0)
    spacing = np.maximum(np.asarray(phase_spacing_m, dtype=np.float64), 1e-6)
    return np.clip(sigmoid((a - spacing) / scale_m), 0.0, 1.0)


# ===========================================================================
# Section 5 - Composite and index
# ===========================================================================


def galloping_episode_days(
    onset: NDArray[np.float64], window: int, threshold: float,
) -> NDArray[np.float64]:
    """Trailing count of galloping-onset days over ``window`` days.

    **Partial windows accumulate** rather than returning NaN, which is why
    this is not a plain
    :func:`foundation.temporal.rolling.rolling_exceedance_count`. That
    kernel yields NaN for the first ``window - 1`` samples, and because the
    count feeds the composite index through
    ``HazardIndexConfig.c4_episode``, an undefined count reads as zero
    episodes and the index STEPS UP the day the window first fills - an
    artifact of how much record precedes a day, not of its weather. On a
    30-day window that step is worth several index points.

    The episode count at day 10 of a record is simply the number of those
    ten days that galloped, which is what this returns. Implemented as a
    difference of cumulative sums along the time (last) axis, so it accepts
    panels and matches the foundation kernel exactly once ``t >= window``.
    """
    if window < 1:
        raise ValueError("window must be a positive int")
    arr = np.asarray(onset, dtype=np.float64)
    hits = np.where(np.isnan(arr), 0.0, (arr > threshold).astype(np.float64))
    cumulative = np.cumsum(hits, axis=-1)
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


def galloping_favorability(
    instability: NDArray[np.float64],
    wind_window: NDArray[np.float64],
    ice_presence: NDArray[np.float64],
    *,
    w_instability: float,
    w_wind: float,
    w_ice: float,
) -> NDArray[np.float64]:
    """Daily galloping favorability in ``[0, 1]``.

    A weighted blend of the three conditions, kept **additive** so the
    column reads as "how close was today to galloping weather" even on days
    where one leg was missing entirely. The multiplicative gate lives in
    :func:`galloping_onset`; keeping the two separate means a diagnostic
    that shows near-misses alongside a probability that correctly reads zero.
    """
    total = w_instability + w_wind + w_ice
    if total <= 0:
        raise ValueError("favorability weights must sum to a positive value")
    i = np.clip(np.asarray(instability, dtype=np.float64), 0.0, 1.0)
    w = np.clip(np.asarray(wind_window, dtype=np.float64), 0.0, 1.0)
    p = np.clip(np.asarray(ice_presence, dtype=np.float64), 0.0, 1.0)
    return np.clip(
        (w_instability * i + w_wind * w + w_ice * p) / total, 0.0, 1.0,
    )


def galloping_index(
    contact_risk: NDArray[np.float64],
    onset: NDArray[np.float64],
    amplitude_norm: NDArray[np.float64],
    episode_norm: NDArray[np.float64],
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
    """Composite galloping hazard index in ``[0, 1]``.

    Contact risk carries the most weight - it is the outage mechanism - with
    onset kept separate because a span can be galloping hard without ever
    closing on another phase, and that still loads hardware and structures.
    """
    total = c1 + c2 + c3 + c4 + c5 + c6
    if total <= 0:
        raise ValueError("hazard-index weights must sum to a positive value")

    def _u(x: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.clip(
            np.nan_to_num(np.asarray(x, dtype=np.float64), nan=0.0), 0.0, 1.0,
        )

    z = (
        c1 * _u(contact_risk)
        + c2 * _u(onset)
        + c3 * _u(amplitude_norm)
        + c4 * _u(episode_norm)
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


def near_freezing_support(
    t_mean_c: NDArray[np.float64], *, sigma_c: float,
) -> NDArray[np.float64]:
    """Wrapper around :func:`foundation.phase.kernels.near_freezing_support`."""
    return _phase_kernels.near_freezing_support(t_mean_c, sigma_c=sigma_c)


def wind_shelter(
    wind_exposure_arr: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Wrapper around :func:`foundation.terrain.kernels.wind_shelter`."""
    return _terrain_kernels.wind_shelter(wind_exposure_arr)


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


def chronic_galloping_functional(
    favorability: NDArray[np.float64], kappa: float = 1.5,
) -> NDArray[np.float64]:
    """``D_gallop(x,t) = cumsum(F^kappa)`` for ``tau <= t``.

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
