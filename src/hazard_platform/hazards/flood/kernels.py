"""Pure-numpy kernels for the Flood Support hazard model.

Flood Support is a Phase-E greenfield hazard: it consumes foundation
canonicals from the start and never reimplements shared physics. The
phase partition, the melt energetics, the runoff/infiltration split, the
antecedent-wetness operators, the terrain wetness index, the flow
concentration / ponding proxies, the shallow-groundwater recursion and
every rolling primitive come from `foundation.*`.

Flood-specific physics stays here: the snowpack bucket that turns the
foundation melt *support* into a melt *depth*, the total-water-input
combination, the storm-burst intensity index, the static inundation
susceptibility, the flood-favorability composite and the final index.

Foundation delegations
----------------------

- ``wet_bulb_proxy_stull``          -> ``foundation.phase.kernels.wet_bulb_proxy_stull``
- ``liquid_fraction`` / ``snow_fraction``
                                    -> ``foundation.phase.kernels.*``
- ``liquid_equivalent_precipitation`` / ``snow_water_equivalent_proxy``
                                    -> ``foundation.phase.kernels.*``
- ``rain_on_snow_support``          -> ``foundation.phase.kernels.rain_on_snow_support``
- ``melt_support``                  -> ``foundation.energy_balance.kernels.melt_support``
- ``runoff_coefficient`` / ``surface_runoff`` / ``effective_precipitation``
  / ``actual_infiltration`` / ``storage_capacity``
                                    -> ``foundation.hydrology.kernels.*``
- ``flow_concentration`` / ``ponding_proxy`` / ``shallow_groundwater_proxy``
                                    -> ``foundation.hydrology.kernels.*``
- ``antecedent_precipitation`` / ``wetness_persistence``
                                    -> ``foundation.hydrology.kernels.*``
- ``topographic_wetness_index`` / ``relief_position``
                                    -> ``foundation.terrain.kernels.*``
- ``rolling_sum`` / ``rolling_max`` -> ``foundation.temporal.rolling.*``
- ``chronic_flood_functional``      -> ``foundation.temporal.rolling.rolling_cumulative_exposure``
- monthly climatology / anomaly / percentile
                                    -> ``foundation.climatology.kernels.*``
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from hazard_platform.foundation.climatology import kernels as _climatology_kernels
from hazard_platform.foundation.energy_balance import kernels as _eb_kernels
from hazard_platform.foundation.hydrology import kernels as _hydro_kernels
from hazard_platform.foundation.numerics import kernels as _numerics_kernels
from hazard_platform.foundation.phase import kernels as _phase_kernels
from hazard_platform.foundation.temporal import rolling as _temporal_rolling
from hazard_platform.foundation.terrain import kernels as _terrain_kernels

# ===========================================================================
# Section 1 - Validation
# ===========================================================================


def validate_range(
    x: NDArray[np.float64], lo: float, hi: float,
) -> NDArray[np.float64]:
    """Coerce values outside ``[lo, hi]`` to NaN."""
    out = np.asarray(x, dtype=np.float64).copy()
    mask = (out < lo) | (out > hi)
    out[mask] = np.nan
    return out


def sigmoid(z: NDArray[np.float64]) -> NDArray[np.float64]:
    """Logistic sigmoid, clipped to +-500.

    Wrapper around :func:`foundation.numerics.kernels.logistic`. This hazard
    shipped with the simple form, which is NOT bitwise equal to the two-branch
    ``logistic_stable`` the other six use, so the delegation target is not
    interchangeable.
    """
    return _numerics_kernels.logistic(z)


# ===========================================================================
# Section 2 - Precipitation phase (foundation delegates)
# ===========================================================================


def wet_bulb_proxy(
    t_air_c: NDArray[np.float64], rh_pct: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Wrapper around :func:`foundation.phase.kernels.wet_bulb_proxy_stull`."""
    return _phase_kernels.wet_bulb_proxy_stull(
        np.asarray(t_air_c, dtype=np.float64),
        np.asarray(rh_pct, dtype=np.float64),
    )


def liquid_fraction(
    t_wetbulb_c: NDArray[np.float64], *, t_phase_c: float, slope: float,
) -> NDArray[np.float64]:
    """Wrapper around :func:`foundation.phase.kernels.liquid_fraction`."""
    return _phase_kernels.liquid_fraction(
        np.asarray(t_wetbulb_c, dtype=np.float64),
        t_phase_c=t_phase_c, slope=slope,
    )


def snow_fraction(f_liq: NDArray[np.float64]) -> NDArray[np.float64]:
    """Wrapper around :func:`foundation.phase.kernels.snow_fraction`."""
    return _phase_kernels.snow_fraction(np.asarray(f_liq, dtype=np.float64))


def liquid_precipitation(
    precip_mm: NDArray[np.float64], f_liq: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Wrapper around :func:`foundation.phase.kernels.liquid_equivalent_precipitation`."""
    return _phase_kernels.liquid_equivalent_precipitation(
        np.asarray(precip_mm, dtype=np.float64),
        np.asarray(f_liq, dtype=np.float64),
    )


def snowfall_swe(
    precip_mm: NDArray[np.float64], f_snow: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Wrapper around :func:`foundation.phase.kernels.snow_water_equivalent_proxy`."""
    return _phase_kernels.snow_water_equivalent_proxy(
        np.asarray(precip_mm, dtype=np.float64),
        np.asarray(f_snow, dtype=np.float64),
    )


def rain_on_snow_support(
    f_liq: NDArray[np.float64], snow_state: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Wrapper around :func:`foundation.phase.kernels.rain_on_snow_support`."""
    return _phase_kernels.rain_on_snow_support(
        np.asarray(f_liq, dtype=np.float64),
        np.asarray(snow_state, dtype=np.float64),
    )


# ===========================================================================
# Section 3 - Melt energetics (foundation delegate) + snowpack bucket (local)
# ===========================================================================


def melt_support(
    t_surface_c: NDArray[np.float64],
    *,
    radiation_norm: NDArray[np.float64],
    temp_scale_c: float,
    rad_weight: float,
) -> NDArray[np.float64]:
    """Wrapper around :func:`foundation.energy_balance.kernels.melt_support`."""
    return _eb_kernels.melt_support(
        np.asarray(t_surface_c, dtype=np.float64),
        radiation_norm=np.asarray(radiation_norm, dtype=np.float64),
        temp_scale_c=temp_scale_c, rad_weight=rad_weight,
    )


def snowpack_balance(
    snowfall_swe_mm: NDArray[np.float64],
    melt_support_series: NDArray[np.float64],
    *,
    max_melt_rate_mm_day: float,
    initial_swe_mm: float = 0.0,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Sequential snowpack bucket turning melt *support* into melt *depth*.

    The foundation melt kernel returns a unit-interval energetic support,
    not a depth. Flood needs the actual meltwater volume reaching the
    surface, so this walks the series forward:

    ``SWE_avail(t) = SWE(t) + snowfall(t)``
    ``M(t)         = min(melt_support(t) * max_melt_rate, SWE_avail(t))``
    ``SWE(t+1)     = SWE_avail(t) - M(t)``

    Mass is conserved by construction: melt never exceeds available SWE
    and the pack never goes negative.

    Args:
        snowfall_swe_mm: Daily new snow water equivalent (mm).
        melt_support_series: Unit-interval melt support per day.
        max_melt_rate_mm_day: Melt depth (mm) at full support.
        initial_swe_mm: Pack at the start of the series.

    Accepts a 1-D series or a ``(n_cells, n_days)`` panel with time on
    the last axis; the recursion is over time only, so a panel advances
    every cell's pack together in one pass per day.

    Args (continued):
        snowfall_swe_mm: ``(..., n_days)`` daily new snow water equivalent.
        melt_support_series: ``(..., n_days)`` unit-interval melt support.

    Returns:
        ``(swe_start_of_day_mm, melt_mm)`` - the pack *before* the day's
        snowfall is added, and the melt depth released that day, both
        shaped like the input.
    """
    if max_melt_rate_mm_day < 0:
        raise ValueError("max_melt_rate_mm_day must be non-negative")
    snow = np.maximum(
        np.nan_to_num(np.asarray(snowfall_swe_mm, dtype=np.float64), nan=0.0), 0.0,
    )
    support = np.clip(
        np.nan_to_num(np.asarray(melt_support_series, dtype=np.float64), nan=0.0),
        0.0, 1.0,
    )
    n = snow.shape[-1]
    swe_start = np.zeros_like(snow)
    melt = np.zeros_like(snow)
    swe = np.full(snow.shape[:-1], max(float(initial_swe_mm), 0.0), dtype=np.float64)
    for i in range(n):
        swe_start[..., i] = swe
        available = swe + snow[..., i]
        m = np.minimum(support[..., i] * max_melt_rate_mm_day, available)
        melt[..., i] = m
        swe = available - m
    return swe_start, melt


def snow_state_indicator(
    swe_mm: NDArray[np.float64], *, swe_reference_mm: float,
) -> NDArray[np.float64]:
    """Unit-interval snow-on-ground indicator ``min(SWE / SWE_ref, 1)``.

    Feeds the foundation rain-on-snow support, which expects a
    ``[0, 1]`` antecedent snow state rather than a depth.
    """
    if swe_reference_mm <= 0:
        raise ValueError("swe_reference_mm must be positive")
    return np.clip(
        np.asarray(swe_mm, dtype=np.float64) / swe_reference_mm, 0.0, 1.0,
    )


def total_water_input(
    liquid_precip_mm: NDArray[np.float64],
    melt_mm: NDArray[np.float64],
) -> NDArray[np.float64]:
    """``W = P_liq + M`` (mm) - the water actually arriving at the surface.

    This is the flood-relevant forcing: rain-only models under-predict
    spring and rain-on-snow events because they ignore the melt term.
    """
    return np.maximum(
        np.nan_to_num(np.asarray(liquid_precip_mm, dtype=np.float64), nan=0.0)
        + np.nan_to_num(np.asarray(melt_mm, dtype=np.float64), nan=0.0),
        0.0,
    )


# ===========================================================================
# Section 4 - Runoff generation (foundation delegates)
# ===========================================================================


def storage_capacity(awc_mm: NDArray[np.float64]) -> NDArray[np.float64]:
    """Wrapper around :func:`foundation.hydrology.kernels.storage_capacity`."""
    return _hydro_kernels.storage_capacity(np.asarray(awc_mm, dtype=np.float64))


def infiltration_capacity_from_hsg(
    hsg: NDArray[np.str_],
    *,
    hsg_to_value: dict[str, float],
    default: float,
) -> NDArray[np.float64]:
    """Wrapper around :func:`foundation.hydrology.kernels.infiltration_capacity_from_hsg`."""
    return _hydro_kernels.infiltration_capacity_from_hsg(
        hsg, hsg_to_value=hsg_to_value, default=default,
    )


def runoff_coefficient(
    *,
    hsg: NDArray[np.str_],
    slope_deg: NDArray[np.float64],
    saturation: NDArray[np.float64],
    hsg_to_base: dict[str, float],
    base_default: float,
    slope_factor: float,
    saturation_factor: float,
) -> NDArray[np.float64]:
    """Wrapper around :func:`foundation.hydrology.kernels.runoff_coefficient`."""
    return _hydro_kernels.runoff_coefficient(
        hsg=hsg,
        slope_deg=np.asarray(slope_deg, dtype=np.float64),
        saturation=np.asarray(saturation, dtype=np.float64),
        hsg_to_base=hsg_to_base,
        base_default=base_default,
        slope_factor=slope_factor,
        saturation_factor=saturation_factor,
    )


def surface_runoff(
    water_input_mm: NDArray[np.float64], runoff_coef: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Wrapper around :func:`foundation.hydrology.kernels.surface_runoff`.

    Note the flood model passes **total water input** (rain + melt), not
    raw precipitation - that is the whole point of the melt coupling.
    """
    return _hydro_kernels.surface_runoff(
        np.asarray(water_input_mm, dtype=np.float64),
        np.asarray(runoff_coef, dtype=np.float64),
    )


def effective_precipitation(
    water_input_mm: NDArray[np.float64], runoff_mm: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Wrapper around :func:`foundation.hydrology.kernels.effective_precipitation`."""
    return _hydro_kernels.effective_precipitation(
        np.asarray(water_input_mm, dtype=np.float64),
        np.asarray(runoff_mm, dtype=np.float64),
    )


def actual_infiltration(
    *,
    p_eff_mm: NDArray[np.float64],
    i_cap_mm: NDArray[np.float64],
    capacity_remaining_mm: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Wrapper around :func:`foundation.hydrology.kernels.actual_infiltration`."""
    return _hydro_kernels.actual_infiltration(
        p_eff_mm=np.asarray(p_eff_mm, dtype=np.float64),
        i_cap_mm=np.asarray(i_cap_mm, dtype=np.float64),
        capacity_remaining_mm=np.asarray(capacity_remaining_mm, dtype=np.float64),
    )


def drainage_above_field_capacity(
    storage_mm: NDArray[np.float64],
    *,
    field_capacity_mm: NDArray[np.float64],
    k_drain: float,
) -> NDArray[np.float64]:
    """Wrapper around :func:`foundation.hydrology.kernels.drainage_above_field_capacity`."""
    return _hydro_kernels.drainage_above_field_capacity(
        np.asarray(storage_mm, dtype=np.float64),
        field_capacity_mm=np.asarray(field_capacity_mm, dtype=np.float64),
        k_drain=k_drain,
    )


def actual_evapotranspiration(
    et0_mm: NDArray[np.float64], saturation: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Wrapper around :func:`foundation.hydrology.kernels.actual_evapotranspiration`."""
    return _hydro_kernels.actual_evapotranspiration(
        np.asarray(et0_mm, dtype=np.float64),
        np.asarray(saturation, dtype=np.float64),
    )


def reference_et_hargreaves(
    t_mean_c: NDArray[np.float64],
    t_min_c: NDArray[np.float64],
    t_max_c: NDArray[np.float64],
    ra_mj_m2_day: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Wrapper around :func:`foundation.energy_balance.kernels.reference_et_hargreaves`."""
    return _eb_kernels.reference_et_hargreaves(
        t_mean_c=np.asarray(t_mean_c, dtype=np.float64),
        t_min_c=np.asarray(t_min_c, dtype=np.float64),
        t_max_c=np.asarray(t_max_c, dtype=np.float64),
        extraterrestrial_radiation_mj_m2_day=np.asarray(
            ra_mj_m2_day, dtype=np.float64,
        ),
    )


def infiltration_excess(
    p_eff_mm: NDArray[np.float64], infiltration_mm: NDArray[np.float64],
) -> NDArray[np.float64]:
    """``R_excess = max(0, P_eff - I)`` (mm) - the saturation/capacity overflow.

    Local because it is the flood-side complement of the foundation
    infiltration kernel: whatever cannot enter the soil column joins the
    surface water that drives inundation.
    """
    return np.maximum(
        np.asarray(p_eff_mm, dtype=np.float64)
        - np.asarray(infiltration_mm, dtype=np.float64),
        0.0,
    )


def total_runoff(
    surface_runoff_mm: NDArray[np.float64],
    infiltration_excess_mm: NDArray[np.float64],
) -> NDArray[np.float64]:
    """``R_total = R_surface + R_excess`` (mm).

    Combines the Hortonian (coefficient-driven) and saturation-excess
    (capacity-driven) generation mechanisms into the depth that is
    routed downslope.
    """
    return np.maximum(
        np.nan_to_num(np.asarray(surface_runoff_mm, dtype=np.float64), nan=0.0)
        + np.nan_to_num(np.asarray(infiltration_excess_mm, dtype=np.float64), nan=0.0),
        0.0,
    )


# ===========================================================================
# Section 5 - Antecedent wetness (foundation delegates)
# ===========================================================================


def antecedent_precipitation(
    precip_mm: NDArray[np.float64], window: int,
) -> NDArray[np.float64]:
    """Wrapper around :func:`foundation.hydrology.kernels.antecedent_precipitation`."""
    return _hydro_kernels.antecedent_precipitation_partial(
        np.asarray(precip_mm, dtype=np.float64), window=window,
    )


def wetness_persistence(
    saturation: NDArray[np.float64], window: int,
) -> NDArray[np.float64]:
    """Wrapper around :func:`foundation.hydrology.kernels.wetness_persistence`."""
    return _hydro_kernels.wetness_persistence_partial(
        np.asarray(saturation, dtype=np.float64), window=window,
    )


def antecedent_wetness_index(
    antecedent_p_mm: NDArray[np.float64],
    saturation_persistence: NDArray[np.float64],
    *,
    saturating_precip_mm: float,
    w_precip: float,
    w_saturation: float,
) -> NDArray[np.float64]:
    """``[0, 1]`` pre-storm catchment wetness.

    Blends a bounded antecedent-precipitation term with the foundation
    saturation persistence. A catchment that is already wet converts a
    far larger share of the next storm into runoff, which is why this
    enters the composite separately from the storm term itself.
    """
    denom = max(saturating_precip_mm, 1e-6)
    ap_n = np.clip(
        np.nan_to_num(np.asarray(antecedent_p_mm, dtype=np.float64), nan=0.0) / denom,
        0.0, 1.0,
    )
    sat_n = np.clip(
        np.nan_to_num(
            np.asarray(saturation_persistence, dtype=np.float64), nan=0.0,
        ),
        0.0, 1.0,
    )
    w_sum = max(w_precip + w_saturation, 1e-10)
    return np.clip(
        (w_precip * ap_n + w_saturation * sat_n) / w_sum, 0.0, 1.0,
    )


# ===========================================================================
# Section 6 - Terrain routing (foundation delegates)
# ===========================================================================


def topographic_wetness_index(
    flow_accumulation: NDArray[np.float64],
    slope_deg: NDArray[np.float64],
    epsilon: float,
) -> NDArray[np.float64]:
    """Wrapper around :func:`foundation.terrain.kernels.topographic_wetness_index`."""
    return _terrain_kernels.topographic_wetness_index(
        np.asarray(flow_accumulation, dtype=np.float64),
        np.asarray(slope_deg, dtype=np.float64),
        epsilon,
    )


def relief_position(
    elevation_m: NDArray[np.float64],
    reference_elevation_m: float | NDArray[np.float64],
    half_range_m: float,
) -> NDArray[np.float64]:
    """Wrapper around :func:`foundation.terrain.kernels.relief_position`."""
    return _terrain_kernels.relief_position(
        np.asarray(elevation_m, dtype=np.float64),
        reference_elevation_m,
        half_range_m,
    )


def flow_concentration(
    runoff_mm: NDArray[np.float64], flow_accumulation: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Wrapper around :func:`foundation.hydrology.kernels.flow_concentration`."""
    return _hydro_kernels.flow_concentration(
        np.asarray(runoff_mm, dtype=np.float64),
        np.asarray(flow_accumulation, dtype=np.float64),
    )


def ponding_proxy(
    *,
    flow_concentration_mm: NDArray[np.float64],
    slope_deg: NDArray[np.float64],
    twi: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Wrapper around :func:`foundation.hydrology.kernels.ponding_proxy`."""
    return _hydro_kernels.ponding_proxy(
        flow_concentration_mm=np.asarray(flow_concentration_mm, dtype=np.float64),
        slope_deg=np.asarray(slope_deg, dtype=np.float64),
        twi=np.asarray(twi, dtype=np.float64),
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
        np.asarray(gw_prev, dtype=np.float64),
        saturation=np.asarray(saturation, dtype=np.float64),
        drainage_mm=np.asarray(drainage_mm, dtype=np.float64),
        twi=np.asarray(twi, dtype=np.float64),
        alpha=alpha,
    )


def groundwater_series(
    saturation: NDArray[np.float64],
    drainage_mm: NDArray[np.float64],
    twi: NDArray[np.float64],
    *,
    alpha: float,
    initial: float = 0.0,
) -> NDArray[np.float64]:
    """Roll the foundation groundwater recursion forward over a series.

    The foundation kernel is a single-step AR(1)-style update; flood
    needs the trajectory, so this drives it day by day. Elementwise
    equivalence with the foundation kernel is pinned by the delegation
    tests.

    Accepts a 1-D series or a ``(n_cells, n_days)`` panel with time on
    the last axis. The recursion is over time only, so each day's step
    advances every cell at once.
    """
    sat = np.nan_to_num(np.asarray(saturation, dtype=np.float64), nan=0.0)
    drain = np.nan_to_num(np.asarray(drainage_mm, dtype=np.float64), nan=0.0)
    twi_arr = np.nan_to_num(np.asarray(twi, dtype=np.float64), nan=0.0)
    n = sat.shape[-1]
    out = np.zeros_like(sat)
    gw = np.full(sat.shape[:-1], float(initial), dtype=np.float64)
    for i in range(n):
        gw = shallow_groundwater_proxy(
            gw,
            saturation=sat[..., i],
            drainage_mm=drain[..., i],
            twi=twi_arr[..., i],
            alpha=alpha,
        )
        out[..., i] = gw
    return out


# ===========================================================================
# Section 7 - Storm burst intensity (local)
# ===========================================================================


def rolling_water_input(
    water_input_mm: NDArray[np.float64], window: int,
) -> NDArray[np.float64]:
    """Trailing windowed sum of total water input (mm), PARTIAL windows.

    Thin wrapper around
    :func:`foundation.temporal.rolling.rolling_sum_partial`. The multi-
    duration burst screen reads these totals, so the plain form left the
    3- and 7-day burst signals undefined for the first days of a record.
    """
    return _temporal_rolling.rolling_sum_partial(
        np.asarray(water_input_mm, dtype=np.float64), window=window,
    )


def burst_intensity(
    windowed_totals: list[NDArray[np.float64]],
    thresholds_mm: list[float] | list[NDArray[np.float64]],
) -> NDArray[np.float64]:
    """``[0, 1]`` multi-duration storm-burst index.

    Flooding is a duration-dependent phenomenon: a 60 mm day and a 200 mm
    week are both flood-relevant but neither dominates the other. This
    normalizes each accumulation window against its own flood-relevant
    threshold and takes the **maximum** across windows, so the worst
    duration governs - the standard depth-duration screening logic.

    Args:
        windowed_totals: One rolling-sum series per duration. Each entry
            is a 1-D series or a ``(n_cells, n_days)`` panel.
        thresholds_mm: Flood-relevant accumulation per duration; must be
            the same length as ``windowed_totals``. Each entry is either
            a scalar depth or an array broadcastable against its series -
            for a panel, pass shape ``(n_cells, 1)`` to give every cell
            its own depth-duration-frequency threshold.

    Returns:
        Unit-interval index; 1.0 when any window reaches its threshold.
    """
    if len(windowed_totals) != len(thresholds_mm):
        raise ValueError("windowed_totals and thresholds_mm must be the same length")
    if not windowed_totals:
        raise ValueError("at least one duration window is required")
    scaled = []
    for series, thresh in zip(windowed_totals, thresholds_mm, strict=True):
        denom = np.maximum(np.asarray(thresh, dtype=np.float64), 1e-6)
        arr = np.nan_to_num(np.asarray(series, dtype=np.float64), nan=0.0)
        scaled.append(np.clip(arr / denom, 0.0, 1.0))
    return np.max(np.stack(scaled, axis=0), axis=0)


def peak_water_input(
    water_input_mm: NDArray[np.float64], window: int,
) -> NDArray[np.float64]:
    """Trailing windowed maximum daily water input (mm), PARTIAL windows.

    Thin wrapper around
    :func:`foundation.temporal.rolling.rolling_max_partial`. At the first
    sample the running maximum is that sample, which is the honest answer.
    """
    return _temporal_rolling.rolling_max_partial(
        np.asarray(water_input_mm, dtype=np.float64), window=window,
    )


# ===========================================================================
# Section 8 - Static inundation susceptibility (local)
# ===========================================================================


def inundation_susceptibility(
    twi: NDArray[np.float64],
    relief: NDArray[np.float64],
    slope_deg: NDArray[np.float64],
    *,
    twi_reference: float,
    slope_reference_deg: float,
    w_twi: float,
    w_relief: float,
    w_slope: float,
) -> NDArray[np.float64]:
    """Static ``[0, 1]`` terrain predisposition to standing water.

    Three terrain signals, all oriented so larger means more flood-prone:

    - high TWI (large upslope area, gentle local gradient),
    - **low** relief position - ``relief`` is the foundation signed
      ``[-1, 1]`` elevation anomaly, so it is flipped to ``(1 - r) / 2``;
      valley bottoms score 1 and ridges score 0,
    - **gentle** slope, which lets water sit rather than shed.

    This is the time-invariant half of the hazard; the dynamic storm and
    wetness terms multiply against it in the favorability composite.
    """
    twi_n = np.clip(
        np.nan_to_num(np.asarray(twi, dtype=np.float64), nan=0.0)
        / max(twi_reference, 1e-6),
        0.0, 1.0,
    )
    relief_n = np.clip(
        (1.0 - np.clip(
            np.nan_to_num(np.asarray(relief, dtype=np.float64), nan=0.0), -1.0, 1.0,
        )) / 2.0,
        0.0, 1.0,
    )
    slope_n = np.clip(
        1.0 - np.maximum(
            np.nan_to_num(np.asarray(slope_deg, dtype=np.float64), nan=0.0), 0.0,
        ) / max(slope_reference_deg, 1e-6),
        0.0, 1.0,
    )
    w_sum = max(w_twi + w_relief + w_slope, 1e-10)
    return np.clip(
        (w_twi * twi_n + w_relief * relief_n + w_slope * slope_n) / w_sum, 0.0, 1.0,
    )


# ===========================================================================
# Section 9 - Flood favorability composite (local)
# ===========================================================================


def rain_on_snow_amplification(
    ros_support: NDArray[np.float64], *, max_amplification: float,
) -> NDArray[np.float64]:
    """Multiplicative factor in ``[1, 1 + max_amplification]``.

    Rain falling on an existing pack both adds its own water and
    liberates stored SWE while the snow itself blocks infiltration. The
    melt term already carries the extra volume; this factor captures the
    reduced infiltration capacity that makes such events convert to
    runoff far more efficiently than the volume alone implies.
    """
    if max_amplification < 0:
        raise ValueError("max_amplification must be non-negative")
    ros = np.clip(
        np.nan_to_num(np.asarray(ros_support, dtype=np.float64), nan=0.0), 0.0, 1.0,
    )
    return 1.0 + max_amplification * ros


def flood_favorability(
    burst: NDArray[np.float64],
    antecedent_wetness: NDArray[np.float64],
    susceptibility: NDArray[np.float64],
    *,
    w_burst: float,
    w_antecedent: float,
    w_susceptibility: float,
) -> NDArray[np.float64]:
    """Weighted composite of the three flood preconditions, in ``[0, 1]``.

    Storm forcing, antecedent wetness and terrain predisposition. Kept
    separate from the final index so the chronic functional and the
    climatology block have a single clean daily intensity to operate on.
    """
    def safe(a: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.clip(np.nan_to_num(np.asarray(a, dtype=np.float64), nan=0.0), 0.0, 1.0)

    w_sum = max(w_burst + w_antecedent + w_susceptibility, 1e-10)
    z = (
        w_burst * safe(burst)
        + w_antecedent * safe(antecedent_wetness)
        + w_susceptibility * safe(susceptibility)
    ) / w_sum
    return np.clip(z, 0.0, 1.0)


# ===========================================================================
# Section 10 - Chronic exposure (foundation delegate)
# ===========================================================================


def chronic_flood_functional(
    daily_intensity: NDArray[np.float64], *, kappa: float,
) -> NDArray[np.float64]:
    """``D_flood(t) = cumsum(intensity^kappa)`` via foundation.

    Negative inputs are pre-clipped to 0 so the fractional exponent
    stays real-valued.
    """
    arr = np.maximum(
        np.nan_to_num(np.asarray(daily_intensity, dtype=np.float64), nan=0.0), 0.0,
    )
    return _temporal_rolling.rolling_cumulative_exposure(arr, exponent=kappa)


# ===========================================================================
# Section 11 - Local climatology + anomaly + percentile (delegates)
# ===========================================================================


def monthly_climatology(
    values: NDArray[np.float64], months: NDArray[np.int32],
) -> dict[int, float]:
    """Wrapper around :func:`foundation.climatology.kernels.monthly_climatology_dict`."""
    return _climatology_kernels.monthly_climatology_dict(values, months)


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
    """Wrapper around :func:`foundation.climatology.kernels.empirical_percentile_rank_100`."""
    return _climatology_kernels.empirical_percentile_rank_100(values)


def monthly_climatology_panel(
    values: NDArray[np.float64], months: NDArray[np.int32],
) -> NDArray[np.float64]:
    """Wrapper around :func:`foundation.climatology.kernels.monthly_climatology_panel`."""
    return _climatology_kernels.monthly_climatology_panel(values, months)


def monthly_climatology_series_panel(
    climatology: NDArray[np.float64], months: NDArray[np.int32],
) -> NDArray[np.float64]:
    """Wrapper around :func:`foundation.climatology.kernels.monthly_climatology_series_panel`."""
    return _climatology_kernels.monthly_climatology_series_panel(climatology, months)


def anomaly_panel(
    values: NDArray[np.float64],
    months: NDArray[np.int32],
    climatology: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Wrapper around :func:`foundation.climatology.kernels.anomaly_from_panel`."""
    return _climatology_kernels.anomaly_from_panel(values, months, climatology)


def empirical_percentile_rank_panel(
    values: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Wrapper around the foundation kernel.

    See :func:`foundation.climatology.kernels.empirical_percentile_rank_100_panel`.
    """
    return _climatology_kernels.empirical_percentile_rank_100_panel(values)


# ===========================================================================
# Section 12 - Normalization + composite hazard index
# ===========================================================================


def min_max_normalize(x: NDArray[np.float64]) -> NDArray[np.float64]:
    """Domain-wide min-max normalization to [0, 1].

    Wrapper around :func:`foundation.numerics.kernels.min_max_normalize`.
    """
    return _numerics_kernels.min_max_normalize(x)


def flood_hazard_index(
    runoff_n: NDArray[np.float64],
    burst_n: NDArray[np.float64],
    antecedent_n: NDArray[np.float64],
    susceptibility_n: NDArray[np.float64],
    ponding_n: NDArray[np.float64],
    groundwater_n: NDArray[np.float64],
    *,
    ros_amplification: NDArray[np.float64],
    w_runoff: float,
    w_burst: float,
    w_antecedent: float,
    w_susceptibility: float,
    w_ponding: float,
    w_groundwater: float,
    scale: float,
    center: float,
) -> NDArray[np.float64]:
    """Composite flood hazard index in ``[0, 1]``.

    ``H = sigmoid(scale * (A * z - center))`` where ``z`` is the weighted
    sum of the six normalized components and ``A`` is the rain-on-snow
    amplification factor. Weights are renormalized to sum to 1, so the
    pre-amplification ``z`` stays in ``[0, 1]``.
    """
    def safe(a: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.nan_to_num(np.asarray(a, dtype=np.float64), nan=0.0)

    weights = np.array([
        w_runoff, w_burst, w_antecedent,
        w_susceptibility, w_ponding, w_groundwater,
    ], dtype=np.float64)
    w_sum = max(float(np.sum(weights)), 1e-10)
    w = weights / w_sum
    z = (
        w[0] * safe(runoff_n)
        + w[1] * safe(burst_n)
        + w[2] * safe(antecedent_n)
        + w[3] * safe(susceptibility_n)
        + w[4] * safe(ponding_n)
        + w[5] * safe(groundwater_n)
    )
    amplified = z * np.maximum(safe(ros_amplification), 1.0)
    return sigmoid(scale * (amplified - center))
