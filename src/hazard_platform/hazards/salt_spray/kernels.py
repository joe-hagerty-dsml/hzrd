"""Pure-numpy kernels for the Salt Spray / Marine Aerosol hazard model.

Salt Spray is a Phase-E greenfield hazard and a **support** model: it
consumes the Wind hazard's gold output alongside foundation canonicals,
and it *produces* a chloride deposition field in the units Atmospheric
Corrosion already consumes.

What this adds over what already existed
----------------------------------------

The platform already had a salt-spray term:
``features.corrosion_support.marine_support_builder.compute_salt_spray``
is ``exp(-lambda * distance_to_coast)``. That is a static geometric
decay - a function of where a cell is and nothing else. It says a coastal
cell is equally exposed on every day of the year.

This model supplies the dynamics that form cannot express:

**Generation is violently nonlinear in wind.** Sea-salt aerosol comes off
whitecaps, and whitecap coverage scales roughly as ``U^3.4`` (Monahan &
O'Muircheartaigh). Doubling the wind multiplies the source by more than
ten. A distance-only model treats a calm day and a gale identically.

**Onshore direction gates everything.** Salt only arrives if the wind
blows from the sea. A gale blowing *offshore* delivers nothing at all, so
the damaging condition is the *coincidence* of strong wind and an onshore
bearing - not either one alone, and certainly not proximity alone. This is
the single biggest reason distance-to-coast is a weak predictor of
observed insulator contamination.

**Rain both delivers and cleans, so the worst case is in the middle.**
Light rain scavenges aerosol out of the air onto surfaces and keeps those
surfaces wet, which is exactly the state that flashes over and corrodes.
Heavy rain washes the accumulated salt off. Net surface load therefore
peaks at *moderate* rainfall (:func:`washoff_efficiency`), and a long dry
spell after an onshore blow is more dangerous than the storm itself. A
monotone "more rain is worse" or "more rain is better" reading both get
this wrong.

Foundation delegations
----------------------

- ``coastal_exposure``              -> ``foundation.terrain.kernels``
                                       ``.coastal_exposure``
- ``wind_exposure`` / ``wind_shelter``
                                    -> ``foundation.terrain.kernels.*``
- ``open_water_fraction_from_nlcd`` -> ``foundation.terrain.kernels.*``
- ``wetness_indicator`` / ``time_of_wetness`` / ``surface_retention``
  / ``drying_rate_proxy``           -> ``foundation.moisture.kernels.*``
- ``mean_temperature``              -> ``foundation.energy_balance.kernels.*``
- ``rolling_sum`` / ``rolling_mean`` / ``rolling_max``
  / ``rolling_exceedance_count``    -> ``foundation.temporal.rolling.*``
- ``chronic_salt_functional``       -> ``foundation.temporal.rolling``
                                       ``.rolling_cumulative_exposure``
- monthly climatology / anomaly / percentile
                                    -> ``foundation.climatology.kernels.*``

- ``onshore_alignment``             -> ``foundation.terrain.kernels``
                                       ``.onshore_alignment`` (shared with
                                       the wind hazard's coastal gate)

Salt-spray-specific physics kept local: the whitecap source function, the
wind-stretched inland transport, the dry/wet deposition split, the washoff
efficiency, the surface salt-load recursion, the favorability composite and
the final hazard index.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from hazard_platform.foundation.climatology import kernels as _climatology_kernels
from hazard_platform.foundation.energy_balance import kernels as _eb_kernels
from hazard_platform.foundation.moisture import kernels as _moisture_kernels
from hazard_platform.foundation.numerics import kernels as _numerics_kernels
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
# Section 2 - Aerosol generation
# ===========================================================================


def whitecap_fraction(
    wind_mps: NDArray[np.float64],
    *,
    coefficient: float,
    exponent: float,
    threshold_mps: float,
) -> NDArray[np.float64]:
    """Whitecap-covered fraction of the sea surface, in ``[0, 1]``.

    ``W = coefficient * max(U - U_0, 0) ** exponent``

    The Monahan & O'Muircheartaigh form, with a threshold below which
    whitecaps do not form at all (around 3-4 m/s). The exponent near 3.4
    is what matters: sea-salt production is violently nonlinear in wind
    speed, so the few windiest days of a season dominate a cell's annual
    salt budget. A model linear in wind - or one that ignores wind, as a
    pure distance decay does - cannot reproduce that concentration of
    exposure into a handful of events.
    """
    if coefficient <= 0:
        raise ValueError("coefficient must be positive")
    if exponent <= 0:
        raise ValueError("exponent must be positive")
    u = np.nan_to_num(np.asarray(wind_mps, dtype=np.float64), nan=0.0)
    excess = np.maximum(u - threshold_mps, 0.0)
    return np.clip(coefficient * excess ** exponent, 0.0, 1.0)


def onshore_alignment(
    wind_direction_deg: NDArray[np.float64],
    coast_bearing_deg: NDArray[np.float64],
    *,
    exponent: float,
) -> NDArray[np.float64]:
    """Fraction of the wind that is blowing from the sea, in ``[0, 1]``.

    ``A = max(cos(theta_wind - theta_coast), 0) ** exponent``

    ``wind_direction_deg`` follows the meteorological convention - the
    bearing the wind blows *from*. ``coast_bearing_deg`` is the bearing
    from the cell *to* the nearest coast. When the two agree the wind is
    arriving off the water and carrying salt inland; when they oppose, the
    air has come over land and carries none.

    This gate is the model's most consequential departure from a
    distance-only exposure. It makes salt delivery an *intersection* of
    two conditions rather than a property of location: a gale blowing
    offshore delivers nothing, and a sheltered cell on a windward shore
    can out-accumulate an exposed one on a lee shore. ``exponent`` above 1
    narrows the acceptance lobe, reflecting that aerosol transport is
    concentrated in the downwind sector rather than spread over a
    half-plane.

    Delegates to :func:`foundation.terrain.kernels.onshore_alignment`. The
    wind hazard needs the same geometry to gate its coastal amplification,
    and a second copy is how this codebase acquired four divergent
    sigmoids; verified bitwise identical to the previous local body before
    the delegation was made.

    Note what does NOT transfer with the geometry. Here a zero is a hard
    zero - an offshore gale delivers no salt. In the wind hazard it must
    not be, because an offshore gale is still a gale; there the alignment
    scales the coastal AMPLIFICATION, which falls to 1.0 and never to
    zero.
    """
    return _terrain_kernels.onshore_alignment(
        wind_direction_deg, coast_bearing_deg, exponent=exponent,
    )


def source_strength(
    whitecap: NDArray[np.float64],
    alignment: NDArray[np.float64],
    upwind_water_fraction: NDArray[np.float64],
    *,
    fetch_km: NDArray[np.float64],
    fetch_reference_km: float,
    whitecap_reference: float,
) -> NDArray[np.float64]:
    """Airborne salt source reaching the cell's upwind edge, in ``[0, 1]``.

    ``S = min(W / W_ref, 1) * A * owf * min(fetch / fetch_ref, 1)``

    All four factors are necessary, so the product form is the physical
    statement: whitecaps need wind, the aerosol needs an onshore path,
    there has to be water upwind to generate it, and a short fetch limits
    how much the wind has had a chance to raise.

    ``upwind_water_fraction`` IS NOT THE CELL'S OWN WATER. It was - the
    NLCD class-11 share of the hexagon - and because this factor is
    NECESSARY, every cell without a pond inside it generated no sea salt
    whatever: 73.3 % of 60 real Rhode Island cells, including one 1.67 km
    from the coast with 80 km of fetch, and with them every downstream
    column exactly zero (concentration, all three fluxes, surface load,
    ESDD, every chloride, flashover risk). This term is evaluated AT THE
    COAST - the inland attenuation is ``airborne_concentration``'s
    ``exp(-d / L)`` - so it must carry no distance dependence of its own.
    Build it with
    :func:`foundation.terrain.kernels.upwind_open_water_fraction`.

    ``W`` is divided by ``whitecap_reference`` rather than used raw, and that
    normalisation is the whole reason this function reads ``[0, 1]`` honestly.
    The Monahan relation returns a whitecap *fraction*, which is about 0.01 at
    10 m/s and whose physical ceiling is a few percent - whitecaps never cover
    the sea. Using it undivided made ``S = 1`` mean "100 % of the ocean
    surface is breaking", a state that cannot occur, so every downstream flux
    was expressed as a fraction of an unreachable maximum.

    Measured against NADP wet chloride on 180 New England cells, the undivided
    form put the modelled flux **~500x below observation at the coast** while
    still correlating with it at Spearman +0.62 - the signature of a scale
    error rather than a structural one, and precisely the failure a rank
    statistic cannot detect. With the division, ``S = 1`` means "a reference
    generation day" and ``max_*_flux_mg_m2_day`` becomes a calibratable
    physical quantity instead of an asymptote.

    THE RATIO IS CLIPPED AT 1, SO GENERATION SATURATES AT
    ``whitecap_reference_mps`` - 10 m/s. Above that the whitecap law has
    no influence whatever: the coefficient, the exponent and the
    threshold are all absorbed by the clip, and two days at 11 and 25 m/s
    generate identically. Measured by the config-sensitivity sweep, which
    first ran this hazard at 14 m/s declared (11.14 m/s effective after
    the wind pipeline's site adjustment, ratio 1.44) and reported all
    four generation constants as moving the whitecap column and nothing
    else. That is the intended shape of a reference-day normalisation,
    not a defect - but it does mean the literature-anchored 3.41 exponent
    is inert on exactly the windy days a sea-salt model exists for, and
    anyone calibrating it should sweep below 10 m/s to see any effect.
    """
    if fetch_reference_km <= 0:
        raise ValueError("fetch_reference_km must be positive")
    if whitecap_reference <= 0:
        raise ValueError("whitecap_reference must be positive")
    w = np.clip(
        np.asarray(whitecap, dtype=np.float64) / whitecap_reference, 0.0, 1.0,
    )
    a = np.clip(np.asarray(alignment, dtype=np.float64), 0.0, 1.0)
    owf = np.clip(
        np.asarray(upwind_water_fraction, dtype=np.float64), 0.0, 1.0,
    )
    fetch = np.clip(
        np.maximum(np.asarray(fetch_km, dtype=np.float64), 0.0) / fetch_reference_km,
        0.0, 1.0,
    )
    return np.clip(w * a * owf * fetch, 0.0, 1.0)


# ===========================================================================
# Section 3 - Inland transport
# ===========================================================================


def transport_decay_length_km(
    wind_mps: NDArray[np.float64],
    *,
    base_length_km: float,
    wind_reference_mps: float,
) -> NDArray[np.float64]:
    """Inland decay length for airborne salt, in km.

    ``L = L_0 * (1 + U / U_ref)``

    Stronger wind carries aerosol further before it settles out, so the
    inland reach of a salt event is not a fixed geometric property of the
    cell - it stretches with the storm. A static ``exp(-lambda * d)``
    exposure holds ``L`` constant and so systematically under-predicts
    inland cells during exactly the events that matter to them.
    """
    if base_length_km <= 0:
        raise ValueError("base_length_km must be positive")
    if wind_reference_mps <= 0:
        raise ValueError("wind_reference_mps must be positive")
    u = np.maximum(
        np.nan_to_num(np.asarray(wind_mps, dtype=np.float64), nan=0.0), 0.0,
    )
    return base_length_km * (1.0 + u / wind_reference_mps)


def airborne_concentration(
    source: NDArray[np.float64],
    distance_to_coast_km: NDArray[np.float64],
    decay_length_km: NDArray[np.float64],
    shelter: NDArray[np.float64],
    *,
    shelter_weight: float,
) -> NDArray[np.float64]:
    """Airborne salt concentration at the cell, in ``[0, 1]``.

    ``C = S * exp(-d / L) * (1 - shelter_weight * shelter)``

    Terrain shelter reduces what reaches the cell: a ridge or a forest
    edge upwind strips aerosol out of the flow. ``shelter`` is the
    foundation wind-shelter index, so a cell that is sheltered from wind
    is also sheltered from what the wind carries.
    """
    if not 0.0 <= shelter_weight <= 1.0:
        raise ValueError("shelter_weight must be in [0, 1]")
    s = np.clip(np.asarray(source, dtype=np.float64), 0.0, 1.0)
    d = np.maximum(np.asarray(distance_to_coast_km, dtype=np.float64), 0.0)
    length = np.maximum(np.asarray(decay_length_km, dtype=np.float64), 1e-6)
    sh = np.clip(np.asarray(shelter, dtype=np.float64), 0.0, 1.0)
    return np.clip(
        s * np.exp(-d / length) * (1.0 - shelter_weight * sh), 0.0, 1.0,
    )


# ===========================================================================
# Section 4 - Deposition and washoff
# ===========================================================================


def dry_deposition(
    concentration: NDArray[np.float64],
    wind_mps: NDArray[np.float64],
    *,
    max_flux_mg_m2_day: float,
    wind_reference_mps: float,
) -> NDArray[np.float64]:
    """Dry salt deposition flux in mg/m2/day.

    ``F_dry = F_max * C * (1 + U / U_ref) / 2``

    Dry deposition velocity rises with wind, so a windy day both generates
    more aerosol and drives more of it onto surfaces.
    """
    if max_flux_mg_m2_day <= 0:
        raise ValueError("max_flux_mg_m2_day must be positive")
    if wind_reference_mps <= 0:
        raise ValueError("wind_reference_mps must be positive")
    c = np.clip(np.asarray(concentration, dtype=np.float64), 0.0, 1.0)
    u = np.maximum(
        np.nan_to_num(np.asarray(wind_mps, dtype=np.float64), nan=0.0), 0.0,
    )
    velocity_factor = (1.0 + u / wind_reference_mps) / 2.0
    return np.maximum(max_flux_mg_m2_day * c * velocity_factor, 0.0)


def wet_deposition(
    concentration: NDArray[np.float64],
    precip_mm: NDArray[np.float64],
    *,
    max_flux_mg_m2_day: float,
    scavenging_reference_mm: float,
) -> NDArray[np.float64]:
    """Wet (precipitation-scavenged) salt deposition flux in mg/m2/day.

    ``F_wet = F_max * C * P / (P + P_ref)``

    Saturating in rainfall: the first millimetres scavenge most of the
    aerosol out of the air column, and further rain has little left to
    collect. Note this is *delivery* only - what rain then does to salt
    already on the surface is :func:`washoff_efficiency`, and the two pull
    in opposite directions.
    """
    if max_flux_mg_m2_day <= 0:
        raise ValueError("max_flux_mg_m2_day must be positive")
    if scavenging_reference_mm <= 0:
        raise ValueError("scavenging_reference_mm must be positive")
    c = np.clip(np.asarray(concentration, dtype=np.float64), 0.0, 1.0)
    p = np.maximum(np.asarray(precip_mm, dtype=np.float64), 0.0)
    return np.maximum(
        max_flux_mg_m2_day * c * p / (p + scavenging_reference_mm), 0.0,
    )


def washoff_efficiency(
    precip_mm: NDArray[np.float64],
    *,
    threshold_mm: float,
    reference_mm: float,
    max_efficiency: float,
) -> NDArray[np.float64]:
    """Fraction of surface salt removed by today's rain, in ``[0, 1]``.

    ``E = E_max * (P - P_0)^+ / ((P - P_0)^+ + P_ref)``

    Rain below ``threshold_mm`` wets the surface without running off it,
    so it removes nothing - it merely dissolves the salt already there
    into a conductive film. Above the threshold, removal saturates.

    Together with :func:`wet_deposition` this is what makes the model
    non-monotonic in rainfall, and the non-monotonicity is the point.
    Light rain deposits salt and leaves it in place on a wet surface,
    which is the worst state for both flashover and corrosion. Heavy rain
    cleans. So the most damaging rainfall is neither none nor plenty but
    the drizzle in between, and a dry spell following an onshore blow is
    more dangerous than the blow itself. A monotone treatment in either
    direction gets the ranking wrong.
    """
    if reference_mm <= 0:
        raise ValueError("reference_mm must be positive")
    if not 0.0 <= max_efficiency <= 1.0:
        raise ValueError("max_efficiency must be in [0, 1]")
    p = np.maximum(np.asarray(precip_mm, dtype=np.float64), 0.0)
    effective = np.maximum(p - threshold_mm, 0.0)
    return np.clip(
        max_efficiency * effective / (effective + reference_mm), 0.0, 1.0,
    )


def surface_salt_load_step(
    load_prev_mg_m2: NDArray[np.float64],
    *,
    deposition_mg_m2: NDArray[np.float64],
    washoff_fraction: NDArray[np.float64],
    decay_fraction: float,
    max_load_mg_m2: float,
) -> NDArray[np.float64]:
    """Advance accumulated surface salt by one day, in mg/m2.

    ``L(t) = clip((L(t-1) + F) * (1 - E) * (1 - k), 0, L_max)``

    Two removal paths, and both are needed. ``E`` is the rain washoff,
    which is episodic - it can be zero for weeks. ``k`` is a small
    background loss standing in for wind re-entrainment and gravitational
    settling of coarse deposits, which continues regardless.

    Without the background term a cell in a dry climate would ratchet to
    its cap and stay there, and the model would report a permanently
    maximal contamination for anywhere it had ever blown onshore. The
    washoff term alone is not a sufficient recovery term precisely because
    it depends on the rain that a dry cell does not get.
    """
    if not 0.0 <= decay_fraction < 1.0:
        raise ValueError("decay_fraction must be in [0, 1)")
    if max_load_mg_m2 <= 0:
        raise ValueError("max_load_mg_m2 must be positive")
    prev = np.maximum(np.asarray(load_prev_mg_m2, dtype=np.float64), 0.0)
    deposit = np.maximum(np.asarray(deposition_mg_m2, dtype=np.float64), 0.0)
    washoff = np.clip(np.asarray(washoff_fraction, dtype=np.float64), 0.0, 1.0)
    retained = (prev + deposit) * (1.0 - washoff) * (1.0 - decay_fraction)
    return np.clip(retained, 0.0, max_load_mg_m2)


def equivalent_salt_deposit_density(
    load_mg_m2: NDArray[np.float64], *, chloride_to_nacl: float,
) -> NDArray[np.float64]:
    """Equivalent Salt Deposit Density in mg/cm2 of NaCl.

    ESDD is the industry contamination measure for insulator selection
    (IEC 60815), quoted in mg/cm2 of NaCl rather than mg/m2 of chloride.
    Converting here means the output can be read against published
    site-severity classes instead of an arbitrary index.
    """
    if chloride_to_nacl <= 0:
        raise ValueError("chloride_to_nacl must be positive")
    load = np.maximum(np.asarray(load_mg_m2, dtype=np.float64), 0.0)
    return load * chloride_to_nacl / 10_000.0


# ===========================================================================
# Section 5 - Flashover risk
# ===========================================================================


def flashover_risk(
    esdd_mg_cm2: NDArray[np.float64],
    surface_wetness: NDArray[np.float64],
    *,
    esdd_reference_mg_cm2: float,
    wetness_exponent: float,
) -> NDArray[np.float64]:
    """Contamination-flashover risk on insulators, in ``[0, 1]``.

    ``R = min(ESDD / ESDD_ref, 1) * wetness ** p``

    Multiplicative because both are necessary: dry salt is an insulator,
    and a clean wet surface conducts nothing. Flashover needs a
    contaminated surface that is *also* wetted - which is why fog and
    dew events on a salted insulator cause outages while the storm that
    delivered the salt did not.
    """
    if esdd_reference_mg_cm2 <= 0:
        raise ValueError("esdd_reference_mg_cm2 must be positive")
    if wetness_exponent <= 0:
        raise ValueError("wetness_exponent must be positive")
    esdd = np.maximum(np.asarray(esdd_mg_cm2, dtype=np.float64), 0.0)
    wet = np.clip(np.asarray(surface_wetness, dtype=np.float64), 0.0, 1.0)
    return np.clip(
        np.minimum(esdd / esdd_reference_mg_cm2, 1.0) * wet ** wetness_exponent,
        0.0, 1.0,
    )


# ===========================================================================
# Section 6 - Composite and index
# ===========================================================================


def salt_spray_favorability(
    concentration: NDArray[np.float64],
    load_norm: NDArray[np.float64],
    time_of_wetness: NDArray[np.float64],
    *,
    w_airborne: float,
    w_load: float,
    w_wetness: float,
) -> NDArray[np.float64]:
    """Daily salt-spray favorability in ``[0, 1]``.

    Weighted sum of what is in the air now, what has accumulated on
    surfaces, and how wet those surfaces are kept. Additive rather than
    multiplicative because these are genuinely separable exposures: an
    active onshore blow matters even on a freshly washed surface, and a
    heavily salted surface matters on a calm humid morning.
    """
    total = w_airborne + w_load + w_wetness
    if total <= 0:
        raise ValueError("favorability weights must sum to a positive value")
    c = np.clip(np.asarray(concentration, dtype=np.float64), 0.0, 1.0)
    load = np.clip(np.asarray(load_norm, dtype=np.float64), 0.0, 1.0)
    tow = np.clip(np.asarray(time_of_wetness, dtype=np.float64), 0.0, 1.0)
    return np.clip(
        (w_airborne * c + w_load * load + w_wetness * tow) / total, 0.0, 1.0,
    )


def salt_spray_index(
    load_norm: NDArray[np.float64],
    favorability: NDArray[np.float64],
    flashover: NDArray[np.float64],
    deposition_norm: NDArray[np.float64],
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
    """Composite salt-spray hazard index in ``[0, 1]``.

    Accumulated surface load carries the most weight - it is the state
    that actually determines insulator and hardware condition - with the
    flashover term separate because it scores an immediate electrical risk
    rather than a slow degradation.
    """
    total = c1 + c2 + c3 + c4 + c5 + c6
    if total <= 0:
        raise ValueError("hazard-index weights must sum to a positive value")

    def _u(x: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.clip(
            np.nan_to_num(np.asarray(x, dtype=np.float64), nan=0.0), 0.0, 1.0,
        )

    z = (
        c1 * _u(load_norm)
        + c2 * _u(favorability)
        + c3 * _u(flashover)
        + c4 * _u(deposition_norm)
        + c5 * _u(chronic_norm)
        + c6 * _u(anomaly_norm)
    ) / total
    return np.clip(sigmoid((z - center) / scale), 0.0, 1.0)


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


def coastal_exposure(
    distance_to_coast_km: NDArray[np.float64], lam_per_km: float,
) -> NDArray[np.float64]:
    """Wrapper around :func:`foundation.terrain.kernels.coastal_exposure`."""
    return _terrain_kernels.coastal_exposure(distance_to_coast_km, lam_per_km)


def wind_shelter(
    wind_exposure_arr: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Wrapper around :func:`foundation.terrain.kernels.wind_shelter`."""
    return _terrain_kernels.wind_shelter(wind_exposure_arr)


def open_water_fraction_from_nlcd(
    nlcd_class: NDArray[np.int64],
) -> NDArray[np.float64]:
    """Wrapper around the foundation kernel.

    See :func:`foundation.terrain.kernels.open_water_fraction_from_nlcd`.
    """
    return _terrain_kernels.open_water_fraction_from_nlcd(nlcd_class)


def mean_temperature(
    t_min: NDArray[np.float64], t_max: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Wrapper around :func:`foundation.energy_balance.kernels.mean_temperature`."""
    return _eb_kernels.mean_temperature(t_min, t_max)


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
    """Wrapper around ``moisture.kernels.time_of_wetness_partial``.

    The *partial* variant: time of wetness gates the flashover term, so a NaN
    spin-up blanked it for the first month.
    """
    return _moisture_kernels.time_of_wetness_partial(wetness, window)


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


def chronic_salt_functional(
    favorability: NDArray[np.float64], kappa: float = 1.5,
) -> NDArray[np.float64]:
    """``D_salt(x,t) = cumsum(F^kappa)`` for ``tau <= t``.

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
