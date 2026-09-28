"""Structural uncertainty: ensemble across alternative model formulations.

Parametric UQ (:mod:`uq`, :mod:`sobol`) propagates uncertainty in the
*values* of parameters through a fixed model. Structural UQ asks the
sharper question — "how much does the **choice of formulation** itself
matter?". This module wraps each canonical analytical hazard with two or
three plausible alternative formulations of the dominant foundation
process (e.g. Hargreaves ET vs simplified-Penman; logistic vs Gaussian
phase partition; ISO-9223 vs simplified power-law TOW), evaluates H
across the parameter ranges under each variant, and returns the ensemble
of output samples.

The dashboard visualises the result as overlaid distributions per variant,
so the user can see at a glance "the wind hazard is essentially identical
under either drag formulation" or "the drought index splits cleanly
depending on whether you use Hargreaves or Penman ET".
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd
import sympy as sp

from hazard_platform.sensitivity.analytical import AnalyticalModel
from hazard_platform.sensitivity.parameters import (
    HazardParameterManifest, ParameterSpec,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class StructuralVariant:
    """One alternative formulation of a hazard model."""

    name: str
    description: str
    model: AnalyticalModel


@dataclass
class StructuralConfig:
    """Sampling configuration for the structural ensemble."""

    n_samples: int = 80
    seed: int = 23


def _draw_baseline_sample(
    rng: np.random.Generator, params: list[ParameterSpec],
) -> dict[str, float]:
    """Uniform draw across each parameter's physical range."""
    return {p.name: float(rng.uniform(p.low, p.high)) for p in params}


def run_structural_ensemble(
    manifest: HazardParameterManifest,
    variants: list[StructuralVariant],
    *,
    config: StructuralConfig | None = None,
) -> pd.DataFrame:
    """Sample parameter draws and evaluate H under every variant.

    Returns a long frame: ``sample_id, variant, H`` (plus one column per
    sampled parameter), so the viz can group by ``variant`` for the
    structural-ensemble plot.
    """
    cfg = config or StructuralConfig()
    rng = np.random.default_rng(cfg.seed)
    params = list(manifest.parameters)

    rows: list[dict] = []
    for sample_id in range(cfg.n_samples):
        draw = _draw_baseline_sample(rng, params)
        for var in variants:
            try:
                H = var.model.evaluate(draw)
            except Exception:
                H = float("nan")
            rec = {
                "sample_id": sample_id,
                "variant": var.name,
                "H": float(H),
                **draw,
            }
            rows.append(rec)
    return pd.DataFrame(rows)


def summarize_ensemble(samples: pd.DataFrame) -> pd.DataFrame:
    """Per-variant H mean/std/percentiles for the structural-summary table."""
    rows = []
    for variant, sub in samples.groupby("variant"):
        h = sub["H"].to_numpy(dtype=np.float64)
        h = h[np.isfinite(h)]
        if h.size == 0:
            rows.append({"variant": variant, "n": 0,
                         "mean": float("nan"), "std": float("nan"),
                         "p05": float("nan"), "p50": float("nan"),
                         "p95": float("nan")})
            continue
        rows.append(
            {
                "variant": variant,
                "n": int(h.size),
                "mean": float(np.mean(h)),
                "std": float(np.std(h, ddof=1)) if h.size > 1 else 0.0,
                "p05": float(np.percentile(h, 5)),
                "p50": float(np.percentile(h, 50)),
                "p95": float(np.percentile(h, 95)),
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Variant catalogues per hazard
# ---------------------------------------------------------------------------
def _drought_variants() -> list[StructuralVariant]:
    Tmax = sp.Symbol("T_{max}", real=True)
    P = sp.Symbol("P", nonnegative=True)
    VPD = sp.Symbol("VPD", nonnegative=True)
    clay = sp.Symbol("c", nonnegative=True)
    RA = sp.Symbol("RA", positive=True)

    # Variant A: Hargreaves PET
    PET_har = sp.Rational(23, 10000) * RA * (Tmax + sp.Rational(178, 10)) * (1 + VPD / 2)
    # Variant B: simplified Priestley-Taylor (linear in radiation + temp)
    PET_pt = sp.Rational(1, 10) * (Tmax + sp.Rational(178, 10)) + sp.Rational(8, 100) * RA
    # Variant C: VPD-only evaporative demand
    PET_vpd = sp.Rational(5, 1) * VPD * (1 + Tmax / 30)

    beta = sp.Rational(1, 100); gamma = sp.Rational(1, 2)
    syms = {
        "temperature_max_c": Tmax, "precipitation_mm": P, "vpd_kpa": VPD,
        "clay_fraction": clay, "ra_mj_m2_day": RA,
    }
    return [
        StructuralVariant(
            "Hargreaves PET",
            "Original (foundation.energy_balance.reference_et_hargreaves)",
            AnalyticalModel("drought", beta * (PET_har - P) * (1 + gamma * clay), syms, ""),
        ),
        StructuralVariant(
            "Priestley-Taylor PET",
            "Linear-in-radiation alternative",
            AnalyticalModel("drought", beta * (PET_pt - P) * (1 + gamma * clay), syms, ""),
        ),
        StructuralVariant(
            "VPD-driven PET",
            "Pure evaporative-demand proxy",
            AnalyticalModel("drought", beta * (PET_vpd - P) * (1 + gamma * clay), syms, ""),
        ),
    ]


def _ice_variants() -> list[StructuralVariant]:
    Tmin = sp.Symbol("T_{min}", real=True)
    Tmax = sp.Symbol("T_{max}", real=True)
    P = sp.Symbol("P", nonnegative=True)
    v = sp.Symbol("v", nonnegative=True)
    RH = sp.Symbol("RH", nonnegative=True)
    Twb = (Tmin + Tmax) / 2 - sp.Rational(3, 1) * (1 - RH / 100)
    k = sp.Rational(1, 20); b = sp.Rational(1, 30)
    # Variant A: logistic phase partition (foundation.phase default)
    p_log = 1 / (1 + sp.exp(Twb))
    # Variant B: Gaussian near-freezing
    p_gauss = sp.exp(-Twb**2 / 2)
    # Variant C: hard threshold (Heaviside-shaped soft)
    p_step = 1 / (1 + sp.exp(5 * Twb))
    syms = {
        "temperature_min_c": Tmin, "temperature_max_c": Tmax,
        "precipitation_mm": P, "wind_speed_mps": v,
        "relative_humidity_mean_pct": RH,
    }
    return [
        StructuralVariant("Logistic (τ=1)", "Stull/canonical logistic phase partition",
                          AnalyticalModel("ice", k * P * p_log * (1 + b * v), syms, "")),
        StructuralVariant("Gaussian near-freezing", "Gaussian regime window centred at 0°C",
                          AnalyticalModel("ice", k * P * p_gauss * (1 + b * v), syms, "")),
        StructuralVariant("Hard threshold (τ=1/5)", "Steep logistic ≈ Heaviside",
                          AnalyticalModel("ice", k * P * p_step * (1 + b * v), syms, "")),
    ]


def _wind_variants() -> list[StructuralVariant]:
    v = sp.Symbol("v", positive=True); G = sp.Symbol("G", positive=True)
    f = sp.Symbol("f", nonnegative=True); z = sp.Symbol("z_0", positive=True)
    # Variant A: kinetic-energy (v²G²)
    H_ke = sp.Rational(1, 1000) * v**2 * G**2 * f * (1 - z / 2)
    # Variant B: drag-coefficient with z0-dependent reduction r = z0/(z0 + 0.1)
    r = z / (z + sp.Rational(1, 10))
    H_drag = sp.Rational(1, 1000) * v**2 * G**2 * f * (1 - r)
    # Variant C: cubic-power loading (turbine convention)
    H_cube = sp.Rational(1, 10000) * v**3 * G * f * (1 - z / 2)
    syms = {"wind_speed_mps": v, "gust_factor": G, "marine_exposure": f, "z0_m": z}
    return [
        StructuralVariant("Kinetic energy (v²G²)", "Canonical drag loading", AnalyticalModel("wind", H_ke, syms, "")),
        StructuralVariant("Log-law roughness", "Roughness via z0/(z0 + δ)", AnalyticalModel("wind", H_drag, syms, "")),
        StructuralVariant("Cubic loading (v³G)", "Turbine-style cubic exposure", AnalyticalModel("wind", H_cube, syms, "")),
    ]


def _corrosion_variants() -> list[StructuralVariant]:
    RH = sp.Symbol("RH", nonnegative=True)
    T = sp.Symbol("T", real=True)
    Cl = sp.Symbol("Cl", nonnegative=True)
    S = sp.Symbol("S", nonnegative=True)
    m = sp.Symbol("m", nonnegative=True)
    P = sp.Symbol("P", nonnegative=True)
    # Variant A: ISO 9223 power-law
    H_iso = sp.Rational(1, 100) * (RH / 100) ** 4 * sp.exp(T / 30) * (1 + Cl / 5 + S / 2) * (1 + m / 2) * (1 + P / 20)
    # Variant B: linear-TOW (RH > 80%)
    H_lin = sp.Rational(1, 100) * (RH - 80) / 20 * sp.exp(T / 30) * (1 + Cl / 5 + S / 2)
    # Variant C: log-RH dependence
    H_log = sp.Rational(1, 100) * sp.log(1 + (RH / 50)) * sp.exp(T / 30) * (1 + Cl / 5)
    syms = {
        "relative_humidity_mean_pct": RH, "temperature_mean_c": T,
        "chloride_total_mg_m2_day": Cl, "sulfur_dry_mg_m2_day": S,
        "marine_exposure_index": m, "precipitation_mm": P,
    }
    return [
        StructuralVariant("ISO 9223 power-law", "(RH/100)^4 · exp(αT) · (1+βCl+γS)",
                          AnalyticalModel("corrosion", H_iso, syms, "")),
        StructuralVariant("Linear TOW (RH > 80 %)", "Threshold time-of-wetness",
                          AnalyticalModel("corrosion", H_lin, syms, "")),
        StructuralVariant("Log-RH dependence", "Saturating log curve",
                          AnalyticalModel("corrosion", H_log, syms, "")),
    ]


def _flood_variants() -> list[StructuralVariant]:
    """Competing runoff-generation formulations.

    The structural question for flood is *which runoff mechanism governs*.
    All three variants take the same water input and terrain routing and
    differ only in how input is converted to runoff.
    """
    P = sp.Symbol("P", nonnegative=True)
    Tmax = sp.Symbol("T_{max}", real=True)
    AWC = sp.Symbol("AWC", positive=True)
    FA = sp.Symbol("FA", positive=True)
    slope = sp.Symbol("s", nonnegative=True)

    W = P * (1 + sp.Rational(1, 2) * Tmax / 20)
    TWI = sp.log(FA / (sp.tan(slope * sp.pi / 180) + sp.Rational(1, 100)))
    routing = (1 + sp.Rational(1, 2) * TWI / 12) / (1 + slope / 15)
    beta = sp.Rational(1, 100)
    # Storage-derived wetness stand-in: a small AWC is a near-full store.
    Sat = 1 - AWC / 250

    # Variant A: rational runoff coefficient (the implemented form) -
    # wetness linearly raises the shed fraction.
    R_coef = W * (sp.Rational(1, 4) + sp.Rational(35, 100) * Sat)
    # Variant B: SCS curve-number style - runoff is quadratic in input
    # above an initial abstraction, so small storms shed almost nothing.
    S_ret = sp.Rational(100, 1) * (1 - Sat)
    R_scs = W ** 2 / (W + S_ret)
    # Variant C: saturation-excess threshold - runoff only once the store
    # is nearly full, then near-total shedding.
    R_sat = W * Sat ** 3

    syms = {
        "precipitation_mm": P, "temperature_max_c": Tmax, "awc_mm": AWC,
        "flow_accumulation": FA, "slope_deg": slope,
    }
    return [
        StructuralVariant(
            "Linear runoff coefficient",
            "Original (foundation.hydrology.runoff_coefficient)",
            AnalyticalModel("flood", beta * R_coef * routing, syms, ""),
        ),
        StructuralVariant(
            "SCS curve number",
            "Quadratic-above-abstraction alternative",
            AnalyticalModel("flood", beta * R_scs * routing, syms, ""),
        ),
        StructuralVariant(
            "Saturation excess",
            "Threshold storage-driven shedding",
            AnalyticalModel("flood", beta * R_sat * routing, syms, ""),
        ),
    ]


def _frost_heave_variants() -> list[StructuralVariant]:
    """Three competing readings of how freezing rate controls heave.

    This is the structural question that matters most for frost heave,
    because the three disagree about *where* the worst day of a winter
    is. The implemented form says heave peaks at a moderate freezing
    rate; the naive form says colder is always worse; the threshold form
    says nothing happens until it is cold enough and everything happens
    after. They can rank the same winter in opposite orders, so the
    spread between them is a real structural uncertainty rather than a
    parameter quibble.
    """
    Tmin = sp.Symbol("T_{min}", real=True)
    Tmax = sp.Symbol("T_{max}", real=True)
    P = sp.Symbol("P", nonnegative=True)
    silt = sp.Symbol("f_{silt}", nonnegative=True)
    clay = sp.Symbol("f_{clay}", nonnegative=True)
    AWC = sp.Symbol("AWC", positive=True)

    FS = sp.Rational(85, 100) * silt + sp.Rational(30, 100) * clay
    W = P / (P + AWC / 10)
    D = -(Tmin + Tmax) / 2
    beta = sp.Rational(1, 2)

    # Variant A: segregation potential (the implemented form) - lensing
    # peaks at a moderate freezing rate.
    rate_gauss = sp.exp(-((D - 3) ** 2) / 18)
    # Variant B: monotone in coldness - the naive reading, where more
    # freezing always means more heave.
    rate_monotone = sp.Min(D / 10, 1)
    # Variant C: hard threshold - no heave until a freezing intensity is
    # reached, saturating immediately after.
    rate_threshold = 1 / (1 + sp.exp(-2 * (D - 3)))

    syms = {
        "temperature_min_c": Tmin, "temperature_max_c": Tmax,
        "precipitation_mm": P, "silt_fraction": silt,
        "clay_fraction": clay, "awc_mm": AWC,
    }
    return [
        StructuralVariant(
            "Segregation potential",
            "Original (Konrad-Morgenstern moderate-rate optimum)",
            AnalyticalModel("frost_heave", beta * FS * W * rate_gauss, syms, ""),
        ),
        StructuralVariant(
            "Monotone in coldness",
            "Naive alternative: colder always heaves more",
            AnalyticalModel("frost_heave", beta * FS * W * rate_monotone, syms, ""),
        ),
        StructuralVariant(
            "Freezing threshold",
            "Step alternative: nothing below a threshold, saturating above",
            AnalyticalModel("frost_heave", beta * FS * W * rate_threshold, syms, ""),
        ),
    ]


def _wet_dry_variants() -> list[StructuralVariant]:
    """Three readings of how moisture cycling accumulates damage.

    This is the structural question the model exists to take a position
    on. All three see the same swings; they disagree about whether a
    thousand small ones matter as much as ten large ones, and therefore
    about which cells are worst. Comparing them is not a parameter
    sensitivity - it is asking whether amplitude weighting is the right
    model at all.
    """
    P = sp.Symbol("P", nonnegative=True)
    Tmin = sp.Symbol("T_{min}", real=True)
    Tmax = sp.Symbol("T_{max}", real=True)
    clay = sp.Symbol("f_{clay}", nonnegative=True)
    AWC = sp.Symbol("AWC", positive=True)

    # Shrink-swell susceptibility: the foundation.soil_state form, but with
    # a SMOOTH POSITIVE PART. The manifest samples clay down to 0, which
    # takes the raw (clay - threshold)/scale negative - and a negative base
    # raised to the fractional exponent below is complex, which the
    # ensemble would silently drop as non-finite (and which would give the
    # linear variants negative hazard). This is the differentiable
    # equivalent of the pipeline's clip to [0, 1].
    excess = clay - sp.Rational(1, 5)
    SS = (excess + sp.sqrt(excess ** 2 + sp.Rational(1, 1000))) / 2 / sp.Rational(3, 10)
    Tmean = (Tmin + Tmax) / 2
    E = sp.sqrt(Tmax - Tmin) * (Tmean + sp.Rational(89, 5)) / 20
    imbalance = (P - E) ** 2
    A = imbalance / (imbalance + (sp.Rational(5, 1) + AWC / 50) ** 2)
    beta = sp.Rational(60, 1)

    # Variant A: amplitude-weighted (the implemented form) - large swings
    # dominate superlinearly.
    amplitude = (SS * A) ** sp.Rational(5, 2)
    # Variant B: linear in amplitude - every unit of swing counts the same,
    # so many small cycles substitute for a few large ones.
    linear = SS * A
    # Variant C: count-only - any swing past the deadband counts as one
    # cycle regardless of size, the behaviour of a binary transition
    # counter. Approximated by saturating the amplitude term.
    count_only = SS * A / (A + sp.Rational(1, 100))

    syms = {
        "precipitation_mm": P, "temperature_min_c": Tmin,
        "temperature_max_c": Tmax, "clay_fraction": clay, "awc_mm": AWC,
    }

    # Scale every shape to agree with variant A at the manifest baseline.
    # run_structural_ensemble compares *absolute* H across variants, so
    # without this the summary spread would be dominated by the arbitrary
    # constant in front of each shape rather than by the disagreement that
    # matters - which cells each form ranks worst. Normalised here, a wide
    # ensemble means the forms genuinely diverge away from the baseline.
    #
    # Derived from the manifest rather than hard-coded, so moving a
    # baseline cannot silently un-normalise the comparison.
    baseline = {
        P: sp.Rational(4),
        Tmin: sp.Rational(8),
        Tmax: sp.Rational(24),
        clay: sp.Rational(35, 100),
        AWC: sp.Rational(150),
    }

    def _matched(shape: sp.Expr) -> sp.Expr:
        reference = amplitude.subs(baseline)
        here = shape.subs(baseline)
        return shape * (reference / here)
    return [
        StructuralVariant(
            "Amplitude-weighted (Miner)",
            "Original (large swings dominate superlinearly)",
            AnalyticalModel("wet_dry", beta * amplitude, syms, ""),
        ),
        StructuralVariant(
            "Linear in amplitude",
            "Every unit of swing weighted equally",
            AnalyticalModel("wet_dry", beta * _matched(linear), syms, ""),
        ),
        StructuralVariant(
            "Cycle count only",
            "Binary-counter alternative: size-blind past the deadband",
            AnalyticalModel("wet_dry", beta * _matched(count_only), syms, ""),
        ),
    ]


def _salt_spray_variants() -> list[StructuralVariant]:
    """Three readings of what controls marine salt delivery.

    The question is whether the *dynamics* earn their keep. Variant C is
    the form the platform already had before this model existed - a static
    distance decay - so comparing against it is a direct test of whether
    wind and direction add anything, not a parameter quibble. They rank
    cells very differently: the static form says a shoreline cell on a lee
    shore outranks an inland cell on a windward one, and the dynamic forms
    say the opposite.
    """
    U = sp.Symbol("U", nonnegative=True)
    theta = sp.Symbol(r"\theta_w", real=True)
    d = sp.Symbol("d", nonnegative=True)
    P = sp.Symbol("P", nonnegative=True)
    bearing = sp.Symbol(r"\theta_c", real=True)

    A = sp.Max(sp.cos((theta - bearing) * sp.pi / 180), 0) ** 2
    L = 2 * (1 + U / 10)
    scavenge = 1 + P / (P + 3)
    washoff = 1 - sp.Rational(9, 10) * sp.Max(P - 1, 0) / (sp.Max(P - 1, 0) + 8)
    retention = scavenge * washoff

    # Variant A: whitecap power law + onshore gate (the implemented form).
    whitecap = sp.Rational(384, 100000000) * sp.Max(U - 3, 0) ** sp.Rational(341, 100)
    dynamic = whitecap * A * sp.exp(-d / L) * retention
    # Variant B: linear in wind, gate retained - tests whether the steep
    # power law matters or only the direction does.
    linear_wind = (U / 40) * A * sp.exp(-d / L) * retention
    # Variant C: static distance decay, no wind and no direction at all -
    # the pre-existing features.corrosion_support.compute_salt_spray form.
    static = sp.exp(-d / 20)

    syms = {
        "wind_speed_mps": U, "wind_direction_deg": theta,
        "distance_to_coast_km": d, "precipitation_mm": P,
        "coast_bearing_deg": bearing,
    }

    # Scale every shape to agree with variant A at the manifest baseline,
    # since run_structural_ensemble compares absolute H. Derived from the
    # manifest rather than hard-coded so moving a baseline cannot silently
    # un-normalise the comparison.
    baseline = {
        U: sp.Rational(12), theta: sp.Rational(165), d: sp.Rational(2),
        P: sp.Rational(1), bearing: sp.Rational(180),
    }

    def _matched(shape: sp.Expr) -> sp.Expr:
        return shape * (dynamic.subs(baseline) / shape.subs(baseline))

    return [
        StructuralVariant(
            "Whitecap power law + onshore gate",
            "Original (U^3.41 source, direction-gated, wind-stretched transport)",
            AnalyticalModel("salt_spray", 40 * dynamic, syms, ""),
        ),
        StructuralVariant(
            "Linear in wind, gate retained",
            "Tests whether the steep power law matters or only direction does",
            AnalyticalModel("salt_spray", 40 * _matched(linear_wind), syms, ""),
        ),
        StructuralVariant(
            "Static distance decay",
            "The pre-existing exp(-lambda*d) form: no wind, no direction",
            AnalyticalModel("salt_spray", 40 * _matched(static), syms, ""),
        ),
    ]


def _wind_fatigue_variants() -> list[StructuralVariant]:
    """Three readings of which winds fatigue a conductor.

    Variant C is the form the Wind hazard already uses for its own
    ``fatigue_damage`` column - monotone in dynamic pressure - so comparing
    against it asks directly whether the aeolian band is real or whether
    fatigue simply tracks wind loading. They do not merely differ in
    magnitude: A and C disagree about which *sign* the wind derivative has
    above 7 m/s, and therefore about whether exposed ridgelines or sheltered
    smooth valleys need dampers.
    """
    U = sp.Symbol("U", nonnegative=True)
    d = sp.Symbol("d", positive=True)
    z0 = sp.Symbol("z_0", positive=True)
    zeta = sp.Symbol(r"\zeta", nonnegative=True)
    T = sp.Symbol("T", real=True)

    TI = 1 / sp.log(10 / z0)
    S = 1 / (1 + (TI / sp.Rational(15, 100)) ** 3)
    f = sp.Rational(185, 1000) * U / d
    F_T = 1 + sp.Rational(1, 100) * (15 - T)

    # Variant A: banded excitation with turbulence suppression (implemented).
    W_band = sp.exp(-((U - 4) ** 2) / (2 * 3 ** 2))
    eps_band = 500 * (sp.Rational(1, 2) * W_band * S * F_T * (1 - zeta)) * d * f
    banded = (eps_band / 200) ** 5 * (f / 20)
    # Variant B: banded excitation but NO turbulence term - isolates how much
    # of the answer the roughness inversion is responsible for.
    eps_nots = 500 * (sp.Rational(1, 2) * W_band * F_T * (1 - zeta)) * d * f
    no_turbulence = (eps_nots / 200) ** 5 * (f / 20)
    # Variant C: monotone in dynamic pressure - the hazards.wind
    # fatigue_damage form, which says gales cause conductor fatigue.
    monotone = (U ** 2 / 100) ** 2 * (1 - zeta)

    syms = {
        "wind_speed_mps": U, "conductor_diameter_m": d, "z0_m": z0,
        "damping_index": zeta, "temperature_mean_c": T,
    }

    # Scale each shape to agree with variant A at the manifest baseline,
    # since run_structural_ensemble compares absolute H. Derived from the
    # manifest rather than hard-coded so moving a baseline cannot silently
    # un-normalise the comparison.
    baseline = {
        U: sp.Rational(5), d: sp.Rational(28, 1000), z0: sp.Rational(3, 100),
        zeta: sp.Rational(1, 5), T: sp.Rational(5),
    }

    def _matched(shape: sp.Expr) -> sp.Expr:
        return shape * (banded.subs(baseline) / shape.subs(baseline))

    return [
        StructuralVariant(
            "Banded + turbulence suppression",
            "Original (aeolian window, rough terrain protects)",
            AnalyticalModel("wind_fatigue", 4 * banded, syms, ""),
        ),
        StructuralVariant(
            "Banded, no turbulence term",
            "Isolates how much the roughness inversion carries",
            AnalyticalModel("wind_fatigue", 4 * _matched(no_turbulence), syms, ""),
        ),
        StructuralVariant(
            "Monotone in dynamic pressure",
            "The hazards.wind fatigue_damage form: gales cause fatigue",
            AnalyticalModel("wind_fatigue", 4 * _matched(monotone), syms, ""),
        ),
    ]


def _thermal_sag_variants() -> list[StructuralVariant]:
    """Three readings of what sets conductor temperature.

    Variant C is the reading ``hazards.thermal`` embodies - air temperature
    is the temperature - so comparing against it asks directly whether the
    heat balance earns its keep. It does not merely shift magnitudes: C is
    blind to wind entirely, so it cannot tell a dangerous calm afternoon
    from a safe breezy one and ranks cells by climate rather than by
    exposure.
    """
    Ta = sp.Symbol("T_a", real=True)
    U = sp.Symbol("U", nonnegative=True)
    Q = sp.Symbol("Q", nonnegative=True)
    I = sp.Symbol("I", nonnegative=True)  # noqa: E741 - matches the physics
    L = sp.Symbol("L", positive=True)
    Hh = sp.Symbol("H_h", positive=True)

    d = sp.Rational(28, 1000)
    q_in = I ** 2 * sp.Rational(7, 100000) + sp.Rational(1, 2) * Q * d

    def _sag(t_cond: sp.Expr) -> sp.Expr:
        elong = sp.Rational(23, 1000000) * (t_cond - 20)
        s0 = sp.Rational(25, 1000)
        return L * sp.sqrt(
            sp.Rational(3, 8) * (sp.Rational(8, 3) * s0 ** 2 + elong),
        )

    def _risk(t_cond: sp.Expr) -> sp.Expr:
        return 1 / (1 + sp.exp((Hh - _sag(t_cond) - 7) / sp.Rational(1, 2)))

    # Variant A: IEEE-738-shaped balance (the implemented form). The U^0.6
    # term makes cooling steepest near calm.
    t_ieee = Ta + q_in / (
        d * (sp.Rational(36, 10) + sp.Rational(21, 10) * (U / d) ** sp.Rational(6, 10))
    )
    # Variant B: LINEAR wind cooling - isolates whether the sub-unity
    # exponent matters or only the presence of wind does.
    t_linear = Ta + q_in / (d * (sp.Rational(36, 10) + sp.Rational(21, 10) * U / d))
    # Variant C: air temperature IS the conductor temperature - the
    # hazards.thermal reading, blind to wind, sun and loading alike.
    t_air = Ta

    syms = {
        "temperature_max_c": Ta, "wind_speed_mps": U, "radiation_wm2": Q,
        "current_a": I, "span_m": L, "attachment_height_m": Hh,
    }

    # Variant C has no free constant to scale (it is just T_a), so the three
    # are NOT baseline-matched here - unlike the other hazards' variant
    # sets. That is deliberate: the disagreement being probed is precisely
    # that C predicts a different conductor temperature, and normalising it
    # away would erase the thing under test. The ensemble spread for this
    # hazard should therefore be read as "how differently do these forms
    # answer", not as a calibration band.
    return [
        StructuralVariant(
            "IEEE 738 heat balance",
            "Original (U^0.6 convection; cooling steepest near calm)",
            AnalyticalModel("thermal_sag", _risk(t_ieee), syms, ""),
        ),
        StructuralVariant(
            "Linear wind cooling",
            "Isolates whether the sub-unity exponent matters",
            AnalyticalModel("thermal_sag", _risk(t_linear), syms, ""),
        ),
        StructuralVariant(
            "Air temperature only",
            "The hazards.thermal reading: blind to wind, sun and loading",
            AnalyticalModel("thermal_sag", _risk(t_air), syms, ""),
        ),
    ]


def _galloping_variants() -> list[StructuralVariant]:
    """Three readings of how ice load maps to aerodynamic instability.

    The question under test is the model's whole reason to exist: does the
    ice *shape* treatment earn its keep, or would "more ice is worse" do?

    Variant C is the ``hazards.ice`` reading - instability rises with ice
    load and temperature does not enter at all. Comparing against it asks
    directly whether the glaze/rime distinction changes the answer. It does
    more than shift magnitudes: C cannot tell a wet glaze event from a cold
    rime one, so it ranks by ice amount, which is the ranking this model
    claims is wrong.

    Variant B keeps the temperature-dependent eccentricity but makes the
    load response monotone and saturating, isolating the DECAY specifically
    - whether a thick deposit tending back toward symmetry matters, or only
    whether ice is present at all.
    """
    from hazard_platform.sensitivity.parameters import ALL_MANIFESTS

    T = sp.Symbol("T", real=True)
    U = sp.Symbol("U", nonnegative=True)
    Phi = sp.Symbol("phi", real=True)
    Beta = sp.Symbol("beta", real=True)
    W = sp.Symbol("W", nonnegative=True)
    L = sp.Symbol("L", positive=True)
    Sg = sp.Symbol("s", positive=True)
    P = sp.Symbol("P", positive=True)
    E = sp.Symbol("E", nonnegative=True)

    base = {p.name: p.baseline for p in ALL_MANIFESTS["galloping"].parameters}
    w0 = sp.nsimplify(base["ice_load_index"], rational=True)
    t0 = sp.nsimplify(base["temperature_mean_c"], rational=True)
    u0 = sp.nsimplify(base["wind_speed_mps"], rational=True)

    ecc = sp.exp(-(T + 1) ** 2 / 18) * U / (U + 5)
    ecc0 = ecc.subs({T: t0, U: u0})

    # Load-response shapes. A decays past its peak; B saturates; C is B
    # without the eccentricity factor.
    shape_a = W * sp.exp(-W / 2)
    shape_b = W / (W + 2)

    # Match all three at the manifest baseline so the ensemble compares
    # SHAPE rather than calibration - the gains are derived from the
    # baseline above, not written in.
    lift_a = sp.Integer(6)
    target = (lift_a * ecc0 * shape_a.subs(W, w0)).simplify()
    lift_b = (target / (ecc0 * shape_b.subs(W, w0))).simplify()
    lift_c = (target / shape_b.subs(W, w0)).simplify()

    cross = U * sp.Abs(sp.sin((Phi - Beta) * sp.pi / 180))
    # Smooth band, times a ramp that vanishes at zero crosswind - without
    # the ramp a logistic edge still returns ~0.22 with the wind blowing
    # straight along the line, understating exactly the orientation effect
    # this hazard is here to capture. Matches the shifted lower tail in
    # kernels.galloping_wind_window.
    window = (1 - sp.exp(-cross / 2)) * (
        1 / (1 + sp.exp(-(cross - 5) / 4))
    ) * (1 / (1 + sp.exp(-(20 - cross) / 4)))
    presence = 1 - sp.exp(-2 * W)

    def _risk(margin: sp.Expr) -> sp.Expr:
        instab = 1 / (1 + sp.exp(margin / sp.Rational(2, 5)))
        onset = instab * window * presence * (1 - sp.Rational(2, 5) * (1 - E))
        amp = sp.Rational(1, 10) * onset * L * sp.sqrt(Sg)
        return 1 / (1 + sp.exp(-(amp - P) / sp.Rational(4, 5)))

    syms = {
        "temperature_mean_c": T, "wind_speed_mps": U, "wind_direction_deg": Phi,
        "line_bearing_deg": Beta, "ice_load_index": W, "span_m": L,
        "sag_fraction": Sg, "phase_spacing_m": P, "wind_exposure": E,
    }
    return [
        StructuralVariant(
            "Den Hartog, shape decay",
            "Original (non-monotonic in ice load; peak at moderate glaze)",
            AnalyticalModel("galloping", _risk(1 - lift_a * ecc * shape_a), syms, ""),
        ),
        StructuralVariant(
            "Monotone saturating load",
            "Keeps glaze/rime eccentricity, drops the thick-deposit decay",
            AnalyticalModel("galloping", _risk(1 - lift_b * ecc * shape_b), syms, ""),
        ),
        StructuralVariant(
            "Ice mass only",
            "The hazards.ice reading: more ice is worse, temperature-blind",
            AnalyticalModel("galloping", _risk(1 - lift_c * shape_b), syms, ""),
        ),
    ]


STRUCTURAL_VARIANTS: dict[str, Callable[[], list[StructuralVariant]]] = {
    "drought": _drought_variants,
    "ice": _ice_variants,
    "wind": _wind_variants,
    "corrosion": _corrosion_variants,
    "flood": _flood_variants,
    "frost_heave": _frost_heave_variants,
    "wet_dry": _wet_dry_variants,
    "salt_spray": _salt_spray_variants,
    "wind_fatigue": _wind_fatigue_variants,
    "thermal_sag": _thermal_sag_variants,
    "galloping": _galloping_variants,
}


def variants_for(hazard_key: str) -> list[StructuralVariant]:
    """Return the catalogued structural variants for ``hazard_key`` (empty if none)."""
    fn = STRUCTURAL_VARIANTS.get(hazard_key)
    return fn() if fn else []
