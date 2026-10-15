"""Analytical (sympy) hazard formulations + symbolic partial derivatives.

For each hazard we define a *canonical* closed-form expression for the
hazard index H as a function of the parameters the dashboard tracks. The
canonical form is a deliberate simplification of the production kernels
(which use empirical fits, lookup tables, threshold logic, etc.) — but
it captures the dominant physics, so the resulting symbolic partial
derivatives are the right sign and order of magnitude. Their value to
the user is two-fold:

1. They render as **LaTeX equations** directly in the dashboard, so the
   user sees the math behind a sensitivity, not just a number.
2. The analytical ∂H/∂x is **compared side-by-side** with the
   finite-difference estimate from :mod:`drivers`. Agreement is a sanity
   check; disagreement points at a place where the production kernel
   adds physics the canonical form omits (e.g. a non-monotonic regime
   change), and the chart annotates the gap.
"""

from __future__ import annotations

from dataclasses import dataclass

import sympy as sp
from sympy.printing.mathml import mathml as sp_mathml


@dataclass
class AnalyticalModel:
    """One canonical formulation of a hazard with symbolic derivatives.

    :attr:`formula` is the sympy expression for H.
    :attr:`symbols` maps the platform parameter name (the column on the input
    frame) to the sympy symbol used in :attr:`formula`.
    """

    hazard_key: str
    formula: sp.Expr
    symbols: dict[str, sp.Symbol]
    description: str
    #: True only when :attr:`formula` IS the production mathematics rather than
    #: a simplification of it. Almost every entry here is a surrogate - the
    #: composite indices normalize against the whole panel, which has no
    #: closed form - but the standards-based quantities added later (Jones ice
    #: accretion, the ISO 9223 dose-response) are exact, and a reader deserves
    #: to know which kind of equation they are looking at. Exactness is not
    #: asserted on trust: the tests evaluate the symbolic form against the
    #: production kernel and require agreement.
    exact: bool = False

    # ------------------------------------------------------------------ math

    def partial(self, parameter: str) -> sp.Expr:
        """Symbolic ∂H/∂x for the given parameter name."""
        if parameter not in self.symbols:
            raise KeyError(f"{parameter!r} not in analytical model for "
                           f"{self.hazard_key!r}; known: {list(self.symbols)}")
        return sp.diff(self.formula, self.symbols[parameter])

    def evaluate(self, values: dict[str, float]) -> float:
        """Numerically evaluate H at ``values`` (parameter_name -> float)."""
        subs = self._subs(values)
        return float(self.formula.evalf(subs=subs))

    def evaluate_partial(self, parameter: str, values: dict[str, float]) -> float:
        """Numerical value of the symbolic ∂H/∂x at ``values``."""
        subs = self._subs(values)
        return float(self.partial(parameter).evalf(subs=subs))

    def _subs(self, values: dict[str, float]) -> dict[sp.Symbol, float]:
        return {
            self.symbols[name]: float(values[name])
            for name in self.symbols if name in values
        }

    # -------------------------------------------------------------- LaTeX

    def formula_latex(self, lhs: str = "H") -> str:
        """LaTeX of the full formula, ready for a Plotly title / annotation."""
        return f"{lhs} \\;=\\; {sp.latex(self.formula)}"

    def partial_latex(self, parameter: str, lhs: str | None = None) -> str:
        """LaTeX of ∂H/∂x for the given parameter."""
        sym = self.symbols[parameter]
        lhs = lhs or f"\\frac{{\\partial H}}{{\\partial {sp.latex(sym)}}}"
        return f"{lhs} \\;=\\; {sp.latex(self.partial(parameter))}"

    # ------------------------------------------------------------- MathML

    def formula_mathml(self, lhs: str = "H") -> str:
        """Presentation MathML of the full formula, as a complete element.

        Why MathML and not the LaTeX above: the LaTeX needs a typesetter, and
        the only one available was MathJax from a CDN. Making the dashboards
        self-contained removed that, which left the formula cards showing
        their own source - readable, but not rendered. MathML is generated
        from the sympy expression rather than parsed back out of LaTeX, needs
        no JavaScript at all, renders natively in current browsers, and costs
        **14.9 KB across all 14 models** against roughly a megabyte for the
        MathJax bundle.

        The LaTeX methods stay: they are what a reader copies into a paper,
        and they are the fallback a browser without MathML support shows.
        """
        return _wrap_mathml(
            f"<mi>{_html_escape(lhs)}</mi><mo>=</mo>"
            + _expression_mathml(self.formula),
        )

    def partial_mathml(self, parameter: str) -> str:
        """Presentation MathML of ∂H/∂x for the given parameter.

        The left-hand side is built here rather than via ``sympy.Derivative``,
        which renders the differential-d (U+2146) appropriate to an ordinary
        derivative. These formulations are multivariable, so the operator is
        the partial sign.
        """
        symbol = _expression_mathml(self.symbols[parameter])
        lhs = (
            "<mfrac><mrow><mo>&#x2202;</mo><mi>H</mi></mrow>"
            f"<mrow><mo>&#x2202;</mo>{symbol}</mrow></mfrac>"
        )
        return _wrap_mathml(
            lhs + "<mo>=</mo>" + _expression_mathml(self.partial(parameter)),
        )


#: sympy emits MathML named entities. All four are in the HTML5 named
#: character reference list, so a browser would resolve them - but only when
#: the page is parsed as HTML. Substituting the literal characters makes the
#: markup correct under XHTML and XML serialisation too, and costs nothing.
_MATHML_ENTITIES = {
    "&InvisibleTimes;": "\u2062",
    "&ExponentialE;": "\u2147",
    "&dd;": "\u2146",
    "&pi;": "\u03c0",
}


def _html_escape(text: str) -> str:
    """Escape the three characters that would break out of MathML markup."""
    return (
        str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    )


def _expression_mathml(expression: sp.Expr) -> str:
    """Presentation MathML for one expression, entities resolved."""
    out = sp_mathml(expression, printer="presentation")
    for entity, char in _MATHML_ENTITIES.items():
        out = out.replace(entity, char)
    return out


def _wrap_mathml(inner: str) -> str:
    """A complete block-level ``<math>`` element."""
    return (
        '<math xmlns="http://www.w3.org/1998/Math/MathML" display="block">'
        f"<mrow>{inner}</mrow></math>"
    )


# ---------------------------------------------------------------------------
# Per-hazard canonical formulations
# ---------------------------------------------------------------------------

# WIND: kinetic-energy + gust + roughness + marine exposure
#
#   H_W = c · v^2 · G^2 · f_marine · (1 - α · z0)
#
# A square-of-velocity term modulated by the gust factor and damped by surface
# roughness; marine exposure amplifies. Quadratic in v and G captures
# kinetic-energy loading on conductors.
def _wind() -> AnalyticalModel:
    v = sp.Symbol("v", positive=True)        # wind_speed_mps
    G = sp.Symbol("G", positive=True)        # gust_factor
    f = sp.Symbol("f", nonnegative=True)     # marine_exposure
    z = sp.Symbol("z_0", positive=True)      # z0_m
    c = sp.Rational(1, 1000)
    alpha = sp.Rational(1, 2)
    H = c * v**2 * G**2 * f * (1 - alpha * z)
    return AnalyticalModel(
        hazard_key="wind",
        formula=H,
        symbols={
            "wind_speed_mps": v,
            "gust_factor": G,
            "marine_exposure": f,
            "z0_m": z,
        },
        description=(
            "Kinetic-energy loading proxy. ½·ρ·v²·G²·(1-α·z₀)·f_marine, with "
            "constants absorbed for unit-normalised H. Roughness reduces "
            "exposure linearly; marine exposure scales it."
        ),
    )


# DROUGHT: Hargreaves reference ET minus precipitation; shrink-swell amplifies.
#
#   PET = 0.0023 · RA · sqrt(T_max - T_min) · (T_mean + 17.8)
#   H_D = β · (PET - P) · (1 + γ · clay)
#
# Captures the CWD signal (PET − P) and the soil-foundation coupling through
# clay-driven shrink-swell.
def _drought() -> AnalyticalModel:
    Tmax = sp.Symbol("T_{max}", real=True)
    P = sp.Symbol("P", nonnegative=True)
    VPD = sp.Symbol("VPD", nonnegative=True)
    clay = sp.Symbol("c", nonnegative=True)
    RA = sp.Symbol("RA", positive=True)
    # We keep the formula simple and use Tmax as the temperature driver so the
    # partial derivative reads cleanly. VPD enters as an evaporative-demand
    # accelerator on PET.
    PET = sp.Rational(23, 10000) * RA * (Tmax + sp.Rational(178, 10)) * (1 + sp.Rational(1, 2) * VPD)
    beta = sp.Rational(1, 100)
    gamma = sp.Rational(1, 2)
    H = beta * (PET - P) * (1 + gamma * clay)
    return AnalyticalModel(
        hazard_key="drought",
        formula=H,
        symbols={
            "temperature_max_c": Tmax,
            "precipitation_mm": P,
            "vpd_kpa": VPD,
            "clay_fraction": clay,
            "ra_mj_m2_day": RA,
        },
        description=(
            "Hargreaves-style PET minus precip, with clay-driven shrink-swell "
            "amplification. β·(PET − P)·(1 + γ·c). PET = 0.0023·RA·(T+17.8)·(1+VPD/2). "
            "SURROGATE, and note what it cannot show: the production composite is "
            "a weighted sum of five normalized terms whose weights were FITTED "
            "against observed drought onset (spei_long 0.385, cwd_medium 0.189, "
            "shrink_swell 0.150, dryness_persistence 0.149, chronic 0.128). This "
            "closed form contains none of them, so the gap between the analytical "
            "and finite-difference derivatives widened when the weights were "
            "refitted - the finite difference tracks the real kernel, this does not."
        ),
    )


# ICE: phase-partition fraction × precip × wind splash term.
#
#   p_ice = 1 / (1 + exp((T_wb − T_crit)/τ));   T_wb ≈ ½(T_max+T_min) − a·(1−RH/100)
#   H_I   = k · P · p_ice · (1 + b · v)
def _ice() -> AnalyticalModel:
    Tmin = sp.Symbol("T_{min}", real=True)
    Tmax = sp.Symbol("T_{max}", real=True)
    P = sp.Symbol("P", nonnegative=True)
    v = sp.Symbol("v", nonnegative=True)
    RH = sp.Symbol("RH", nonnegative=True)
    Twb = (Tmin + Tmax) / 2 - sp.Rational(3, 1) * (1 - RH / 100)
    Tcrit = sp.Integer(0)
    tau = sp.Rational(1, 1)
    p_ice = 1 / (1 + sp.exp((Twb - Tcrit) / tau))
    k = sp.Rational(1, 20)
    b = sp.Rational(1, 30)
    H = k * P * p_ice * (1 + b * v)
    return AnalyticalModel(
        hazard_key="ice",
        formula=H,
        symbols={
            "temperature_min_c": Tmin,
            "temperature_max_c": Tmax,
            "precipitation_mm": P,
            "wind_speed_mps": v,
            "relative_humidity_mean_pct": RH,
        },
        description=(
            "Logistic phase-partition on a wet-bulb proxy, times precip and a "
            "wind-driven splash term. T_wb ≈ ½(T_min+T_max) − 3·(1−RH/100); "
            "p_ice = σ(−T_wb)."
        ),
    )


# SNOW (wet-snow): Gaussian near-freezing × precip × RH.
#
#   ψ = exp(-T_mean^2 / 2σ^2)
#   H_S = k · P · ψ · (RH/100) · (1 + a · v)
def _snow() -> AnalyticalModel:
    Tmean = sp.Symbol("T_{mean}", real=True)
    P = sp.Symbol("P", nonnegative=True)
    RH = sp.Symbol("RH", nonnegative=True)
    v = sp.Symbol("v", nonnegative=True)
    sigma = sp.Rational(15, 10)
    psi = sp.exp(-Tmean**2 / (2 * sigma**2))
    k = sp.Rational(1, 25)
    a = sp.Rational(1, 50)
    H = k * P * psi * (RH / 100) * (1 + a * v)
    return AnalyticalModel(
        hazard_key="snow",
        formula=H,
        symbols={
            "temperature_mean_c": Tmean,
            "precipitation_mm": P,
            "relative_humidity_mean_pct": RH,
            "wind_speed_mps": v,
        },
        description=(
            "Gaussian wet-snow window centred at 0°C, modulated by precip, RH, "
            "and a wind-density term. ψ = exp(−T_mean²/(2σ²))."
        ),
    )


# SOIL: bounded saturation via 1 − exp(−(P − ET)/S_max).
#
#   ET = c_ET · T_max · R / R_ref
#   H = 1 − exp(−(P − ET)·a / S_max),    bounded in [0, 1]
def _soil() -> AnalyticalModel:
    P = sp.Symbol("P", nonnegative=True)
    Tmax = sp.Symbol("T_{max}", real=True)
    R = sp.Symbol("R", nonnegative=True)
    Smax = sp.Symbol("S_{max}", positive=True)
    runoff = sp.Symbol("r", nonnegative=True)
    cET = sp.Rational(1, 30)
    Rref = sp.Integer(150)
    a = sp.Rational(1, 1)
    ET = cET * Tmax * R / Rref
    H = 1 - sp.exp(-a * (1 - runoff) * (P - ET) / Smax)
    return AnalyticalModel(
        hazard_key="soil",
        formula=H,
        symbols={
            "precipitation_mm": P,
            "temperature_max_c": Tmax,
            "radiation_wm2": R,
            "storage_capacity_mm": Smax,
            "runoff_coefficient": runoff,
        },
        description=(
            "Bounded soil-saturation via 1 − exp(−a(1−r)(P − ET)/S_max). "
            "ET = (1/30)·T_max·R/R_ref captures evaporative loss."
        ),
    )


# THERMAL: heating + cooling degree-day stress + diurnal range + VPD.
#
#   H = α·max(0, T_max - T_hot)^2 + β·max(0, T_cold - T_min)^2
#       + γ·(T_max - T_min) + δ·VPD
def _thermal() -> AnalyticalModel:
    Tmax = sp.Symbol("T_{max}", real=True)
    Tmin = sp.Symbol("T_{min}", real=True)
    R = sp.Symbol("R", nonnegative=True)
    VPD = sp.Symbol("VPD", nonnegative=True)
    Thot = sp.Integer(25)
    Tcold = -sp.Integer(5)
    alpha = sp.Rational(1, 100)
    beta = sp.Rational(1, 100)
    gamma = sp.Rational(1, 50)
    delta = sp.Rational(1, 10)
    rho = sp.Rational(1, 1000)
    # Use a smooth ramp to keep derivatives well-defined: max(0, x) ≈ x·σ(x)
    def smooth_pos(x: sp.Expr) -> sp.Expr:
        return x / (1 + sp.exp(-2 * x))
    H = (
        alpha * smooth_pos(Tmax - Thot) ** 2
        + beta * smooth_pos(Tcold - Tmin) ** 2
        + gamma * (Tmax - Tmin)
        + delta * VPD
        + rho * R
    )
    return AnalyticalModel(
        hazard_key="thermal",
        formula=H,
        symbols={
            "temperature_max_c": Tmax,
            "temperature_min_c": Tmin,
            "radiation_wm2": R,
            "vpd_kpa": VPD,
        },
        description=(
            "Quadratic hot/cold degree-day stress + diurnal range + VPD load. "
            "Smooth-ramp approximation of max(0, ·) keeps every derivative "
            "well-defined."
        ),
    )


# CORROSION: ISO 9223-style. RH^k · exp(α·T) · (1 + β·Cl + γ·S) · (1 + δ·marine).
def _corrosion() -> AnalyticalModel:
    RH = sp.Symbol("RH", nonnegative=True)
    T = sp.Symbol("T", real=True)
    Cl = sp.Symbol("Cl", nonnegative=True)
    S = sp.Symbol("S", nonnegative=True)
    m = sp.Symbol("m", nonnegative=True)
    P = sp.Symbol("P", nonnegative=True)
    k = sp.Integer(4)
    alpha = sp.Rational(1, 30)
    beta = sp.Rational(1, 5)
    gamma = sp.Rational(1, 2)
    delta = sp.Rational(1, 2)
    epsilon = sp.Rational(1, 20)
    K = sp.Rational(1, 100)
    H = (
        K * (RH / 100) ** k
        * sp.exp(alpha * T)
        * (1 + beta * Cl + gamma * S)
        * (1 + delta * m)
        * (1 + epsilon * P)
    )
    return AnalyticalModel(
        hazard_key="corrosion",
        formula=H,
        symbols={
            "relative_humidity_mean_pct": RH,
            "temperature_mean_c": T,
            "chloride_total_mg_m2_day": Cl,
            "sulfur_dry_mg_m2_day": S,
            "marine_exposure_index": m,
            "precipitation_mm": P,
        },
        description=(
            "ISO 9223 proxy: K·(RH/100)^k·exp(αT)·(1+βCl+γS)·(1+δ·marine)·(1+εP). "
            "RH dominates through TOW; Arrhenius term picks up temp; chloride "
            "and sulfur enter linearly."
        ),
    )


# FLOOD: runoff response on total water input, routed by terrain.
#
#   W   = P * (1 + m*T_max/20)       (warmth adds snowmelt to the rain)
#   C   = c0 + cs*(1 - AWC/250)      (less storage -> sheds a larger fraction)
#   TWI = ln(FA / (tan(slope) + eps))  (foundation.terrain form, exactly)
#   H_F = beta * W * C * (1 + g*TWI/12) / (1 + slope/15)
#
# Written over *perturbable pipeline inputs only*, per the platform
# convention: melt and saturation are pipeline-derived, so they enter
# through the inputs that drive them (T_max for melt, AWC for storage)
# rather than as free symbols. TWI is the literal foundation.terrain
# expression in flow accumulation and slope.
def _flood() -> AnalyticalModel:
    P = sp.Symbol("P", nonnegative=True)
    Tmax = sp.Symbol("T_{max}", real=True)
    AWC = sp.Symbol("AWC", positive=True)
    FA = sp.Symbol("FA", positive=True)
    slope = sp.Symbol("s", nonnegative=True)

    # Total water input: rain plus a temperature-driven melt contribution.
    W = P * (1 + sp.Rational(1, 2) * Tmax / 20)
    # Runoff coefficient: rises as available storage falls.
    C = sp.Rational(1, 4) + sp.Rational(35, 100) * (1 - AWC / 250)
    # Foundation TWI, verbatim.
    TWI = sp.log(FA / (sp.tan(slope * sp.pi / 180) + sp.Rational(1, 100)))

    beta = sp.Rational(1, 100)
    gamma = sp.Rational(1, 2)
    H = beta * W * C * (1 + gamma * TWI / 12) / (1 + slope / 15)
    return AnalyticalModel(
        hazard_key="flood",
        formula=H,
        symbols={
            "precipitation_mm": P,
            "temperature_max_c": Tmax,
            "awc_mm": AWC,
            "flow_accumulation": FA,
            "slope_deg": slope,
        },
        description=(
            "Runoff response on total water input, terrain-routed. "
            "beta*W*C*(1+gamma*TWI/12)/(1+slope/15), where "
            "W = P*(1+m*T_max/20) folds snowmelt into rain, "
            "C = c0+cs*(1-AWC/250) is the storage-driven runoff coefficient, "
            "and TWI = ln(FA/(tan(slope)+eps)) is the foundation.terrain form."
        ),
    )


def _frost_heave() -> AnalyticalModel:
    Tmin = sp.Symbol("T_{min}", real=True)
    Tmax = sp.Symbol("T_{max}", real=True)
    P = sp.Symbol("P", nonnegative=True)
    silt = sp.Symbol("f_{silt}", nonnegative=True)
    clay = sp.Symbol("f_{clay}", nonnegative=True)
    AWC = sp.Symbol("AWC", positive=True)

    # Frost susceptibility, verbatim from foundation.soil_state.
    FS = sp.Rational(85, 100) * silt + sp.Rational(30, 100) * clay
    # Water availability: saturating in precipitation against storage, so
    # a wetter day helps with diminishing returns rather than linearly.
    W = P / (P + AWC / 10)
    # Freezing intensity in degree-days/day; positive means freezing.
    D = -(Tmin + Tmax) / 2
    # The segregation-potential rate window: lensing peaks at a MODERATE
    # freezing intensity. This Gaussian is what makes dH/dT change sign -
    # colder helps up to the optimum and hurts past it - which no other
    # hazard in the roster does, and which the numeric pipeline reproduces.
    # Deliberately not equal to the manifest baseline D: sitting exactly
    # on the optimum would make dH/dT identically zero and the temperature
    # elasticities degenerate. The baseline sits just past it, on the
    # too-cold side.
    d_opt = sp.Rational(3, 1)
    sigma = sp.Rational(3, 1)
    rate_term = sp.exp(-((D - d_opt) ** 2) / (2 * sigma ** 2))

    beta = sp.Rational(1, 2)
    H = beta * FS * W * rate_term
    return AnalyticalModel(
        hazard_key="frost_heave",
        formula=H,
        symbols={
            "temperature_min_c": Tmin,
            "temperature_max_c": Tmax,
            "precipitation_mm": P,
            "silt_fraction": silt,
            "clay_fraction": clay,
            "awc_mm": AWC,
        },
        description=(
            "Ice-lens growth as susceptibility x water supply x a rate "
            "window. beta*FS*W*exp(-(D-d_opt)^2/(2*sigma^2)), where "
            "FS = 0.85*silt+0.30*clay is the foundation frost "
            "susceptibility, W = P/(P+AWC/10) is saturating water "
            "availability, and D = -(T_min+T_max)/2 is freezing "
            "intensity. The Gaussian is the Konrad-Morgenstern "
            "segregation potential: heave peaks at a moderate freezing "
            "rate, so dH/dT_min changes sign at D = d_opt."
        ),
    )


def _wet_dry() -> AnalyticalModel:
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
    # Evaporative demand, Hargreaves-shaped.
    Tmean = (Tmin + Tmax) / 2
    E = sp.sqrt(Tmax - Tmin) * (Tmean + sp.Rational(89, 5)) / 20
    # Swing amplitude in [0, 1): the IMBALANCE between supply and demand,
    # saturating against what the store can buffer. Squared rather than
    # absolute so it stays differentiable and so either direction of
    # imbalance drives a swing - a soil cycles hard whether the water or
    # the demand dominates. AWC enters the reference, not the numerator: a
    # deeper store absorbs the same imbalance into a smaller swing.
    imbalance = (P - E) ** 2
    buffer_ref = (sp.Rational(5, 1) + AWC / 50) ** 2
    A = imbalance / (imbalance + buffer_ref)
    # Amplitude-weighted damage. The exponent is the distinguishing
    # feature: it makes H superlinear in the swing, so dH/dP and dH/dclay
    # both grow with the swing rather than staying constant the way a
    # cycle-count model's would.
    m = sp.Rational(5, 2)
    beta = sp.Rational(60, 1)
    H = beta * (SS * A) ** m
    return AnalyticalModel(
        hazard_key="wet_dry",
        formula=H,
        symbols={
            "precipitation_mm": P,
            "temperature_min_c": Tmin,
            "temperature_max_c": Tmax,
            "clay_fraction": clay,
            "awc_mm": AWC,
        },
        description=(
            "Amplitude-weighted cyclic fatigue of soil moisture swings. "
            "beta*(SS*A)^m, where SS = (clay-0.2)/0.3 is the foundation "
            "shrink-swell susceptibility, A = (P-E)^2/(P+E+AWC/10)^2 is "
            "the supply/demand imbalance the store must absorb, and "
            "m = 2.5 makes damage superlinear in the swing. The exponent "
            "is the point: at m = 1 this collapses to a weighted cycle "
            "count, which ranks cells differently."
        ),
    )


def _salt_spray() -> AnalyticalModel:
    U = sp.Symbol("U", nonnegative=True)
    theta = sp.Symbol(r"\theta_w", real=True)
    d = sp.Symbol("d", nonnegative=True)
    P = sp.Symbol("P", nonnegative=True)
    bearing = sp.Symbol(r"\theta_c", real=True)

    # Whitecap source, Monahan & O'Muircheartaigh. The exponent is the one
    # literature-anchored number in the model and the reason dH/dU is so
    # steep: a handful of windy days dominates the annual salt budget.
    W = sp.Rational(384, 100000000) * sp.Max(U - 3, 0) ** sp.Rational(341, 100)
    # Onshore gate: squared cosine of the angle between the wind bearing and
    # the bearing to the coast. This is what makes salt delivery an
    # INTERSECTION of strong wind and onshore flow rather than a property of
    # location, so dH/dtheta_w is large near the lobe edge and zero once the
    # wind has swung offshore.
    A = sp.Max(sp.cos((theta - bearing) * sp.pi / 180), 0) ** 2
    # Inland transport, with the decay length stretching with wind speed.
    L = 2 * (1 + U / 10)
    C = W * A * sp.exp(-d / L)
    # Net surface retention: rain scavenges salt down but also washes it
    # off, so the response is NON-MONOTONIC in P with a maximum at light
    # rain. dH/dP therefore changes sign - no other hazard here does that
    # for precipitation.
    scavenge = 1 + P / (P + 3)
    washoff = 1 - sp.Rational(9, 10) * sp.Max(P - 1, 0) / (sp.Max(P - 1, 0) + 8)
    H = 40 * C * scavenge * washoff
    return AnalyticalModel(
        hazard_key="salt_spray",
        formula=H,
        symbols={
            "wind_speed_mps": U,
            "wind_direction_deg": theta,
            "distance_to_coast_km": d,
            "precipitation_mm": P,
            "coast_bearing_deg": bearing,
        },
        description=(
            "Marine aerosol generation, transport and retention. "
            "40*W*A*exp(-d/L)*scavenge*washoff, where "
            "W ~ max(U-3,0)^3.41 is the Monahan whitecap source, "
            "A = max(cos(theta_w - theta_c),0)^2 is the onshore gate, "
            "L = 2*(1+U/10) is the wind-stretched decay length, and the "
            "scavenge/washoff pair makes H non-monotonic in P with a "
            "maximum at light rain. Two sign changes no other hazard has: "
            "dH/dP flips, and dH/dtheta_w vanishes once the wind is "
            "offshore however hard it blows."
        ),
    )


def _wind_fatigue() -> AnalyticalModel:
    U = sp.Symbol("U", nonnegative=True)
    d = sp.Symbol("d", positive=True)
    z0 = sp.Symbol("z_0", positive=True)
    zeta = sp.Symbol(r"\zeta", nonnegative=True)
    T = sp.Symbol("T", real=True)

    # Turbulence intensity from roughness (neutral log law), and the
    # suppression it causes. This is why dH/dz_0 is NEGATIVE - rough terrain
    # protects, the opposite of the Wind Loading model's sign.
    TI = 1 / sp.log(10 / z0)
    S = 1 / (1 + (TI / sp.Rational(15, 100)) ** 3)
    # Excitation window over speed, centred on the aeolian band. A Gaussian
    # about 4 m/s stands in for the band, which is what makes dH/dU change
    # sign: more wind helps up to the band and hurts past it.
    W = sp.exp(-((U - 4) ** 2) / (2 * 3 ** 2))
    # Strouhal shedding frequency, and the tension rise on cooling.
    f = sp.Rational(185, 1000) * U / d
    F_T = 1 + sp.Rational(1, 100) * (15 - T)
    # Amplitude and clamp bending strain.
    amplitude = sp.Rational(1, 2) * W * S * F_T * (1 - zeta)
    eps = 500 * amplitude * d * f
    # Cycles scale with frequency, and the S-N curve is steep. No endurance
    # limit here: a Max() cut-off would make the derivative zero almost
    # everywhere and the elasticities uninformative, so the analytical twin
    # is the power law ALONE and the pipeline owns the limit.
    # The leading constant only puts H on the same order as the other
    # hazards' baselines so the Key Drivers magnitudes are comparable.
    H = 4 * (eps / 200) ** 5 * (f / 20)
    return AnalyticalModel(
        hazard_key="wind_fatigue",
        formula=H,
        symbols={
            "wind_speed_mps": U,
            "conductor_diameter_m": d,
            "z0_m": z0,
            "damping_index": zeta,
            "temperature_mean_c": T,
        },
        description=(
            "Aeolian-vibration fatigue. (eps/200)^5 * (f/20) / 1000, where "
            "eps = 500*A*d*f is the clamp bending strain, "
            "A = 0.5*W*S*F_T*(1-zeta) the amplitude, "
            "W = exp(-(U-4)^2/18) the aeolian excitation window, "
            "S = 1/(1+(TI/0.15)^3) the turbulence suppression with "
            "TI = 1/ln(10/z_0), and f = 0.185*U/d the Strouhal frequency. "
            "Two signs that invert the Wind Loading model: dH/dU changes "
            "sign at the top of the band, and dH/dz_0 is NEGATIVE - rough "
            "terrain protects. The pipeline's endurance limit is "
            "deliberately omitted here; a cut-off would zero the "
            "derivatives almost everywhere."
        ),
    )


def _thermal_sag() -> AnalyticalModel:
    Ta = sp.Symbol("T_a", real=True)
    U = sp.Symbol("U", nonnegative=True)
    Q = sp.Symbol("Q", nonnegative=True)
    I = sp.Symbol("I", nonnegative=True)  # noqa: E741 - matches the physics
    L = sp.Symbol("L", positive=True)
    Hh = sp.Symbol("H_h", positive=True)

    d = sp.Rational(28, 1000)
    # Heat in: Joule plus absorbed sunlight, per unit length.
    q_in = I ** 2 * sp.Rational(7, 100000) + sp.Rational(1, 2) * Q * d
    # Cooling conductance per degree. The U^0.6 term is the whole point:
    # it rises fastest near zero, so dH/dU is LARGE and NEGATIVE at low
    # wind and nearly flat at high wind. Wind is protective here, which
    # inverts the sign the Wind Loading model carries.
    conductance = d * (
        sp.Rational(36, 10) + sp.Rational(21, 10) * (U / d) ** sp.Rational(6, 10)
    )
    t_cond = Ta + q_in / conductance
    # Thermal elongation and the parabolic catenary sag.
    elong = sp.Rational(23, 1000000) * (t_cond - 20)
    s0 = sp.Rational(25, 1000)
    sag = L * sp.sqrt(sp.Rational(3, 8) * ((sp.Rational(8, 3)) * s0 ** 2 + elong))
    # Clearance against a 7 m design minimum, through a logistic.
    margin = Hh - sag - 7
    H = 1 / (1 + sp.exp(margin / sp.Rational(1, 2)))
    return AnalyticalModel(
        hazard_key="thermal_sag",
        formula=H,
        symbols={
            "temperature_max_c": Ta,
            "wind_speed_mps": U,
            "radiation_wm2": Q,
            "current_a": I,
            "span_m": L,
            "attachment_height_m": Hh,
        },
        description=(
            "Conductor heat balance -> thermal elongation -> catenary sag "
            "-> clearance violation. sigmoid(-(H_h - S - 7)/0.5) with "
            "S = L*sqrt(3/8*(8/3*s0^2 + alpha*(T_c-20))) and "
            "T_c = T_a + (I^2*R + 0.5*Q*d)/(d*(3.6 + 2.1*(U/d)^0.6)). "
            "Two things no air-temperature model has: dH/dU is NEGATIVE "
            "(wind is protective, inverting the Wind Loading sign) and "
            "steepest near calm because of the 0.6 exponent; and dH/dL is "
            "large, so geometry not temperature decides violations."
        ),
    )


def _galloping() -> AnalyticalModel:
    T = sp.Symbol("T", real=True)
    U = sp.Symbol("U", nonnegative=True)
    Phi = sp.Symbol("phi", real=True)      # wind direction
    Beta = sp.Symbol("beta", real=True)    # line bearing
    W = sp.Symbol("W", nonnegative=True)   # ice load index
    L = sp.Symbol("L", positive=True)
    Sg = sp.Symbol("s", positive=True)     # sag fraction
    P = sp.Symbol("P", positive=True)      # phase spacing
    E = sp.Symbol("E", nonnegative=True)   # wind exposure

    # Deposit SHAPE. Gaussian on temperature about the wet-growth optimum,
    # times a wind bias (stronger wind drives a more eccentric windward
    # crescent). dH/dT is therefore NON-MONOTONIC and changes sign at -1 C:
    # no other cold-weather hazard in the platform does that.
    ecc = sp.exp(-(T + 1) ** 2 / 18) * U / (U + 5)
    # Den Hartog. The (W/1)*exp(-W/2) factor is the crux: it peaks at W = 2
    # and decays, so the stability margin is most negative at MODERATE ice
    # and positive at both trace and heavy loads. dH/dW changes sign - a
    # heavier deposit can be safer, which is why ranking on the Ice hazard
    # index gets the galloping order wrong.
    margin = 1 - 6 * ecc * (W * sp.exp(-W / 2))
    instab = 1 / (1 + sp.exp(margin / sp.Rational(2, 5)))
    # Only the crosswind component changes the angle of attack.
    cross = U * sp.Abs(sp.sin((Phi - Beta) * sp.pi / 180))
    # Smooth analogue of the plateau excitation window in
    # kernels.galloping_wind_window. The plateau's interior derivative is
    # exactly zero, so the product of logistics is used here to keep the
    # BAND EDGES - where the sensitivity actually lives - differentiable.
    # Smooth band, times a ramp that vanishes at zero crosswind - without
    # the ramp a logistic edge still returns ~0.22 with the wind blowing
    # straight along the line, understating exactly the orientation effect
    # this hazard is here to capture. Matches the shifted lower tail in
    # kernels.galloping_wind_window.
    window = (1 - sp.exp(-cross / 2)) * (
        1 / (1 + sp.exp(-(cross - 5) / 4))
    ) * (1 / (1 + sp.exp(-(20 - cross) / 4)))
    # Smooth analogue of the clipped presence ratio min(W/0.5, 1).
    presence = 1 - sp.exp(-2 * W)
    onset = instab * window * presence * (1 - sp.Rational(2, 5) * (1 - E))
    # Amplitude is a SPAN property (the cap in the kernel is dropped here to
    # stay differentiable); contact is a SPACING property.
    amp = sp.Rational(1, 10) * onset * L * sp.sqrt(Sg)
    H = 1 / (1 + sp.exp(-(amp - P) / sp.Rational(4, 5)))
    return AnalyticalModel(
        hazard_key="galloping",
        formula=H,
        symbols={
            "temperature_mean_c": T,
            "wind_speed_mps": U,
            "wind_direction_deg": Phi,
            "line_bearing_deg": Beta,
            "ice_load_index": W,
            "span_m": L,
            "sag_fraction": Sg,
            "phase_spacing_m": P,
            "wind_exposure": E,
        },
        description=(
            "Ice deposit shape -> Den Hartog stability margin -> crosswind "
            "excitation -> amplitude -> phase contact. "
            "sigmoid((0.1*onset*L*sqrt(s) - P)/0.8) with "
            "onset = sigmoid(-margin/0.4)*window(U*|sin(phi-beta)|)"
            "*(1-exp(-2W))*(1-0.4*(1-E)) and "
            "margin = 1 - 6*e(T,U)*W*exp(-W/2). "
            "Two sign changes no other hazard has: dH/dW flips sign because "
            "W*exp(-W/2) peaks at W=2, so a HEAVIER ice load can be safer; "
            "and dH/dU flips because the crosswind window is a band, so a "
            "gale is safer than a moderate breeze. dH/dbeta is nonzero at "
            "fixed weather - orientation alone removes the hazard."
        ),
    )


# ---------------------------------------------------------------------------
# EXACT models - these are the production mathematics, not a simplification
# ---------------------------------------------------------------------------
def _ice_accretion() -> AnalyticalModel:
    """Jones (1998) freezing-rain accretion, exactly as the kernel computes it.

    Unlike every composite index in this module, this has a closed form, so the
    equation the dashboard renders is the equation that runs:

        W    = 0.067 (P/h)^0.846                    liquid water content, g/m^3
        R_eq = h sqrt((P/h)^2 + (3.6 v W)^2) / (pi rho_i)      radial ice, mm

    The quadrature is the model's central assumption - the vertical
    precipitation flux and the horizontal droplet flux arrive on different faces
    of the cylinder, so they add in quadrature rather than linearly.
    """
    P = sp.Symbol("P", nonnegative=True)
    v = sp.Symbol("v", nonnegative=True)
    h = sp.Symbol("h", positive=True)
    rho_i = sp.Rational(9, 10)
    rate = P / h
    W = sp.Rational(67, 1000) * rate ** sp.Rational(846, 1000)
    R_eq = h * sp.sqrt(rate**2 + (sp.Rational(18, 5) * v * W) ** 2) / (sp.pi * rho_i)
    return AnalyticalModel(
        hazard_key="ice_accretion",
        formula=R_eq,
        symbols={
            "freezing_precipitation_mm": P,
            "wind_speed_mps": v,
            "accretion_hours": h,
        },
        description=(
            "Jones (1998) equivalent radial ice thickness, the basis of the "
            "CRREL ice-load maps and ASCE 74. EXACT - this is the production "
            "formula. R_eq = h*sqrt((P/h)^2 + (3.6*v*W)^2)/(pi*0.9) with "
            "W = 0.067*(P/h)^0.846. Note dR/dh > 0: for a FIXED total depth a "
            "longer event accretes MORE, because W is sublinear in the rate."
        ),
        exact=True,
    )


def _corrosion_rate() -> AnalyticalModel:
    """ISO 9223:2012 Annex B first-year corrosion rate for carbon steel.

    Also closed-form, also exactly what the kernel computes. The two terms are
    the sulfur and chloride pathways and they ADD, which is why an industrial
    coastal site is worse than either exposure alone.

    ``f_St`` changes sign at 10 C - below it, warming speeds the reaction; above
    it, the surface dries faster and time of wetness falls - so the temperature
    derivative of the sulfur term flips sign there. This module uses the
    above-10 C branch, which is the one most US sites sit in on an annual mean.
    """
    Pd = sp.Symbol("P_d", nonnegative=True)
    Sd = sp.Symbol("S_d", nonnegative=True)
    RH = sp.Symbol("RH", nonnegative=True)
    T = sp.Symbol("T", real=True)
    f_st = sp.Rational(-54, 1000) * (T - 10)
    sulfur = sp.Rational(177, 100) * Pd ** sp.Rational(52, 100) * sp.exp(
        sp.Rational(2, 100) * RH + f_st,
    )
    chloride = sp.Rational(102, 1000) * Sd ** sp.Rational(62, 100) * sp.exp(
        sp.Rational(33, 1000) * RH + sp.Rational(4, 100) * T,
    )
    return AnalyticalModel(
        hazard_key="corrosion_rate",
        formula=sulfur + chloride,
        symbols={
            "sulfur_deposition_mg_m2_day": Pd,
            "chloride_deposition_mg_m2_day": Sd,
            "relative_humidity_mean_pct": RH,
            "temperature_mean_c": T,
        },
        description=(
            "ISO 9223:2012 Annex B, first-year carbon-steel corrosion rate in "
            "um/yr. EXACT - this is the production formula, for the T > 10 C "
            "branch of f_St. r = 1.77 Pd^0.52 exp(0.020 RH + f_St) + "
            "0.102 Sd^0.62 exp(0.033 RH + 0.040 T). Inputs are ANNUAL AVERAGES "
            "and the output is a first-year rate."
        ),
        exact=True,
    )


ANALYTICAL_MODELS: dict[str, AnalyticalModel] = {
    m.hazard_key: m for m in (
        _wind(), _drought(), _ice(), _snow(), _soil(), _thermal(), _corrosion(),
        _flood(), _frost_heave(), _wet_dry(), _salt_spray(),
        _wind_fatigue(), _thermal_sag(), _galloping(),
    )
}


#: Standards-based closed forms, keyed by their own name rather than a hazard's.
#:
#: These are deliberately NOT in :data:`ANALYTICAL_MODELS`. That dict is keyed by
#: hazard and every entry is required to have a matching parameter manifest -
#: three separate guards enforce it, and they are right to: an analytical symbol
#: with no manifest parameter cannot be evaluated against a baseline and fails at
#: render time rather than at the contract. These entries satisfy neither
#: condition, because they describe a QUANTITY a hazard produces rather than the
#: hazard index itself, so they live here and keep those guards at full strength.
EXACT_MODELS: dict[str, AnalyticalModel] = {
    model.hazard_key: model
    for model in (_ice_accretion(), _corrosion_rate())
}


#: Hazard key -> the EXACT models that belong on that hazard's page, with a
#: representative baseline to evaluate them at.
#:
#: The dashboards pick their main model with ``ANALYTICAL_MODELS.get(spec.key)``,
#: which can only ever find a surrogate keyed by the hazard's own name. These
#: standards-based closed forms have their own keys, so without this mapping the
#: only EXACT mathematics in the platform would never appear on a page.
EXACT_MODELS_BY_HAZARD: dict[str, tuple[tuple[str, dict[str, float]], ...]] = {
    "ice": ((
        "ice_accretion",
        {
            "freezing_precipitation_mm": 25.0,
            "wind_speed_mps": 10.0,
            "accretion_hours": 12.0,
        },
    ),),
    "corrosion": ((
        "corrosion_rate",
        {
            "sulfur_deposition_mg_m2_day": 10.0,
            "chloride_deposition_mg_m2_day": 100.0,
            "relative_humidity_mean_pct": 80.0,
            "temperature_mean_c": 15.0,
        },
    ),),
}


def exact_models_for(hazard_key: str) -> list[tuple[AnalyticalModel, dict[str, float]]]:
    """The exact models to render on ``hazard_key``'s page, with baselines."""
    return [
        (EXACT_MODELS[key], baseline)
        for key, baseline in EXACT_MODELS_BY_HAZARD.get(hazard_key, ())
    ]


def analytical_table(hazard_key: str, baseline: dict[str, float]) -> list[dict]:
    """One row per tracked parameter with symbolic + numeric derivatives.

    Each row: ``parameter``, ``partial_latex``, ``analytical_dH_dx``,
    ``analytical_elasticity``, ``formula_latex``. Used by the dashboard to
    render the analytical/numerical comparison table.
    """
    if hazard_key not in ANALYTICAL_MODELS:
        return []
    model = ANALYTICAL_MODELS[hazard_key]
    H0 = model.evaluate(baseline)
    rows = []
    for pname in model.symbols:
        if pname not in baseline:
            continue
        try:
            d = model.evaluate_partial(pname, baseline)
        except Exception:
            d = float("nan")
        x0 = float(baseline[pname])
        elasticity = (x0 / H0) * d if H0 else float("nan")
        rows.append(
            {
                "parameter": pname,
                "formula_latex": model.formula_latex(),
                "partial_latex": model.partial_latex(pname),
                "analytical_dH_dx": d,
                "analytical_elasticity": elasticity,
            }
        )
    return rows
