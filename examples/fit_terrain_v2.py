"""Decide whether DEM terrain parameters earn a place in a hazard composite.

``fit_drought_weights.py`` re-weighted the five terms the drought index already
has, and said what it was not doing:

    the feature SET is left alone - a richer set of the model's outputs reached
    0.818 out-of-fold against 0.776 for the re-weighted five, so changing which
    terms the composite uses has more headroom than re-weighting the ones it
    has. That is a model change rather than a calibration, and is not attempted
    here.

This is that model change, for one specific class of new term: the terrain
parameters that :mod:`hazard_platform.sources.dem` measures and that the
platform previously did not have at all. Measured per H3 cell on Rhode Island,
elevation and slope together account for under 1 % of the variance in
hillslope position, direction, routed flow and total curvature - so this is
information the existing terms could not carry at any resolution, which makes
it worth a fit rather than merely a correlation.

Whether it is worth *shipping* is a different question, and this script is
built around five ways of getting that wrong.

**1. A county-level static feature can fit county identity.** There are 50
counties and 169 drought onsets. A static predictor has 50 independent values,
and with enough of them a fit can memorise which counties happened to have
onsets in the sample. Blocking by state holds out roughly five counties at a
time, so a term that only works by memorising them cannot survive.

**2. A gain has to be measured against what nothing buys.** Any extra degree of
freedom raises in-sample fit, and with a small event count it can raise
out-of-fold scores too. So the selection runs against a NOISE FLOOR:
``--noise-trials`` random **county-level** columns - one value repeated down all
of a county's rows, exactly the structure a static terrain parameter has - put
through the identical procedure. A terrain term earns its place only if it beats
what random county numbers buy.

Measured, the floor comes out *negative*: on synthetic panels with no county
effect, random columns cost -0.006 AUC at 254 events and -0.002 at 1531,
because blocked CV plus the ridge penalise the spare degree of freedom rather
than rewarding it. That is the control working, not failing - it says the
procedure is not handing out free AUC. It also means the noise floor alone is
not a sufficient gate, which is what 3b is for.

**3. Fitting the sign is fitting.** Each parameter's orientation - whether more
of it means more hazard or less - is **pre-registered** in
:data:`DROUGHT_ORIENTATION` with a physical reason, not chosen by what helps.
If the physical sign is wrong the fit gives the term a weight near zero, which
is itself informative. Letting the data pick the sign would double the
effective search space and turn a 50-county roster into a sign-fitting
exercise.

**3b. A gain smaller than the uncertainty is not a gain.** The noise p90 comes
out negative in every regime measured - blocked CV and the ridge penalise a
spare degree of freedom rather than rewarding it - so a floor set only by noise
degenerates to "any gain at all". A minimum effect size (``--min-effect``,
default 0.005 AUC) is applied on top, and the baseline's fold standard error is
printed beside it so a reported gain can be read against the uncertainty it has
to beat. On drought that standard error is near 0.03, so 0.005 is deliberately
permissive: it excludes noise-level gains and nothing else.

**4. A moving weight is not a fitted weight.** Reported with the same
stability gate ``fit_drought_weights.py`` uses: a weight that swings between
folds is fitted to those folds rather than to the physics and does not ship,
however good the mean looks.

One known leak, stated because it is small rather than absent: terrain features
are min-max normalized across the whole roster, so a fold's range leaks into
its training. The leak is a range only - it cannot reorder rows within a fold -
and the noise control is subject to exactly the same leak, so the comparison
against it remains fair.

Usage::

    python examples/fit_terrain_v2.py --hazard drought [--noise-trials 20]
    python examples/fit_terrain_v2.py --hazard drought --max-terms 3
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))

from county_terrain import load_or_build

from hazard_platform.validation import fitting as F
from hazard_platform.validation import metrics as M

logger = logging.getLogger(__name__)

OUTPUT = Path(__file__).parent / "demo_outputs" / "terrain_v2"
DEMO = Path(__file__).parent / "demo_outputs"
DROUGHT_SAMPLE = DEMO / "drought_validation" / "sample.parquet"
STORM_SAMPLE = DEMO / "storm_events_validation" / "sample.parquet"
STORM_CACHE = DEMO / "cache" / "validation"
TERRAIN_CACHE = OUTPUT / "county_terrain_10m.parquet"

#: The five terms the shipped drought composite is built from.
DROUGHT_COMPONENTS = (
    "component_cwd_medium_n",
    "component_spei_long_n",
    "component_dryness_persistence_n",
    "component_chronic_n",
    "component_shrink_swell_n",
)

#: **Pre-registered orientations.** ``+1`` means more of the parameter is more
#: drought hazard; ``-1`` means less. Chosen from the physics before any fit was
#: run, for the reason in the module docstring. A parameter whose physical sign
#: is genuinely ambiguous is given the sign the hydrology implies and allowed to
#: come out with a weight near zero.
DROUGHT_ORIENTATION: dict[str, tuple[int, str]] = {
    # Water goes downhill and leaves. Steep, convex, ridge-top, well-drained
    # ground dries first; hollows, flat ground and valley floors hold water.
    "slope_deg": (+1, "steeper ground sheds water before it can infiltrate"),
    "slope_frac_gt_10": (+1, "the steep fraction sheds rather than infiltrates"),
    "twi": (-1, "wetness index: high TWI is a convergent, saturated site"),
    "hand_m": (+1, "height above the channel is distance from the water table"),
    "flow_accumulation": (-1, "upslope contributing area delivers water"),
    "spi": (+1, "stream power marks erosive, thin-soiled transport reaches"),
    "plan_curvature": (-1, "positive plan curvature is a converging hollow"),
    "profile_curvature": (+1, "convex ground accelerates flow off the site"),
    "total_curvature": (+1, "net convexity sheds"),
    "tpi_30m": (+1, "local ridge position drains in every direction"),
    "tpi_150m": (+1, "hillslope-scale ridge position"),
    "tpi_500m": (+1, "upper-hillslope position"),
    "tpi_2000m": (+1, "landscape-scale upland position"),
    # Energy delivered to the surface drives the demand half of the balance.
    "heat_load_index": (+1, "direct-beam radiation load drives evaporation"),
    "northness": (-1, "north-facing ground is cooler and evaporates less"),
    "eastness": (-1, "morning sun lands on dew, afternoon sun on dry ground"),
    "sky_view_factor": (+1, "open sky is both insolation and ventilation"),
    "shelter_sx_deg": (-1, "upwind shelter reduces advective drying"),
    # Surface character.
    "roughness_m": (+1, "broken ground holds less continuous soil mantle"),
    "vrm": (+1, "ruggedness as a proxy for thin, discontinuous soils"),
    "elevation_m": (-1, "orographic precipitation and cooler temperatures"),
    "elevation_range_m": (+1, "internal relief means more of the box is slope"),
    "elevation_std_m": (+1, "relief, as above"),
    "slope_std_deg": (+1, "heterogeneous slope means more well-drained ground"),
    "slope_max_deg": (+1, "the steepest ground in the box"),
    "slope_frac_gt_5": (+1, "the moderately steep fraction"),
    "slope_frac_gt_20": (+1, "the very steep fraction"),
    "aspect_consistency": (0, "no physical direction; a shape statistic"),
    "flow_accumulation_max": (-1, "the channel in the box delivers water"),
    # Between-cell spread, each named explicitly; see SPREAD_SUFFIX.
    "elevation_m_across_cells_std": (
        +1, "spread: a county with relief has more well-drained ground that "
            "dries first than a uniform plain does",
    ),
    "slope_deg_across_cells_std": (
        +1, "spread: as above, expressed as slope rather than height",
    ),
    "twi_across_cells_std": (
        -1, "spread: a mix of wetness classes means some of the county stays "
            "wet through a dry spell",
    ),
    "hand_m_across_cells_std": (
        -1, "spread: part of the county sits near its water table",
    ),
}

#: Between-cell spread columns are only candidates where a target's table names
#: them EXPLICITLY, with their own sign and reason.
#:
#: This replaces a global ``SPREAD_SIGN = +1`` that applied to every spread
#: column whose base parameter appeared in the table - and it was a hole big
#: enough to drive the heat result through. ``slope_deg`` is deliberately 0 for
#: excessive heat ("no first-principles link to an excessive-heat advisory"),
#: but ``slope_deg_across_cells_std`` was resurrected at +1 anyway, because the
#: spread branch overwrote the base sign before the zero check could drop it.
#: It then came second in the heat selection at +0.0102 with no physical
#: justification whatsoever.
#:
#: A global spread sign was never defensible in any case. "More heterogeneous
#: ground" means different things per hazard - mixed slope puts steep catchment
#: above flat receivers for flood, and means nothing at all for a heat advisory
#: - so asserting one direction for all of them is the same mistake as sharing
#: one orientation table across five hazards, one level down.
SPREAD_SUFFIX = "_across_cells_std"


@dataclass(frozen=True)
class Candidate:
    """One oriented, normalized terrain feature ready for the composite.

    ``form`` is ``"static"`` for the terrain value on its own and
    ``"interaction"`` for terrain multiplied by a dynamic [0, 1] signal.

    The distinction is the most important modelling choice in this script. A
    purely static term added to a composite shifts a cell's index by a constant,
    so it can only reorder cells against each other - it cannot change how
    strongly that cell responds to weather, and within one cell it changes no
    ranking at all. The interaction form is the one that says "this ground turns
    a given dry spell into more drought", which is what terrain physically does.

    It is also the form the model already uses for its one static input:
    ``shrink_swell_exposure`` is ``clay_susceptibility * dryness``, not
    ``clay + dryness``. So the interaction is the shape the composite was built
    to accept, and testing only the additive form would have been testing the
    wrong hypothesis.
    """

    column: str
    source: str
    sign: int
    reason: str
    form: str = "static"


def orient_and_normalize(
    frame: pd.DataFrame,
    columns: list[str],
    orientation: dict[str, tuple[int, str]],
    *,
    modulator: str | None = None,
) -> tuple[pd.DataFrame, list[Candidate]]:
    """Add a ``terrain_<name>_n`` column per parameter, in [0, 1], hazard-oriented.

    A parameter with orientation 0, or one that is constant across the roster,
    is dropped: a constant column makes the design matrix singular, which a
    fit reports as a convergence failure rather than as the data problem it is.
    """
    out = frame.copy()
    candidates: list[Candidate] = []
    for column in columns:
        # A spread column has to be named in its own right. Deriving its sign
        # from the base parameter's would let a parameter the target has
        # explicitly zeroed back in through the side door; see SPREAD_SUFFIX.
        if column not in orientation:
            continue
        sign, reason = orientation[column]
        if sign == 0:
            continue
        values = out[column].to_numpy(dtype=float)
        finite = np.isfinite(values)
        if finite.sum() < 2:
            continue
        low, high = float(np.nanmin(values)), float(np.nanmax(values))
        if not np.isfinite(low) or not np.isfinite(high) or high - low <= 0:
            continue
        scaled = (values - low) / (high - low)
        # Missing terrain becomes the roster median rather than 0: 0 is the
        # minimum of the scale, so filling with it would assert that an
        # unmeasured county is the most extreme one in the roster.
        scaled = np.where(finite, scaled, float(np.nanmedian(scaled[finite])))
        name = f"terrain_{column}_n"
        oriented = scaled if sign > 0 else 1.0 - scaled
        out[name] = oriented
        candidates.append(Candidate(name, column, sign, reason, "static"))
        if modulator is not None and modulator in out.columns:
            dynamic = np.clip(
                out[modulator].to_numpy(dtype=float), 0.0, 1.0,
            )
            dynamic = np.nan_to_num(dynamic, nan=0.0)
            inter = f"terrain_{column}_x_{modulator}"
            out[inter] = oriented * dynamic
            candidates.append(
                Candidate(inter, column, sign, f"{reason} (modulating {modulator})",
                          "interaction"),
            )
    return out, candidates


def deduplicate_pool(
    frame: pd.DataFrame,
    candidates: list[Candidate],
    *,
    max_abs_r: float = 0.95,
) -> list[Candidate]:
    """Drop near-duplicate candidates, using the PREDICTORS only.

    Several of the terrain parameters are restatements of each other -
    ``slope_frac_gt_5``, ``slope_std_deg``, ``elevation_range_m`` and
    ``slope_max_deg`` all mostly say "this box is steep" - and each one costs a
    full blocked fit per forward-selection step. Keeping one of each cluster
    cuts the search without losing information.

    This looks at correlations **between candidates** and never at the label,
    so it cannot leak outcome information into the selection. That distinction
    is the whole reason it is safe: screening candidates by their own AUC
    against the label would be selection on the data being used to score, and
    would make the out-of-fold number optimistic in a way the noise floor could
    not detect.

    The first candidate in each cluster wins, so the order of
    :data:`PARAMETERS` decides which survives; it is ordered with the more
    directly physical quantities first.
    """
    kept: list[Candidate] = []
    columns: list[np.ndarray] = []
    for candidate in candidates:
        values = frame[candidate.column].to_numpy(dtype=float)
        if not np.isfinite(values).any() or np.nanstd(values) == 0.0:
            continue
        duplicate = False
        for other, existing in zip(kept, columns, strict=True):
            if other.form != candidate.form:
                continue
            with np.errstate(invalid="ignore"):
                r = np.corrcoef(values, existing)[0, 1]
            if np.isfinite(r) and abs(r) >= max_abs_r:
                duplicate = True
                break
        if not duplicate:
            kept.append(candidate)
            columns.append(values)
    return kept


def forward_select(
    frame: pd.DataFrame,
    baseline_features: tuple[str, ...],
    pool: list[str],
    label: str,
    group: str,
    *,
    max_terms: int,
    ridge: float,
    min_gain: float | dict[str, float],
    ranking: list[tuple[str, float]] | None = None,
) -> list[tuple[str, float, float]]:
    """Greedily add the term that most improves out-of-fold AUC.

    Returns ``(column, auc, gain)`` per accepted step. Stops when no remaining
    term gains at least ``min_gain``, which is where the noise floor is wired
    in: pass the floor measured on random columns and nothing weaker than
    chance can be accepted.

    ``ranking``, if given, is filled with every candidate's first-step
    ``(column, gain)``. A rejection is far more informative with it: "the best
    term gained +0.004 against a +0.005 floor" and "nothing gained anything"
    are different findings, and without the ranking they print identically.
    """
    chosen: list[tuple[str, float, float]] = []
    features = tuple(baseline_features)
    current = F.blocked_fit(frame, features, label, group, ridge=ridge).auc_mean
    remaining = list(pool)
    while len(chosen) < max_terms and remaining:
        scored: list[tuple[float, str]] = []
        for column in remaining:
            trial = F.blocked_fit(
                frame, (*features, column), label, group, ridge=ridge,
            )
            if np.isfinite(trial.auc_mean):
                scored.append((trial.auc_mean, column))
        if not scored:
            break
        if ranking is not None and not ranking:
            ranking.extend(
                sorted(
                    ((column, auc - current) for auc, column in scored),
                    key=lambda pair: pair[1],
                    reverse=True,
                ),
            )
        best_auc, best_column = max(scored)
        gain = best_auc - current
        # Each candidate is judged against the floor for ITS OWN form: a static
        # county-level column and a terrain-by-weather interaction are different
        # kinds of degree of freedom and do not buy the same amount by chance.
        floor_for_best = (
            min_gain if isinstance(min_gain, float)
            else min_gain.get(best_column, max(min_gain.values(), default=0.0))
        )
        if gain < floor_for_best:
            break
        chosen.append((best_column, best_auc, gain))
        features = (*features, best_column)
        current = best_auc
        remaining.remove(best_column)
    return chosen


def noise_floor(
    frame: pd.DataFrame,
    baseline_features: tuple[str, ...],
    label: str,
    group: str,
    unit: str,
    *,
    trials: int,
    ridge: float,
    seed: int = 0,
    modulator: str | None = None,
) -> dict[str, float]:
    """What a single RANDOM county-level column buys, as a distribution.

    The control that makes a gain interpretable. The random column is drawn per
    *county*, not per row, so it has exactly the structure a real terrain
    feature has - one value repeated across all of that county's rows - and
    therefore exactly the same capacity to fit county identity.

    With ``modulator`` set, the random county value is multiplied by that
    dynamic signal, which is the matched control for an interaction candidate.
    An interaction term varies in time as well as in space, so it is a
    different kind of degree of freedom from a static column and must not be
    judged against the static column's floor.
    """
    rng = np.random.default_rng(seed)
    units = frame[unit].to_numpy()
    distinct = np.unique(units)
    base = F.blocked_fit(frame, baseline_features, label, group, ridge=ridge).auc_mean
    gains: list[float] = []
    work = frame.copy()
    dynamic = None
    if modulator is not None and modulator in work.columns:
        dynamic = np.nan_to_num(
            np.clip(work[modulator].to_numpy(dtype=float), 0.0, 1.0), nan=0.0,
        )
    for trial in range(trials):
        draw = dict(zip(distinct, rng.random(distinct.size), strict=True))
        drawn = np.array([draw[u] for u in units], dtype=float)
        work["_noise_n"] = drawn if dynamic is None else drawn * dynamic
        got = F.blocked_fit(
            work, (*baseline_features, "_noise_n"), label, group, ridge=ridge,
        )
        if np.isfinite(got.auc_mean):
            gains.append(got.auc_mean - base)
        logger.debug("noise trial %d/%d", trial + 1, trials)
    array = np.array(gains) if gains else np.array([0.0])
    return {
        "baseline_auc": float(base),
        "trials": float(array.size),
        "mean_gain": float(array.mean()),
        "std_gain": float(array.std(ddof=1)) if array.size > 1 else 0.0,
        "p90_gain": float(np.percentile(array, 90)),
        "max_gain": float(array.max()),
    }


#: Fraction of a target's own fold standard error that a gain must also clear.
#:
#: The absolute ``--min-effect`` is a fixed 0.005, and that turned out to be
#: too blunt: on the county-footprint drought fit a term cleared it at +0.0051,
#: a margin of **0.0001** against a fold standard error of 0.0282 - a gain 5.5
#: times smaller than the uncertainty on the baseline it was improving.
#:
#: Scaling with the fold standard error adapts the bar to how well each target
#: is measured. Half a standard error is the bar used here: it is the point at
#: which a gain is a visible fraction of the uncertainty rather than lost
#: inside it, and after five successive artefacts cleared weaker bars it is the
#: conservative direction to err in.
MIN_EFFECT_FOLD_SE_FRACTION = 0.5

#: Expected maximum of N standard normal draws, for the candidate-count
#: adjustment in :func:`selection_adjusted_floor`. Linear interpolation over
#: this table is accurate to a few hundredths across the range that matters.
_EXPECTED_MAX_Z = {1: 0.00, 2: 0.56, 5: 1.16, 10: 1.54, 20: 1.87, 50: 2.25,
                   100: 2.51, 200: 2.75}


def selection_adjusted_floor(measured: dict[str, float], n_candidates: int) -> float:
    """Raise a single-column noise floor to account for picking the best of N.

    The gap this closes: :func:`noise_floor` measures what **one** random
    county column buys, but forward selection takes the **best of 41**. The
    maximum of many draws sits well above any one of them, so a floor built
    from single draws is too low by construction - and the more candidates, the
    worse it gets, which is the opposite of what a multiple-comparison
    adjustment should do.

    Estimated parametrically from the measured mean and standard deviation of
    the single-column gains, rather than by running 41 random columns per
    trial, which would cost 41 times as much for the same answer. On flood the
    single-column interaction floor was +0.0073 and the adjusted one is
    +0.0071 to +0.0089 depending on the candidate count - the gains are tightly
    clustered (std 0.0008), so the adjustment is small there. It would not be
    small for a target whose noise gains scatter.
    """
    mean = measured.get("mean_gain", 0.0)
    std = measured.get("std_gain", 0.0)
    if not np.isfinite(mean) or not np.isfinite(std) or std <= 0.0:
        # max() propagates NaN rather than ignoring it, so a NaN mean would
        # return a NaN floor and every candidate would then fail the
        # comparison silently - a gate that rejects everything looks exactly
        # like a gate that found nothing.
        candidates = [
            v for v in (mean, measured.get("p90_gain", 0.0)) if np.isfinite(v)
        ]
        return float(max(candidates)) if candidates else 0.0
    counts = sorted(_EXPECTED_MAX_Z)
    z = float(np.interp(
        max(n_candidates, 1), counts, [_EXPECTED_MAX_Z[c] for c in counts],
    ))
    return float(mean + z * std)


def describe_alone(
    frame: pd.DataFrame, candidates: list[Candidate], label: str,
) -> pd.DataFrame:
    """Each terrain feature's own AUC against the label, pooled.

    Context rather than evidence. A static county-level feature scored pooled
    across county-weeks measures only "which counties had onsets", which is a
    real but very different question from whether the term improves a weather
    composite - and it is the question a county-identity fit would also ace.
    """
    rows = []
    target = frame[label].to_numpy()
    for candidate in candidates:
        values = frame[candidate.column].to_numpy(dtype=float)
        rows.append({
            "feature": candidate.source,
            "sign": candidate.sign,
            "auc_alone": M.roc_auc(target, values),
            "reason": candidate.reason,
        })
    out = pd.DataFrame(rows)
    return out.sort_values("auc_alone", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class HazardTarget:
    """One hazard, the sample and label it is fitted against, and its baseline.

    ``baseline_features`` is what the terrain terms have to improve on. For
    drought that is the five normalized components the shipped composite is a
    weighted sum of, so the fit is a genuine re-composition. For the
    Storm-Events hazards only the headline index survives into the saved
    sample, so the baseline is that single column and the fit asks the narrower
    question: does ``w * index + (1 - w) * terrain`` beat the index alone? That
    is a weaker test of the same claim, and it is labelled as such in the
    output rather than presented as a full re-composition.
    """

    key: str
    label_column: str
    baseline_features: tuple[str, ...]
    orientation: dict[str, tuple[int, str]]
    source: str  # "drought" | "storm"
    event_types: tuple[str, ...] = ()
    months: tuple[int, ...] = ()
    note: str = ""
    #: Dynamic [0, 1] column that terrain is allowed to modulate. Terrain
    #: multiplied by this is the physically meaningful form - "this ground
    #: turns a given dry spell into more drought" - and it is the shape the
    #: composite already uses for clay. ``None`` tests only the additive form.
    modulator: str = ""

    @property
    def modulator_in_baseline(self) -> bool:
        """Whether the modulator is already one of the baseline features.

        This decides whether an interaction term can be read as a terrain
        effect at all, and the difference is not subtle.

        ``terrain x precipitation`` contains precipitation. If the baseline
        does not already carry precipitation, then ANY interaction term - a
        random county number included - injects precipitation signal the
        baseline was missing, and the "gain" is that injection rather than
        terrain. Measured on the Storm-Events targets, where the baseline is
        the hazard index alone:

        =====  ========================  ===================
        target r(index, precipitation)   interaction floor
        =====  ========================  ===================
        flood           +0.632                +0.0073
        soil            +0.241                +0.1501
        =====  ========================  ===================

        A random county column times precipitation buys **15 AUC points** on
        soil, because the soil index carries almost none of the precipitation
        the label responds to. The noise floor prices that in correctly, which
        is why soil rejects everything - but a floor of +0.15 cannot resolve a
        terrain effect of any plausible size.

        The fix is to put the modulator in the baseline, so the interaction can
        only add the terrain part. Drought already satisfies this by accident:
        its modulator, ``component_dryness_persistence_n``, is one of the five
        shipped components, which is why its interaction floor was -0.0019
        rather than +0.15.
        """
        return bool(self.modulator) and self.modulator in self.baseline_features

    @property
    def recomposition(self) -> bool:
        """Whether the fit re-weights a real composite or augments one index."""
        return len(self.baseline_features) > 1


#: Orientation table for the **water** Storm-Events hazards: flood and soil
#: saturation. Named for what it describes rather than for the data source,
#: because that mistake has already been made once here.
#:
#: The first version of this table was called ``STORM_ORIENTATION`` and shared
#: across all five Storm-Events targets. It is written from flood physics -
#: water arrives, collects and sits - and sharing it meant that every sign
#: applied to snow and to excessive heat was justified for a hazard those
#: targets have nothing to do with. The fit then found two terms whose signs
#: had no physical basis for their own target:
#:
#: * ``heat_load_index`` at +1 on **soil saturation**, where more radiation
#:   means more evaporation and therefore LESS saturation - the sign was
#:   written "for the thermal targets" and applied to water;
#: * ``plan_curvature`` at +1 on **heavy snow**, where converging surface flow
#:   has no bearing on snowfall at all.
#:
#: Both cleared their acceptance floor. One was then caught by the stability
#: gate and one was not. A pre-registered sign is only pre-registered for the
#: target it was reasoned about, and "pre-registered" is worthless if the
#: reasoning belongs to a different hazard. Hence one table per physics, and an
#: explicit ``0`` wherever a parameter has no first-principles link to that
#: target - which drops it rather than letting the fit choose its direction.
WATER_ORIENTATION: dict[str, tuple[int, str]] = {
    # Flood and soil saturation: water arrives, collects and sits.
    "twi": (+1, "high wetness index is a convergent, saturation-prone site"),
    "hand_m": (-1, "low ground above the channel is what inundates"),
    "flow_accumulation": (+1, "upslope contributing area delivers the water"),
    "flow_accumulation_max": (+1, "the channel in the box is where it concentrates"),
    "spi": (+1, "stream power marks the reaches that scour and flash"),
    "plan_curvature": (+1, "positive plan curvature converges flow"),
    "profile_curvature": (-1, "concave ground decelerates and ponds"),
    "total_curvature": (-1, "net concavity collects"),
    "tpi_30m": (-1, "local depressions pond"),
    "tpi_150m": (-1, "lower-hillslope position"),
    "tpi_500m": (-1, "valley-bottom position"),
    "tpi_2000m": (-1, "landscape-scale lowland position"),
    "slope_deg": (-1, "flat ground ponds; steep ground sheds"),
    "slope_frac_gt_5": (-1, "as above"),
    "slope_frac_gt_10": (-1, "as above"),
    "slope_frac_gt_20": (-1, "as above"),
    "slope_max_deg": (-1, "as above"),
    "slope_std_deg": (+1, "mixed slope puts steep catchment above flat receivers"),
    "elevation_m": (-1, "low ground receives"),
    "elevation_range_m": (+1, "relief above a flat receiving area drives flashiness"),
    "elevation_std_m": (+1, "relief, as above"),
    "roughness_m": (-1, "rough ground detains surface flow"),
    "vrm": (-1, "ruggedness detains, as above"),
    # Wind: exposure and shelter, which is what Sx and sky view are for.
    "shelter_sx_deg": (-1, "upwind terrain shelters"),
    "sky_view_factor": (+1, "an open horizon is an exposed site"),
    "northness": (0, "no prevailing-wind meaning without a wind rose"),
    "eastness": (0, "as above"),
    "aspect_consistency": (0, "a shape statistic, not a physical direction"),
    # Radiation load drives EVAPORATION, so for a saturation or flood label it
    # points the other way from the thermal targets. Left at 0 rather than -1
    # because the effect on a single flood report is third-order at best, and
    # a sign asserted that weakly is not a pre-registration.
    "heat_load_index": (0, "radiation dries, but too weakly to assert for flooding"),
    "elevation_m_across_cells_std": (
        +1, "spread: relief above a flat receiving area is what makes a basin "
            "flashy",
    ),
    "slope_deg_across_cells_std": (
        +1, "spread: steep catchment above flat receivers, as above",
    ),
    "twi_across_cells_std": (
        +1, "spread: a county containing both convergent and shedding ground "
            "has somewhere for water to arrive from and somewhere to collect",
    ),
    "hand_m_across_cells_std": (
        +1, "spread: a mix of terrace heights means some of it is low enough "
            "to inundate",
    ),
    "plan_curvature_across_cells_std": (
        0, "spread of a convergence measure has no clear direction",
    ),
    "heat_load_index_across_cells_std": (0, "no mechanism for a flood label"),
    "northness_across_cells_std": (0, "no mechanism for a flood label"),
    "eastness_across_cells_std": (0, "no mechanism for a flood label"),
}

#: Wind. Only the exposure and shelter geometry has a first-principles link to
#: a high-wind report; the hydrological parameters have none, and are zeroed
#: rather than inherited from the water table.
WIND_ORIENTATION: dict[str, tuple[int, str]] = {
    "shelter_sx_deg": (-1, "terrain rising upwind shelters the site"),
    "sky_view_factor": (+1, "an open horizon is an exposed site"),
    "elevation_m": (+1, "higher ground sits further into the boundary layer"),
    "elevation_range_m": (+1, "relief drives terrain channelling and downslope wind"),
    "elevation_std_m": (+1, "relief, as above"),
    "slope_max_deg": (+1, "steep lee slopes drive downslope windstorms"),
    "roughness_m": (-1, "rough ground raises the surface drag"),
    "vrm": (-1, "ruggedness raises drag, as above"),
    "northness": (0, "no meaning without a wind rose"),
    "eastness": (0, "as above"),
    "aspect_consistency": (0, "a shape statistic, not a direction"),
    "elevation_m_across_cells_std": (
        +1, "spread: relief is what channels and accelerates surface wind",
    ),
    "slope_deg_across_cells_std": (
        +1, "spread: a mix of slopes gives lee slopes to accelerate down",
    ),
    "twi_across_cells_std": (0, "no mechanism for a wind label"),
    "hand_m_across_cells_std": (0, "no mechanism for a wind label"),
    "plan_curvature_across_cells_std": (0, "no mechanism for a wind label"),
    "heat_load_index_across_cells_std": (0, "no mechanism for a wind label"),
    "northness_across_cells_std": (0, "no mechanism without a wind rose"),
    "eastness_across_cells_std": (0, "no mechanism without a wind rose"),
}

#: Heavy snow. Orographic enhancement and temperature with height are the only
#: terrain mechanisms with a bearing on how much snow falls. Everything
#: hydrological is zeroed: converging surface flow does not make it snow.
SNOW_ORIENTATION: dict[str, tuple[int, str]] = {
    "elevation_m": (+1, "higher is colder, so more precipitation falls as snow"),
    "elevation_range_m": (+1, "relief forces orographic ascent"),
    "elevation_std_m": (+1, "relief, as above"),
    "slope_deg": (+1, "steeper ground forces a steeper orographic ascent"),
    "slope_max_deg": (+1, "as above"),
    "northness": (-1, "north-facing ground holds snow but does not receive more"),
    "heat_load_index": (-1, "radiation load melts what falls"),
    "sky_view_factor": (0, "relevant to redistribution, not to snowfall"),
    "shelter_sx_deg": (0, "as above"),
    "elevation_m_across_cells_std": (
        +1, "spread: relief is the orographic forcing, and a county with range "
            "has high ground for snow to fall on",
    ),
    "heat_load_index_across_cells_std": (
        0, "spread of a melt driver has no clear direction for snowfall",
    ),
    "slope_deg_across_cells_std": (0, "no clear snowfall mechanism"),
    "twi_across_cells_std": (0, "no snowfall mechanism"),
    "hand_m_across_cells_std": (0, "no snowfall mechanism"),
    "plan_curvature_across_cells_std": (0, "no snowfall mechanism"),
    "northness_across_cells_std": (0, "no snowfall mechanism"),
    "eastness_across_cells_std": (0, "no snowfall mechanism"),
}

#: Excessive heat. Radiation received, elevation lapse rate and night-time
#: ventilation. Nothing hydrological or hydraulic belongs here.
HEAT_ORIENTATION: dict[str, tuple[int, str]] = {
    "elevation_m": (-1, "the lapse rate makes high ground cooler"),
    "heat_load_index": (+1, "direct-beam radiation load is the heat input"),
    "sky_view_factor": (+1, "open sky is more insolation by day"),
    "northness": (-1, "north-facing ground receives less direct beam"),
    "shelter_sx_deg": (+1, "sheltered sites ventilate less and pool warm air"),
    "eastness": (-1, "morning sun lands on dew rather than on dry ground"),
    "slope_deg": (0, "no first-principles link to an excessive-heat advisory"),
    "aspect_consistency": (0, "a shape statistic, not a direction"),
    # Every spread column zeroed EXPLICITLY. This is the group that produced
    # the unjustified +0.0102 second term; see SPREAD_SUFFIX.
    "elevation_m_across_cells_std": (
        0, "a county with relief has both cool and warm ground; no clear "
           "direction for 'was an advisory issued anywhere in it'",
    ),
    "slope_deg_across_cells_std": (0, "no heat mechanism"),
    "twi_across_cells_std": (0, "no heat mechanism"),
    "hand_m_across_cells_std": (0, "no heat mechanism"),
    "plan_curvature_across_cells_std": (0, "no heat mechanism"),
    "heat_load_index_across_cells_std": (
        0, "spread of the radiation load has no clear direction for a "
           "county-wide advisory",
    ),
    "northness_across_cells_std": (0, "no heat mechanism"),
    "eastness_across_cells_std": (0, "no heat mechanism"),
}

TARGETS: dict[str, HazardTarget] = {
    "drought": HazardTarget(
        key="drought",
        label_column="onset",
        baseline_features=DROUGHT_COMPONENTS,
        orientation=DROUGHT_ORIENTATION,
        source="drought",
        note="re-composition of the five shipped drought terms",
        # The dryness signal the clay term already multiplies against.
        modulator="component_dryness_persistence_n",
    ),
    "flood": HazardTarget(
        key="flood",
        label_column="event__flood",
        baseline_features=("flood__flood_hazard_index",),
        orientation=WATER_ORIENTATION,
        source="storm",
        event_types=("Flood", "Flash Flood"),
        modulator="precipitation_n",
    ),
    "soil": HazardTarget(
        key="soil",
        label_column="event__soil",
        baseline_features=("soil__hazard_index",),
        orientation=WATER_ORIENTATION,
        source="storm",
        event_types=("Flood", "Flash Flood"),
        note="flooding is a loose proxy for soil saturation",
        modulator="precipitation_n",
    ),
    "wind": HazardTarget(
        key="wind",
        label_column="event__wind",
        baseline_features=("wind__hazard_index",),
        orientation=WIND_ORIENTATION,
        source="storm",
        event_types=("High Wind", "Strong Wind"),
        modulator="wind_speed_max_n",
    ),
    "snow": HazardTarget(
        key="snow",
        label_column="event__snow",
        baseline_features=("snow__snow_hazard_index",),
        orientation=SNOW_ORIENTATION,
        source="storm",
        event_types=("Heavy Snow", "Winter Storm", "Blizzard", "Lake-Effect Snow"),
        months=(11, 12, 1, 2, 3),
        modulator="precipitation_n",
    ),
    "thermal_heat": HazardTarget(
        key="thermal_heat",
        label_column="event__thermal_heat",
        baseline_features=("thermal__thermal_hazard_index",),
        orientation=HEAT_ORIENTATION,
        source="storm",
        event_types=("Excessive Heat", "Heat"),
        modulator="temperature_extremity_n",
    ),
}


#: Geography controls added to every baseline: the county centroid's latitude
#: and longitude, normalized.
#:
#: Without them a "terrain" term can be pure geography. Measured over the 118
#: validation counties, the share of each parameter's variance explained by
#: latitude and longitude alone:
#:
#: ============================  =====  =====  ==============
#: parameter                     r_lat  r_lon  R2 from lat+lon
#: ============================  =====  =====  ==============
#: heat_load_index               -0.99   0.26      **0.979**
#: elevation_m                    0.38  -0.53        0.340
#: hand_m                         0.24  -0.46        0.225
#: slope_deg                      0.16  -0.39        0.156
#: tpi_150m                       0.20   0.06        0.052
#: twi                           -0.15   0.14        0.032
#: northness                      0.10  -0.03        0.009
#: plan_curvature                -0.03  -0.06        0.006
#: ============================  =====  =====  ==============
#:
#: ``heat_load_index`` is **97.9 % latitude** at county scale, and that is not
#: a coincidence: McCune & Keon's index is a function of slope, folded aspect
#: and latitude, and averaging it over thousands of cells averages the slope
#: and aspect away, leaving the latitude term. Aggregating it to a county
#: destroys exactly the terrain content it was included for.
#:
#: So an accepted ``heat_load_index x precipitation`` term on heavy snow reads
#: as "northern counties get more snow when it precipitates" - true, useful,
#: and not a terrain finding. Controlling for the centroid is what separates
#: the two, and it is the same move as putting the modulator in the baseline:
#: whatever a candidate contains has to be in the baseline before its gain can
#: be attributed to what makes it different.
GEOGRAPHY_CONTROLS: tuple[str, ...] = ("centroid_lat_n", "centroid_lon_n")


def add_geography_controls(frame: pd.DataFrame) -> pd.DataFrame:
    """Add normalized centroid latitude and longitude. See :data:`GEOGRAPHY_CONTROLS`."""
    out = frame.copy()
    if "centroid_lat" not in out.columns or "centroid_lon" not in out.columns:
        logger.warning(
            "no county centroid in the frame; the geography controls cannot be "
            "built and a terrain gain may be latitude in disguise",
        )
        return out
    for raw, name in (("centroid_lat", "centroid_lat_n"),
                      ("centroid_lon", "centroid_lon_n")):
        values = out[raw].to_numpy(dtype=float)
        low, high = float(np.nanmin(values)), float(np.nanmax(values))
        out[name] = (
            (values - low) / (high - low) if high > low else 0.5
        )
    return out


#: Basis used to strip geography out of a terrain parameter before crediting
#: it. Latitude and longitude in radians, their squares, their product, and
#: ``cos``/``sin`` of latitude - flexible enough that an accepted term cannot
#: be a better *functional form* for geography rather than terrain.
#:
#: Putting latitude in the baseline is not sufficient on its own, and the
#: reason is worth stating. A parameter 97.9 % explained by latitude can still
#: clear its floor against a baseline that contains latitude *linearly*, by
#: supplying a curve the linear term cannot. Measured on the one candidate that
#: survived every other guard - ``heat_load_index x precipitation`` on heavy
#: snow:
#:
#: ===================================  ======  ======
#: term                                 AUC     gain
#: ===================================  ======  ======
#: baseline (index + lat + lon + rain)  0.8903  -
#: raw heat_load x rain                 0.8960  +0.0057
#: **geography-residual x rain**        0.8934  **+0.0032**
#: ===================================  ======  ======
#:
#: The genuinely-terrain component is +0.0032, under the +0.0050 floor, and the
#: raw and residual versions of the oriented column correlate only +0.136 -
#: they are very nearly different variables. A flexible geography basis
#: explains 98.2 % of the parameter against 97.9 % for linear lat/lon, so the
#: nonlinearity is not where the gain came from either; it is simply that 44 %
#: of the raw term's gain was geography the linear baseline had not absorbed.
GEOGRAPHY_BASIS_NOTE = "lat, lon, lat^2, lon^2, lat*lon, cos(lat), sin(lat)"


def geography_residual(
    frame: pd.DataFrame, column: str,
) -> tuple[np.ndarray, float]:
    """``column`` with a flexible function of the county centroid removed.

    Returns the residual and the share of the column's variance the geography
    basis explained. See :data:`GEOGRAPHY_BASIS_NOTE`.
    """
    if "centroid_lat" not in frame.columns or "centroid_lon" not in frame.columns:
        return frame[column].to_numpy(dtype=float), float("nan")
    lat = np.radians(frame["centroid_lat"].to_numpy(dtype=float))
    lon = np.radians(frame["centroid_lon"].to_numpy(dtype=float))
    basis = np.column_stack([
        np.ones(lat.size), lat, lon, lat**2, lon**2, lat * lon,
        np.cos(lat), np.sin(lat),
    ])
    values = frame[column].to_numpy(dtype=float)
    keep = np.isfinite(values) & np.isfinite(basis).all(axis=1)
    if keep.sum() < basis.shape[1] + 5:
        return values, float("nan")
    beta, *_ = np.linalg.lstsq(basis[keep], values[keep], rcond=None)
    residual = np.full(values.shape, np.nan)
    residual[keep] = values[keep] - basis[keep] @ beta
    explained = (
        1.0 - float(np.nanvar(residual[keep])) / float(np.nanvar(values[keep]))
        if np.nanvar(values[keep]) > 0 else float("nan")
    )
    return residual, explained


def orthogonalised_gain(
    frame: pd.DataFrame,
    features_baseline: tuple[str, ...],
    candidate: Candidate,
    label: str,
    group: str,
    *,
    ridge: float,
    modulator: str | None,
) -> dict[str, float]:
    """Re-measure an accepted term with geography stripped out of it.

    The last guard, and the one that killed the last survivor. A term is only
    a terrain finding if the part of it that is NOT a function of where the
    county sits still earns its keep.
    """
    base_name = candidate.source
    if base_name not in frame.columns:
        return {"orthogonalised_gain": float("nan")}
    residual, explained = geography_residual(frame, base_name)
    finite = np.isfinite(residual)
    if finite.sum() < 20:
        return {"orthogonalised_gain": float("nan")}
    low, high = float(np.nanmin(residual)), float(np.nanmax(residual))
    if not np.isfinite(low) or high <= low:
        return {"orthogonalised_gain": float("nan")}
    scaled = (residual - low) / (high - low)
    scaled = np.where(finite, scaled, float(np.nanmedian(scaled[finite])))
    oriented = scaled if candidate.sign > 0 else 1.0 - scaled

    work = frame.copy()
    name = "_orthogonalised_n"
    if candidate.form == "interaction" and modulator and modulator in work.columns:
        dynamic = np.nan_to_num(
            np.clip(work[modulator].to_numpy(dtype=float), 0.0, 1.0), nan=0.0,
        )
        work[name] = oriented * dynamic
    else:
        work[name] = oriented
    base = F.blocked_fit(
        work, features_baseline, label, group, ridge=ridge,
    ).auc_mean
    with_term = F.blocked_fit(
        work, (*features_baseline, name), label, group, ridge=ridge,
    ).auc_mean
    return {
        "geography_explains": float(explained),
        "orthogonalised_auc": float(with_term),
        "orthogonalised_gain": float(with_term - base),
    }


def add_modulators(frame: pd.DataFrame, target: HazardTarget) -> pd.DataFrame:
    """Build the [0, 1] dynamic column a target's interactions multiply against.

    The storm sample carries raw quantities (millimetres, metres per second),
    and an interaction term has to be on the same [0, 1] scale as every other
    term in a simplex-weighted composite. Scaled by the 99th percentile rather
    than the maximum, so one freak day cannot compress the entire column into
    the bottom of its range.
    """
    needed = target.modulator
    if not needed or needed in frame.columns:
        return frame
    raw_name = needed.removesuffix("_n")
    if raw_name not in frame.columns:
        logger.warning(
            "%s: no column %s to build the %s modulator from; testing the "
            "additive form only", target.key, raw_name, needed,
        )
        return frame
    out = frame.copy()
    values = out[raw_name].to_numpy(dtype=float)
    high = float(np.nanpercentile(values, 99)) if np.isfinite(values).any() else 0.0
    out[needed] = (
        np.clip(np.nan_to_num(values, nan=0.0) / high, 0.0, 1.0)
        if high > 0 else 0.0
    )
    return out


#: Memo for the NCEI detail frames and the storm sample. Each detail year is a
#: ~50 MB gzipped CSV and the sample is 28 MB; with six Storm-Events targets,
#: re-reading them per target is 54 decompressions for no new information.
_DETAIL_CACHE: dict[int, pd.DataFrame] = {}
_SAMPLE_CACHE: dict[str, pd.DataFrame] = {}


def storm_labels(
    target: HazardTarget, counties: pd.DataFrame,
) -> pd.DataFrame:
    """County-day event flags for one Storm-Events target, from the local cache.

    The saved storm sample carries the model columns but NOT the labels - they
    are merged in memory during ``validate_hazards_storm_events.py`` and
    discarded - so they are rebuilt here from the cached NCEI detail files.
    Offline as long as that cache is present.
    """
    from hazard_platform.sources import storm_events as SE

    years = sorted(counties["year"].unique()) if "year" in counties else []
    frames = []
    for year in years:
        if int(year) not in _DETAIL_CACHE:
            _DETAIL_CACHE[int(year)] = SE.fetch_year(
                int(year), cache_dir=STORM_CACHE,
            )
        detail = _DETAIL_CACHE[int(year)]
        resolved, _ = SE.county_day_events(
            detail, target.event_types, counties.drop_duplicates("fips"),
        )
        if not resolved.empty:
            frames.append(resolved)
    if not frames:
        return pd.DataFrame(columns=["fips", "date", target.label_column])
    events = pd.concat(frames, ignore_index=True).drop_duplicates(["fips", "date"])
    events[target.label_column] = True
    return events[["fips", "date", target.label_column]]


def case_control_subsample(
    frame: pd.DataFrame,
    label: str,
    *,
    max_rows: int,
    seed: int = 0,
) -> pd.DataFrame:
    """Keep every positive, sample the negatives down to ``max_rows`` total.

    AUC is a rank statistic over positive-negative pairs, so sampling negatives
    uniformly leaves it unbiased - which is what makes this safe here, and is
    the same device the rare ice events were scored with. It is NOT safe for
    average precision or for any calibrated probability, both of which depend
    on the base rate; neither enters the accept/reject decision.

    The Storm-Events samples are 309 072 county-days. Every forward-selection
    step costs one blocked fit per candidate, so with ~40 candidates over two
    steps and five targets the full-sample run is hours. Keeping all positives
    and 60 000 negatives is the same measurement at a fraction of the cost.

    Sampling is stratified by the blocking groups, so no fold loses its share
    of negatives and no state vanishes from the cross-validation.
    """
    positives = frame[frame[label].astype(bool)]
    negatives = frame[~frame[label].astype(bool)]
    budget = max_rows - len(positives)
    if budget <= 0 or len(negatives) <= budget:
        return frame
    keys = [c for c in ("state", "year") if c in negatives.columns]
    if keys:
        fraction = budget / len(negatives)
        parts = [
            part.sample(
                n=max(1, round(len(part) * fraction)), random_state=seed,
            )
            for _, part in negatives.groupby(keys, sort=False)
        ]
        sampled = pd.concat(parts, ignore_index=True)
    else:
        sampled = negatives.sample(n=budget, random_state=seed)
    order = [c for c in ("fips", "date") if c in frame.columns]
    combined = pd.concat([positives, sampled], ignore_index=True)
    return (
        combined.sort_values(order).reset_index(drop=True)
        if order else combined
    )


def load_target(target: HazardTarget) -> pd.DataFrame:
    """The scored sample for one hazard, labelled and keyed by ``fips``."""
    if target.source == "drought":
        if not DROUGHT_SAMPLE.exists():
            raise FileNotFoundError(
                f"{DROUGHT_SAMPLE} missing; run validate_drought_usdm.py first",
            )
        frame = pd.read_parquet(DROUGHT_SAMPLE)
        frame["fips"] = frame["fips"].astype(str).str.zfill(5)
        return frame

    if not STORM_SAMPLE.exists():
        raise FileNotFoundError(
            f"{STORM_SAMPLE} missing; run validate_hazards_storm_events.py first",
        )
    if "storm" not in _SAMPLE_CACHE:
        loaded = pd.read_parquet(STORM_SAMPLE)
        loaded["fips"] = loaded["fips"].astype(str).str.zfill(5)
        _SAMPLE_CACHE["storm"] = loaded
    # A copy per target: each one merges its own label column and may filter by
    # month, and mutating the memo would leak the first target's months into
    # every later one.
    frame = _SAMPLE_CACHE["storm"].copy()
    counties = frame[["fips", "state", "year"]].drop_duplicates()
    counties = counties.merge(_county_names(), on="fips", how="left")
    labels = storm_labels(target, counties)
    if labels.empty:
        raise ValueError(f"no {target.key} events resolved onto these counties")
    frame = frame.merge(labels, on=["fips", "date"], how="left")
    frame[target.label_column] = (
        frame[target.label_column].fillna(value=False).astype(bool)
    )
    if target.months:
        frame = frame[frame["month"].isin(target.months)].reset_index(drop=True)
    return frame


def _county_names() -> pd.DataFrame:
    """``fips`` -> county name, for the Storm-Events place-name join."""
    from validate_drought_usdm import county_centroids

    frame = county_centroids()
    frame["fips"] = frame["fips"].astype(str).str.zfill(5)
    return frame[["fips", "name"]]


def run_target(
    target: HazardTarget,
    terrain: pd.DataFrame,
    *,
    ridge: float,
    max_terms: int,
    noise_trials: int,
    decide_on: str,
    stability_limit: float,
    min_effect: float,
    max_rows: int = 0,
) -> dict[str, object]:
    """Fit one hazard's terrain augmentation and report whether it earns a v2."""
    sample = load_target(target)
    label = target.label_column
    full_rows = len(sample)
    if max_rows and len(sample) > max_rows:
        sample = case_control_subsample(sample, label, max_rows=max_rows)
    joined = sample.merge(
        terrain.drop(columns=[c for c in ("county", "state") if c in terrain.columns]),
        on="fips", how="left",
    )
    matched = joined["terrain_cells"].notna()
    print(f"\n{'=' * 78}\n{target.key.upper()}\n{'=' * 78}")
    if target.note:
        print(f"  note: {target.note}")
    print(
        f"  sample {len(joined)} rows, {int(joined[label].sum())} positives "
        f"(base rate {joined[label].mean():.3%}), "
        f"{joined['fips'].nunique()} counties / {joined['state'].nunique()} states"
        + (
            f"  [case-control subsample of {full_rows}: every positive kept, "
            "negatives sampled, which leaves AUC unbiased]"
            if len(joined) < full_rows else ""
        ),
    )
    print(
        f"  terrain on {int(matched.sum())} rows "
        f"({joined.loc[matched, 'fips'].nunique()} counties)",
    )
    out: dict[str, object] = {
        "hazard": target.key,
        "rows": len(joined),
        "positives": int(joined[label].sum()),
        "counties": int(joined["fips"].nunique()),
        "recomposition": target.recomposition,
        "note": target.note,
    }
    if int(joined[label].sum()) < 20:
        print("  fewer than 20 positives; not fitting")
        out["verdict"] = "too few positives"
        return out
    if matched.sum() < 0.5 * len(joined):
        print("  fewer than half the rows carry terrain; not fitting")
        out["verdict"] = "insufficient terrain coverage"
        return out

    joined = add_geography_controls(joined)
    joined = add_modulators(joined, target)
    modulator = target.modulator if target.modulator in joined.columns else None
    pool_columns = [c for c in terrain.columns if c in target.orientation]
    joined, candidates = orient_and_normalize(
        joined, pool_columns, target.orientation, modulator=modulator,
    )
    before = len(candidates)
    candidates = deduplicate_pool(joined, candidates)
    pool = [c.column for c in candidates]
    forms = {c.column: c.form for c in candidates}
    if not pool:
        out["verdict"] = "no oriented candidates"
        return out
    n_static = sum(1 for c in candidates if c.form == "static")
    print(
        f"  candidates: {n_static} static"
        + (
            f" + {len(candidates) - n_static} interaction (x {modulator})"
            if modulator else " (no modulator available)"
        )
        + f"; {before - len(candidates)} dropped as near-duplicates "
          f"(|r| >= 0.95 between predictors only)",
    )
    out["modulator"] = modulator or ""

    # The baseline the terrain has to improve on INCLUDES the modulator when
    # the target does not already carry it. Without that, an interaction term
    # is credited for the modulator it contains rather than for the terrain
    # it multiplies - see HazardTarget.modulator_in_baseline.
    features_baseline = target.baseline_features
    controls = [c for c in GEOGRAPHY_CONTROLS if c in joined.columns]
    if controls:
        features_baseline = (*features_baseline, *controls)
        print(
            f"  baseline extended with {', '.join(controls)}: a county-scale "
            "terrain parameter can be pure geography (heat_load_index is 97.9 % "
            "latitude), so the centroid has to be controlled for",
        )
    if modulator and not target.modulator_in_baseline:
        features_baseline = (*features_baseline, modulator)
        print(
            f"  baseline extended with {modulator}: an interaction term "
            "contains it, so it has to be in the baseline for the gain to be "
            "attributable to terrain",
        )
    out["baseline_features"] = list(features_baseline)

    baselines: dict[str, float] = {}
    for group in ("year", "state"):
        if group not in joined.columns:
            continue
        got = F.blocked_fit(
            joined, features_baseline, label, group, ridge=ridge,
        )
        baselines[group] = got.auc_mean
        print(
            f"  baseline blocked by {group:5s}: AUC {got.auc_mean:.4f} "
            f"+/- {got.auc_std:.4f} over {got.folds_measurable} folds",
        )
    out["baseline_auc"] = baselines

    group = decide_on if decide_on in joined.columns else "year"
    floors: dict[str, dict[str, float]] = {
        "static": noise_floor(
            joined, features_baseline, label, group, "fips",
            trials=noise_trials, ridge=ridge,
        ),
    }
    if modulator:
        floors["interaction"] = noise_floor(
            joined, features_baseline, label, group, "fips",
            trials=noise_trials, ridge=ridge, modulator=modulator,
        )
    for form, measured in floors.items():
        print(
            f"  noise floor [{form:11s}] ({int(measured['trials'])} random county "
            f"columns, blocked by {group}): mean {measured['mean_gain']:+.4f}, "
            f"p90 {measured['p90_gain']:+.4f}, max {measured['max_gain']:+.4f}",
        )
    # TWO gates, and both are needed.
    #
    # The noise p90 is usually NEGATIVE - blocked CV plus the ridge penalise a
    # spare degree of freedom rather than rewarding it - so clamping it at zero
    # would reduce the gate to "any gain at all", and a +0.0003 AUC gain is not
    # a finding. The second gate is an absolute minimum effect size.
    #
    # Scale it against the fold standard error, which is the real uncertainty
    # on the baseline: the drought baseline's folds spread by 0.09, which over
    # 10 folds is a standard error near 0.03. A default of 0.005 is well inside
    # that and so is deliberately permissive - it rules out only the noise-level
    # gains, and the fold SE is printed next to it so a reported gain can be
    # read against the uncertainty it has to beat.
    baseline_got = F.blocked_fit(
        joined, features_baseline, label, group, ridge=ridge,
    )
    fold_se = (
        baseline_got.auc_std / np.sqrt(baseline_got.folds_measurable)
        if baseline_got.folds_measurable > 1 else float("nan")
    )
    counts = {
        form: sum(1 for f in forms.values() if f == form)
        for form in floors
    }
    adjusted = {
        form: selection_adjusted_floor(measured, counts.get(form, 1))
        for form, measured in floors.items()
    }
    floor_by_form = {
        form: max(measured["p90_gain"], adjusted[form], min_effect)
        for form, measured in floors.items()
    }
    for form, value in adjusted.items():
        print(
            f"  selection-adjusted floor [{form:11s}] {value:+.4f} "
            f"(best-of-{counts.get(form, 1)} correction on the noise mean/std)",
        )
    # The absolute minimum effect is not enough on its own. Measured on the
    # county-footprint drought fit, a term cleared a +0.0050 floor at +0.0051 -
    # a margin of 0.0001 against a fold standard error of 0.0282, so a gain
    # 5.5 times SMALLER than the uncertainty on the baseline it improved.
    # Shipping on that is shipping noise with a decimal point.
    #
    # So the floor also scales with each target's own uncertainty: half the
    # fold standard error. That is a defensible bar for "real enough to put
    # into a calibrated model", and it adapts - thermal heat, with 118
    # positives over 5 folds, has to clear more than snow does.
    se_floor = (
        MIN_EFFECT_FOLD_SE_FRACTION * fold_se if np.isfinite(fold_se) else 0.0
    )
    floor_by_form = {
        form: max(value, se_floor) for form, value in floor_by_form.items()
    }
    print(
        f"  fold-standard-error floor {se_floor:+.4f} "
        f"({MIN_EFFECT_FOLD_SE_FRACTION:g} x {fold_se:.4f}); "
        "final acceptance floor "
        + ", ".join(f"{f} {v:+.4f}" for f, v in floor_by_form.items()),
    )
    min_gain = {column: floor_by_form[form] for column, form in forms.items()}
    print(
        "  acceptance floor "
        + ", ".join(f"{form} {value:+.4f}" for form, value in floor_by_form.items())
        + f" (max of each noise p90 and the {min_effect:+.4f} minimum effect); "
        f"baseline fold standard error {fold_se:.4f}",
    )
    out["noise_floor"] = floors
    out["selection_adjusted_floor"] = adjusted
    out["candidate_counts"] = counts
    out["fold_standard_error"] = float(fold_se)
    out["acceptance_floor"] = floor_by_form

    ranking: list[tuple[str, float]] = []
    accepted = forward_select(
        joined, features_baseline, pool, label, group,
        max_terms=max_terms, ridge=ridge, min_gain=min_gain, ranking=ranking,
    )
    if ranking:
        print("  best single additions, whether accepted or not:")
        for column, gain in ranking[:6]:
            marker = "PASS" if gain >= min_gain.get(column, 0.0) else "    "
            print(
                f"    {marker} [{forms.get(column, '?'):11s}] {column:42s} "
                f"{gain:+.4f}",
            )
        out["ranking"] = [
            {"column": c, "form": forms.get(c, "?"), "gain": g}
            for c, g in ranking
        ]
    out["accepted"] = [
        {"column": c, "form": forms.get(c, "?"), "auc": a, "gain": g}
        for c, a, g in accepted
    ]
    if not accepted:
        print(
            "  REJECTED: no terrain term cleared its form's acceptance floor ("
            + ", ".join(f"{f} {v:+.4f}" for f, v in floor_by_form.items())
            + ").",
        )
        out["verdict"] = "no terrain term beat the acceptance floor"
        return out
    for column, auc, gain in accepted:
        print(
            f"  + [{forms.get(column, '?'):11s}] {column:44s} "
            f"AUC {auc:.4f} ({gain:+.4f})",
        )

    features = (*features_baseline, *[c for c, _, _ in accepted])
    blocked = F.blocked_fit(joined, features, label, group, ridge=ridge)
    stability = F.weight_stability(blocked)
    spread = float(stability["spread"].max()) if not stability.empty else float("nan")
    print(f"  worst weight spread across folds: {spread:.4f}")
    out["v2_auc"] = blocked.auc_mean
    out["weight_spread_max"] = spread
    if np.isfinite(spread) and spread > stability_limit:
        print(
            f"  REJECTED: a weight moves {spread:.3f} between folds, past the "
            f"{stability_limit:.2f} the shipped drought weights hold to. "
            "Fitted to the folds, not the physics.",
        )
        out["verdict"] = "weights unstable across folds"
        out["shippable"] = False
        return out

    # Final gate: re-measure each accepted term with geography stripped out of
    # it. A term is only a terrain finding if the part that is NOT a function
    # of where the county sits still earns its keep. This is what the one
    # survivor of every other guard failed; see GEOGRAPHY_BASIS_NOTE.
    by_column = {c.column: c for c in candidates}
    orthogonal: dict[str, dict[str, float]] = {}
    failed_orthogonal: list[str] = []
    for column, _, _ in accepted:
        candidate = by_column.get(column)
        if candidate is None:
            continue
        measured = orthogonalised_gain(
            joined, features_baseline, candidate, label, group,
            ridge=ridge, modulator=modulator,
        )
        orthogonal[column] = measured
        gain = measured.get("orthogonalised_gain", float("nan"))
        floor = floor_by_form.get(candidate.form, min_effect)
        share = measured.get("geography_explains", float("nan"))
        print(
            f"  orthogonalised [{candidate.form:11s}] {column:42s} "
            f"{gain:+.4f} against {floor:+.4f} "
            f"(geography explains {share:.3f} of {candidate.source})",
        )
        if not np.isfinite(gain) or gain < floor:
            failed_orthogonal.append(column)
    out["orthogonalised"] = orthogonal
    if failed_orthogonal:
        print(
            "  REJECTED: "
            + ", ".join(failed_orthogonal)
            + " does not clear its floor once geography is removed from it, so "
              "the gain was where the county sits rather than what its terrain "
              "is like.",
        )
        out["verdict"] = "gain did not survive orthogonalisation against geography"
        out["shippable"] = False
        return out

    full = F.fit_composite(joined, features, label, ridge=ridge)
    out["v2_weights"] = full.as_config()
    out["v2_scale"] = full.scale
    out["v2_center"] = full.center
    out["shippable"] = True
    out["verdict"] = "accepted"
    print("  ACCEPTED. v2 weights, fitted on the full sample:")
    for name, weight in full.as_config().items():
        print(f"    {name:46s} {weight:.4f}")
    print(f"  stability table:\n{stability.round(4).to_string()}")
    return out


def main(argv: list[str] | None = None) -> int:
    """Fit terrain terms into hazard composites and report where they earn a place."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--hazard", default="all",
        choices=["all", *TARGETS.keys()],
        help="which hazard to fit; 'all' runs every target in turn",
    )
    parser.add_argument("--ridge", type=float, default=F.DEFAULT_RIDGE)
    parser.add_argument("--max-terms", type=int, default=3)
    parser.add_argument(
        "--noise-trials", type=int, default=20,
        help="random county-level columns used to set the acceptance floor",
    )
    parser.add_argument(
        "--decide-on", default="state", choices=["state", "year"],
        help="which blocked split the accept/reject decision rests on",
    )
    parser.add_argument(
        "--min-effect", type=float, default=0.005,
        help="minimum AUC gain that counts as an effect, on top of the noise "
             "floor; the noise p90 is usually negative, so without this the "
             "gate degenerates to 'any gain at all'",
    )
    parser.add_argument(
        "--stability-limit", type=float, default=0.09,
        help="maximum between-fold weight spread that may ship; 0.09 is what "
             "the shipped drought weights hold to",
    )
    parser.add_argument(
        "--max-rows", type=int, default=60_000,
        help="case-control cap: keep every positive and sample the negatives "
             "down to this many rows (0 disables). AUC is a rank statistic "
             "over pairs, so uniform negative sampling leaves it unbiased",
    )
    parser.add_argument("--terrain", type=Path, default=TERRAIN_CACHE)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    OUTPUT.mkdir(parents=True, exist_ok=True)

    if not args.terrain.exists():
        print(
            f"no county terrain at {args.terrain}.\n"
            "Build it first - ~20 s per county, cached afterwards:\n"
            "  python examples/build_county_terrain.py",
        )
        return 1
    terrain = load_or_build(args.terrain, [])
    terrain["fips"] = terrain["fips"].astype(str).str.zfill(5)
    if "centroid_lat" not in terrain.columns:
        # Frames built before the geography controls existed do not carry the
        # centroid. Back-fill from the gazetteer rather than refusing to run,
        # and rather than silently proceeding without the control.
        from validate_drought_usdm import county_centroids

        gazetteer = county_centroids()
        gazetteer["fips"] = gazetteer["fips"].astype(str).str.zfill(5)
        terrain = terrain.merge(
            gazetteer[["fips", "lat", "lon"]].rename(
                columns={"lat": "centroid_lat", "lon": "centroid_lon"},
            ),
            on="fips", how="left",
        )
        logger.info("back-filled county centroids for the geography controls")
    print(
        f"terrain: {len(terrain)} counties at "
        f"{terrain['pixel_size_m'].dropna().iloc[0]:.1f} m surface / "
        f"{terrain['flow_pixel_size_m'].dropna().iloc[0]:.1f} m hydrology",
    )

    keys = list(TARGETS) if args.hazard == "all" else [args.hazard]
    results = []
    for key in keys:
        try:
            results.append(run_target(
                TARGETS[key], terrain,
                ridge=args.ridge, max_terms=args.max_terms,
                noise_trials=args.noise_trials, decide_on=args.decide_on,
                stability_limit=args.stability_limit, min_effect=args.min_effect,
                max_rows=args.max_rows,
            ))
        except Exception as exc:
            logger.warning("%s: %s: %s", key, type(exc).__name__, exc)
            results.append({"hazard": key, "verdict": f"{type(exc).__name__}: {exc}"})

    print(f"\n{'=' * 78}\nSUMMARY\n{'=' * 78}")
    for row in results:
        base = row.get("baseline_auc", {})
        base_auc = base.get(args.decide_on) if isinstance(base, dict) else None
        print(
            f"  {row['hazard']!s:14s} {row.get('verdict', '?')!s:34s} "
            f"baseline {base_auc:.4f} -> v2 {row['v2_auc']:.4f}"
            if base_auc is not None and row.get("v2_auc") is not None
            else f"  {row['hazard']!s:14s} {row.get('verdict', '?')!s}",
        )
    path = OUTPUT / "terrain_v2_results.json"
    path.write_text(json.dumps(results, indent=2, default=float))
    print(f"\nwrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())



# ---------------------------------------------------------------------------
# Hazard targets
