"""Validation tiers, computed from evidence rather than written by hand.

Why this module exists
----------------------
Each hazard used to carry a free-text ``validation`` string - ``validated``,
``validated-with-caveats``, ``no-observed-proxy``. The word ``validated``
turned out to mean "scored, with the bar missing": thermal declared two
baselines, neither was ever carried into the scored frame, and its 0.885 and
0.846 sat in a committed table for three weeks with nothing beside them.
Given its baselines it loses by 0.090 and 0.100.

A hand-written status cannot catch that, because the thing it asserts is the
very thing nobody checked. So the status is now DERIVED: a hazard declares
WHERE its evidence is, and the tier is computed from that evidence. The
declaration says "look in this file at this row"; it cannot say "I passed".

The ladder
----------
=====  ==================  ====================================================
Tier   Name                Requires
=====  ==================  ====================================================
TX     NO EVIDENCE         the artefact is absent - NOT a rung, see below
T0     unvalidated         nothing - or scored and beaten, which is not a rung
T1     conformance         reproduces a published standard's described regimes
T2     correlated          beats its best rival on a PROXY label
T3     measured            beats its best rival on a MEASURED physical label
T4     calibrated          T3, plus absolute magnitude inside a stated tolerance
=====  ==================  ====================================================

**T4 is checked, not asserted.** The magnitude branch used to return
``T4_CALIBRATED`` the moment its artefact parsed, so the rung measured
whether a validation had been RUN rather than whether it had passed. Salt
spray held T4 with the reason "absolute flux calibrated against measured
deposition" while its total flux sat at 0.028 of TDep's - 36x low, after
an upstream wind fix invalidated a calibration nobody re-ran. The ratio
is read now and compared against ``magnitude_tolerance``.

Three deliberate choices in that ladder.

**An absent artefact is not the bottom rung, it is off the ladder.** TX and
T0 were the same number until a history rewrite deleted this module's
evidence files and ten of seventeen hazards quietly became "unvalidated" -
a reading indistinguishable from having been scored and lost. Salt spray
went from calibrated to unvalidated without a single number changing.
``Tier.is_rung`` is false for TX; count it separately or a summary will
report an evidence gap as a validation result.

**Beaten is not a rung.** A hazard scored against a label and losing to one
raw column sits at T0 with a reason naming the rival and the margin. It has
measured something real - that is recorded - but it has not achieved a tier.
The previous vocabulary called that ``validated-with-caveats``, which reads
as a pass with footnotes.

**A proxy label cannot reach T3.** Soil is scored against flood reports,
which evidence that water arrived somewhere rather than that this cell's
profile was saturated. Beating a rival there is real and is worth T2; it is
not the same claim as beating one against an instrument reading.

The margin is taken from a BLOCKED statistic - by state, by year, or by
gauge - never from the pooled score, because a pooled score can be earned by
learning which units are habitually hazardous rather than when any one of
them is. Where a fold spread is available the margin is compared against it,
and a win narrower than the spread is flagged rather than silently counted.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import Enum, IntEnum
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

__all__ = [
    "EVIDENCE",
    "Evidence",
    "LabelKind",
    "Tier",
    "TierResult",
    "compute_tier",
    "tier_table",
]


class Tier(IntEnum):
    """Achievement ladder. Ordered, so comparisons mean what they look like."""

    #: NOT A RUNG. The declared artefact is absent, unreadable or empty, so
    #: nothing was computed at all.
    #:
    #: This is deliberately distinct from - and ordered BELOW - T0, because
    #: the two are different claims and used to be the same number. T0 says
    #: "this was measured against its rival and did not achieve a rung",
    #: which is a finding: something was run and something was learned.
    #: This says "there is no evidence here", which is the absence of a
    #: finding.
    #:
    #: THE COST OF CONFLATING THEM, measured. A history rewrite stripped
    #: ``examples/demo_outputs/`` from this branch, deleting the score and
    #: conformance artefacts this module reads at run time. Ten of
    #: seventeen hazards silently became "T0 unvalidated" - indistinguishable
    #: from having been scored and beaten - and the ladder read
    #: ``T0=12 T1=5`` as though it were a result. Salt spray went from
    #: calibrated to unvalidated without one number changing. A missing file
    #: must be loud, because every other reading of it is a false negative
    #: that looks like a verdict.
    TX_NO_EVIDENCE = -1
    T0_UNVALIDATED = 0
    T1_CONFORMANCE = 1
    T2_CORRELATED = 2
    T3_MEASURED = 3
    T4_CALIBRATED = 4

    @property
    def label(self) -> str:
        """Short name for display."""
        return {
            Tier.TX_NO_EVIDENCE: "NO EVIDENCE",
            Tier.T0_UNVALIDATED: "unvalidated",
            Tier.T1_CONFORMANCE: "conformance",
            Tier.T2_CORRELATED: "correlated",
            Tier.T3_MEASURED: "measured",
            Tier.T4_CALIBRATED: "calibrated",
        }[self]

    @property
    def is_rung(self) -> bool:
        """Whether this is a position on the ladder at all.

        ``TX_NO_EVIDENCE`` is not. Count it separately in any summary, or
        the summary reports an evidence gap as a validation result.
        """
        return self is not Tier.TX_NO_EVIDENCE


class LabelKind(Enum):
    """What the hazard is scored against, which caps the tier it can reach."""

    #: No comparison with anything outside the model.
    NONE = "none"
    #: A published standard's described regimes. Caps at T1.
    STANDARD = "standard"
    #: A stand-in for the quantity modelled. Caps at T2.
    PROXY = "proxy"
    #: An instrument reading of the quantity modelled. Can reach T3/T4.
    MEASURED = "measured"


@dataclass(frozen=True)
class Evidence:
    """Where a hazard's evidence lives - never what it concludes.

    ``model_contains`` and ``rival_contains`` select rows by substring of
    the predictor column. They are deliberately crude: anything cleverer
    becomes a second place where the verdict is encoded.
    """

    hazard: str
    #: Path under the demo_outputs directory.
    source: str
    label: LabelKind
    #: ``"outcome"`` for a scored label, ``"conformance"`` for a standard.
    kind: str = "outcome"
    #: Blocked statistic column. Never the pooled one.
    score_col: str = "auc_by_state_mean"
    #: Fold spread column, where the harness reports one.
    spread_col: str | None = "auc_by_state_std"
    predictor_col: str = "predictor"
    model_contains: str = ""
    #: When set, only rows whose ``hazard_col`` equals ``hazard_value``.
    hazard_col: str | None = None
    hazard_value: str | None = None
    #: Conformance only: the boolean column every row must satisfy.
    agrees_col: str = "agrees"
    #: Paired-difference artefact, written by
    #: ``examples/measure_resolution.py``. When present it OVERRIDES the
    #: fold-spread reasoning, because the spread of one predictor's AUC
    #: includes the variation it shares with its rival and is therefore
    #: too conservative - drought's +0.0586 read as "inside the noise"
    #: against a 0.0815 by-state spread, while the paired cluster
    #: bootstrap resolves it against its baseline at [+0.0080, +0.1329].
    paired_source: str | None = None
    #: JSON evidence: dotted path to the {name: score} mapping, the key
    #: holding the model's score, and optionally the bootstrap CI block.
    json_scores: str | None = None
    json_model_key: str | None = None
    json_ci: str | None = None
    #: Magnitude evidence promoting T3 to T4, with its tolerance.
    magnitude_source: str | None = None
    magnitude_col: str | None = None
    magnitude_tolerance: float = 2.0
    note: str = ""


@dataclass(frozen=True)
class TierResult:
    """A computed tier, and everything needed to argue with it."""

    hazard: str
    tier: Tier
    reason: str
    label: LabelKind
    model_score: float | None = None
    rival: str | None = None
    rival_score: float | None = None
    margin: float | None = None
    spread: float | None = None
    source: str | None = None
    #: Paired cluster-bootstrap interval on the difference, where one has
    #: been computed. This is the statistic that answers "can this sample
    #: tell them apart"; ``spread`` is a weaker stand-in for it.
    ci_low: float | None = None
    ci_high: float | None = None
    clusters: int | None = None
    #: Clusters the paired test estimates it would take to resolve.
    clusters_needed: int | None = None

    @property
    def resolved(self) -> bool | None:
        """Whether a paired interval excludes zero. ``None`` if none exists."""
        if self.ci_low is None or self.ci_high is None:
            return None
        return not (self.ci_low <= 0.0 <= self.ci_high)

    @property
    def margin_exceeds_spread(self) -> bool | None:
        """Whether the GAP exceeds the fold spread it was measured in.

        Absolute value, in both directions. The first version of this
        compared ``margin > spread``, which made every loss read as
        "inside the spread" however large it was - snow's -0.177 against a
        0.118 spread is a robust loss and was reported as an ambiguous one.
        The question is whether the gap is bigger than the noise, and that
        question is symmetric.

        ``None`` when the harness reports no spread. A gap narrower than
        the spread - win or loss - is one fold's luck from reversing, and
        should be read that way rather than as a verdict.
        """
        if self.margin is None or self.spread is None:
            return None
        return bool(abs(self.margin) > self.spread)


#: Every hazard, and where to look. A hazard with no entry is T0 by
#: construction - there is no way to assert a tier without evidence.
EVIDENCE: tuple[Evidence, ...] = (
    Evidence(
        "drought", "drought_validation/scores.csv", LabelKind.MEASURED,
        paired_source="drought_validation/resolution.csv",
        model_contains="drought_hazard_index",
        note="US Drought Monitor D2+ onset - an analysed product built from "
             "measurements, not a damage report",
    ),
    Evidence(
        "flood", "flood_streamflow_validation/scores.csv", LabelKind.MEASURED,
        score_col="auc_per_gauge_mean", spread_col=None,
        model_contains="flood_hazard_index",
        note="USGS NWIS discharge against each gauge's own 95th percentile, "
             "so drainage area drops out. Per-gauge, not pooled",
    ),
    Evidence(
        "salt_spray", "salt_spray_tdep_validation/scores.csv",
        LabelKind.MEASURED, kind="magnitude",
        # THE TOTAL, not the dry arm. Either flux maximum can be solved to
        # match its own arm while the other is wrong, and the partition is
        # the test for that; the total is what ISO 9223 asks for and what a
        # claim of calibration should rest on.
        magnitude_col="total_median_ratio",
        # A factor of two, which is generous against a deposition field
        # whose own dry surface is partly CMAQ output - and still 18x
        # tighter than the drift it caught.
        magnitude_tolerance=2.0,
        note="NADP wet and TDep dry chloride, absolute flux",
    ),
    Evidence(
        "corrosion", "corrosion_validation/conformance.csv",
        LabelKind.STANDARD, kind="conformance",
        note="ISO 9223:2012 - every described environment must land in its "
             "own category",
    ),
    Evidence(
        "wind", "storm_events_validation/scores.csv", LabelKind.PROXY,
        paired_source="wind_validation/resolution.csv",
        hazard_col="hazard", hazard_value="wind",
        model_contains="hazard_index",
        note="High and Strong Wind damage reports. A PROXY: a report is "
             "hazard x population x reporting practice",
    ),
    Evidence(
        "snow", "storm_events_validation/scores.csv", LabelKind.PROXY,
        paired_source="snow_validation/resolution.csv",
        hazard_col="hazard", hazard_value="snow",
        model_contains="hazard_index",
    ),
    Evidence(
        "soil", "storm_events_validation/scores.csv", LabelKind.PROXY,
        paired_source="soil_validation/resolution.csv",
        hazard_col="hazard", hazard_value="soil",
        model_contains="hazard_index",
        note="Flood reports stand in for soil saturation - a loose proxy "
             "even among proxies",
    ),
    Evidence(
        "thermal", "storm_events_validation/scores.csv", LabelKind.PROXY,
        paired_source="thermal_validation/resolution.csv",
        hazard_col="hazard", hazard_value="thermal_cold",
        model_contains="hazard_index",
        note="Scored on the WORSE of heat and cold, because one index "
             "serves both and pooling them once hid an index that ranked "
             "extreme cold as safer than mild weather",
    ),
    Evidence(
        "ice", "ice_validation/scores.csv", LabelKind.PROXY,
        model_contains="hazard_index",
    ),
    # The five hazards that had no outcome label and were never scored.
    # Their evidence is PHYSICS CONFORMANCE - does the implementation
    # reproduce the orderings the published physics requires - which is
    # the same kind of evidence corrosion is held to, and the reason the
    # T1 rung exists. See ``examples/validate_physics_conformance.py``.
    Evidence(
        "wind_fatigue", "wind_fatigue_validation/conformance.csv",
        LabelKind.STANDARD, kind="conformance",
        note="Aeolian vibration: a steady wind in a narrow low-speed band "
             "over smooth ground, and NOT a gale",
    ),
    Evidence(
        "frost_heave", "frost_heave_validation/conformance.csv",
        LabelKind.STANDARD, kind="conformance",
        note="Casagrande's three simultaneous requirements - susceptible "
             "soil, penetrating frost front, water supply - and the thaw "
             "arm's own three, which carried 0.24 of the index weight "
             "while no claim here could see them",
    ),
    Evidence(
        "wet_dry", "wet_dry_validation/conformance.csv",
        LabelKind.STANDARD, kind="conformance",
        note="Shrink-swell needs an expansive clay AND cycling; neither "
             "permanently wet nor permanently dry does work",
    ),
    Evidence(
        "thermal_sag", "thermal_sag_validation/conformance.csv",
        LabelKind.STANDARD, kind="conformance",
        note="IEEE-738-style heat balance: gain from sun and current "
             "against convective and radiative loss",
    ),
    Evidence(
        "galloping", "galloping_validation/conformance.csv",
        LabelKind.STANDARD, kind="conformance",
        note="Den Hartog: asymmetric ice to destabilise the section AND a "
             "crosswind to drive it",
    ),
    # WIRED TO THE MET FRAME on 2026-10-22, so both are now held to the
    # same conformance evidence as every other hazard here. They were
    # previously NOT TESTABLE AS WIRED: their runners never read
    # ``ctx.met`` and took their forcing from a mock generator.
    Evidence(
        "snow_shedding", "snow_shedding_validation/conformance.csv",
        LabelKind.STANDARD, kind="conformance",
        note="Shedding needs an accumulated load AND a release trigger. "
             "The trigger half holds; the load requirement does NOT - and "
             "it fails on the physical probability too, so this is the "
             "physics rather than the blend",
    ),
    Evidence(
        "line_slap", "line_slap_validation/conformance.csv",
        LabelKind.STANDARD, kind="conformance",
        note="A clash needs an asymmetric release to throw a subconductor. "
             "Measured, the physical probability separates a release from "
             "bare wind by 1.01x - it cannot tell them apart",
    ),
    Evidence(
        "tropical_cyclone", "tropical_cyclone_validation/scores.json",
        LabelKind.PROXY, kind="json",
        json_scores="spearman",
        json_model_key="tropical_cyclone_hazard_index",
        json_ci="difference_bootstrap",
        note="Reported property DAMAGE against HURDAT2 best tracks. The "
             "only harness here that bootstraps a confidence interval on "
             "the difference rather than quoting a fold spread, and the "
             "pattern the others should follow",
    ),
)


def _paired(
    evidence: Evidence, root: Path | None, rival: str,
) -> pd.Series | None:
    """The paired-bootstrap row for THIS comparison, or None.

    MATCHED ON THE RIVAL BY NAME, which is the whole contract. The tier
    picks whichever rival scores highest in the scores artefact; the
    paired artefact bootstraps whichever rivals someone chose to measure,
    and the two need not agree. Drought is the live example: its tier
    compares against ``drought_anomaly`` while its resolution file
    bootstrapped ``antecedent_precip_90d``. Gating one comparison with
    the other's interval would be reporting a different question's
    answer, so an unmatched rival returns None and the caller says so.

    Also filtered by the hazard's own label, since thermal writes one row
    per arm into a shared file.
    """
    if not evidence.paired_source:
        return None
    path = (root or _demo_outputs()) / evidence.paired_source
    if not path.exists():
        return None
    frame = pd.read_csv(path)
    if evidence.hazard_value and "label" in frame.columns:
        match = frame[
            frame["label"].astype(str).str.contains(
                evidence.hazard_value, regex=False,
            )
        ]
        if not match.empty:
            frame = match
    if "rival" not in frame.columns:
        return None
    frame = frame[frame["rival"].astype(str) == rival]
    if frame.empty:
        return None
    # The WORST matching comparison, so a model that clears one bar and
    # fails another is reported on the one it failed.
    return frame.loc[frame["delta"].idxmin()]


def _demo_outputs() -> Path:
    """The committed evidence directory."""
    return Path(__file__).resolve().parents[3] / "examples" / "demo_outputs"


def _dig(payload: dict, dotted: str) -> object:
    """Follow a dotted path into a nested mapping."""
    node: object = payload
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            return None
        node = node[part]
    return node


def _tier_from_json(evidence: Evidence, root: Path | None) -> TierResult:
    """A tier from a JSON evidence artefact.

    Added for tropical cyclone, whose harness is the most rigorous here:
    it reports a BOOTSTRAP CONFIDENCE INTERVAL on the difference between
    the composite and its best single term rather than a fold spread. Where
    that interval spans zero the comparison is unresolved, and an
    unresolved comparison is not a pass - which is exactly what that
    harness already concluded in prose and what this now encodes.
    """
    import json

    path = (root or _demo_outputs()) / evidence.source
    if not path.exists():
        return TierResult(
            evidence.hazard, Tier.TX_NO_EVIDENCE, "no evidence artefact",
            evidence.label, source=evidence.source,
        )
    payload = json.loads(path.read_text())
    scores = _dig(payload, evidence.json_scores or "")
    if not isinstance(scores, dict) or evidence.json_model_key not in scores:
        return TierResult(
            evidence.hazard, Tier.T0_UNVALIDATED,
            f"JSON evidence has no {evidence.json_model_key!r} under "
            f"{evidence.json_scores!r}",
            evidence.label, source=evidence.source,
        )
    model_score = float(scores[evidence.json_model_key])
    rivals = {k: float(v) for k, v in scores.items()
              if k != evidence.json_model_key}
    if not rivals:
        return TierResult(
            evidence.hazard, Tier.T0_UNVALIDATED,
            "scored with NO RIVAL in the artefact - a number with no bar "
            "beside it is not a pass",
            evidence.label, model_score, source=evidence.source,
        )
    rival_name = max(rivals, key=lambda k: rivals[k])
    rival_score = rivals[rival_name]
    margin = model_score - rival_score

    ci = _dig(payload, evidence.json_ci) if evidence.json_ci else None
    if isinstance(ci, dict) and {"ci_low", "ci_high"} <= set(ci):
        low, high = float(ci["ci_low"]), float(ci["ci_high"])
        if low <= 0.0 <= high:
            return TierResult(
                evidence.hazard, Tier.T0_UNVALIDATED,
                f"UNRESOLVED: the bootstrap interval on the difference "
                f"[{low:+.4f}, {high:+.4f}] spans zero, so this sample "
                f"cannot tell the composite ({model_score:.4f}) from "
                f"{rival_name} ({rival_score:.4f})",
                evidence.label, model_score, rival_name, rival_score,
                margin, None, evidence.source,
            )

    if margin <= 0.0:
        return TierResult(
            evidence.hazard, Tier.T0_UNVALIDATED,
            f"scored and beaten: {rival_name} reaches {rival_score:.4f} "
            f"against {model_score:.4f} ({margin:+.4f})",
            evidence.label, model_score, rival_name, rival_score, margin,
            None, evidence.source,
        )
    reached = (
        Tier.T3_MEASURED if evidence.label is LabelKind.MEASURED
        else Tier.T2_CORRELATED
    )
    return TierResult(
        evidence.hazard, reached,
        f"beats {rival_name} by {margin:+.4f}, bootstrap interval excludes "
        "zero", evidence.label, model_score, rival_name, rival_score,
        margin, None, evidence.source,
    )


def _read(evidence: Evidence, root: Path | None = None) -> pd.DataFrame | None:
    """The evidence frame, or None when the artefact is absent."""
    path = (root or _demo_outputs()) / evidence.source
    if not path.exists():
        logger.info("%s: no evidence at %s", evidence.hazard, path)
        return None
    frame = pd.read_csv(path)
    if evidence.hazard_col and evidence.hazard_value:
        frame = frame[frame[evidence.hazard_col] == evidence.hazard_value]
    return frame


def compute_tier(
    evidence: Evidence, root: Path | None = None,
) -> TierResult:
    """The tier this evidence supports - and the reason, win or lose."""
    if evidence.kind == "json":
        return _tier_from_json(evidence, root)

    frame = _read(evidence, root)
    if frame is None or frame.empty:
        return TierResult(
            evidence.hazard, Tier.TX_NO_EVIDENCE,
            "no evidence artefact", evidence.label, source=evidence.source,
        )

    if evidence.kind == "conformance":
        if evidence.agrees_col not in frame.columns:
            return TierResult(
                evidence.hazard, Tier.T0_UNVALIDATED,
                f"conformance file has no {evidence.agrees_col!r} column",
                evidence.label, source=evidence.source,
            )
        # A tier is computed from REQUIREMENTS. A conformance artefact may
        # also record an ordering that the composite is deliberately not
        # held to, marked ``index-diagnostic``, and those rows carry their
        # real ratio and a real ``agrees`` boolean - they are evidence, not
        # a pass. Frost heave has one: its index sums the heave and thaw
        # arms, and no choice of regimes can isolate the thaw arm, because
        # thaw weakening requires the freezing the heave arm rewards. The
        # justification is in that row's ``because``; read it before
        # trusting any new one, since this is the only place a failing
        # ordering can sit without lowering a tier.
        # A NOT-TESTABLE CLAIM BLOCKS THE HAZARD, it does not excuse it.
        # Marking a claim untestable removes a test, so if that could ever
        # raise a tier it would be the most dangerous mechanism in this
        # module. It cannot: one such row sends the whole hazard to T0 with
        # the unwired input named. Snow shedding is the live case - its
        # antecedent load comes from a mock the met frame cannot reach, so
        # its load claim asks a question the fixture cannot pose.
        if "quantity" in frame.columns:
            untestable = frame[frame["quantity"] == "not-testable"]
            if not untestable.empty:
                why = (
                    str(untestable["because"].iloc[0])
                    if "because" in untestable.columns else ""
                )
                return TierResult(
                    evidence.hazard, Tier.T0_UNVALIDATED,
                    f"NOT TESTABLE AS WIRED: {len(untestable)} claim(s) "
                    f"cannot be posed by any weather scenario - "
                    f"{why.removeprefix('NOT TESTABLE - ')}",
                    evidence.label, source=evidence.source,
                )
            frame = frame[frame["quantity"] != "index-diagnostic"]
            if frame.empty:
                return TierResult(
                    evidence.hazard, Tier.T0_UNVALIDATED,
                    "conformance artefact records no required ordering",
                    evidence.label, source=evidence.source,
                )
        agrees = frame[evidence.agrees_col].astype(bool)
        # A blocked artefact is not a failed test. It records that no
        # regime could be imposed at all, which is a wiring gap with a
        # named fix - distinct from physics that was tested and disagreed.
        if "blocked" in frame.columns and frame["blocked"].astype(bool).all():
            why = str(frame["because"].iloc[0]) if "because" in frame.columns else ""
            return TierResult(
                evidence.hazard, Tier.T0_UNVALIDATED,
                f"NOT TESTABLE AS WIRED: {why}",
                evidence.label, source=evidence.source,
            )
        # A physics-conformance artefact separates the INDEX from the
        # PHYSICAL quantity behind it, and the distinction decides what
        # kind of defect a failure is. If the physical term obeys every
        # required ordering and the composite does not, the physics is
        # right and the blend is burying it - which is a different problem,
        # with a different fix, from physics that is simply wrong.
        split = ""
        if "quantity" in frame.columns:
            parts = []
            for kind in ("physical", "index"):
                rows = frame[frame["quantity"] == kind]
                if rows.empty:
                    continue
                ok = int(rows[evidence.agrees_col].astype(bool).sum())
                parts.append(f"{kind} {ok}/{len(rows)}")
            if parts:
                split = f" ({', '.join(parts)})"
            physical = frame[frame["quantity"] == "physical"]
            index = frame[frame["quantity"] == "index"]
            if (
                not physical.empty and not index.empty
                and physical[evidence.agrees_col].astype(bool).all()
                and not index[evidence.agrees_col].astype(bool).all()
            ):
                return TierResult(
                    evidence.hazard, Tier.T0_UNVALIDATED,
                    f"PHYSICS CONFORMS, COMPOSITE DOES NOT{split}: every "
                    "required ordering holds for the physical quantity and "
                    f"{int((~index[evidence.agrees_col].astype(bool)).sum())} "
                    "fail for the index built from it, so the blend is "
                    "diluting or inverting its own physics",
                    evidence.label, source=evidence.source,
                )
        if agrees.all():
            return TierResult(
                evidence.hazard, Tier.T1_CONFORMANCE,
                f"all {len(agrees)} described regimes land in their own "
                f"category{split}", evidence.label, source=evidence.source,
            )
        return TierResult(
            evidence.hazard, Tier.T0_UNVALIDATED,
            f"{int((~agrees).sum())} of {len(agrees)} regimes disagree with "
            f"the standard{split}", evidence.label, source=evidence.source,
        )

    if evidence.kind == "magnitude":
        # READ THE RATIO, do not just find the file. This branch returned
        # T4_CALIBRATED unconditionally, so "calibrated" was awarded for
        # the artefact EXISTING - the same failure as a checklist that
        # cannot tell "gate passed" from "never run", one rung higher.
        # Measured 2026-12-10: salt spray's dry flux had drifted to 0.0273
        # of observed, 36x low, and it still reported T4 with the reason
        # "absolute flux calibrated against measured deposition".
        column = evidence.magnitude_col
        if column is None or column not in frame.columns:
            return TierResult(
                evidence.hazard, Tier.T0_UNVALIDATED,
                f"magnitude evidence names no ratio column "
                f"({column!r}); it has {sorted(frame.columns)}",
                evidence.label, source=evidence.source,
            )
        ratio = float(frame[column].iloc[0])
        tol = evidence.magnitude_tolerance
        if not ratio > 0.0:
            return TierResult(
                evidence.hazard, Tier.T0_UNVALIDATED,
                f"{column} is {ratio:.4g} - a model that produces nothing "
                "cannot be calibrated against an observation",
                evidence.label, ratio, source=evidence.source,
            )
        factor = max(ratio, 1.0 / ratio)
        if factor > tol:
            return TierResult(
                evidence.hazard, Tier.T0_UNVALIDATED,
                f"absolute magnitude is {factor:.1f}x off the measured "
                f"deposition ({column} = {ratio:.4g}), outside the stated "
                f"tolerance of {tol:.1f}x",
                evidence.label, ratio, source=evidence.source,
            )
        return TierResult(
            evidence.hazard, Tier.T4_CALIBRATED,
            f"absolute flux within {factor:.2f}x of measured deposition "
            f"({column} = {ratio:.4g}, tolerance {tol:.1f}x)",
            evidence.label, ratio, source=evidence.source,
        )

    if evidence.score_col not in frame.columns:
        return TierResult(
            evidence.hazard, Tier.T0_UNVALIDATED,
            f"evidence has no blocked statistic {evidence.score_col!r}; "
            f"it has {sorted(frame.columns)}",
            evidence.label, source=evidence.source,
        )

    predictors = frame[evidence.predictor_col].astype(str)
    is_model = predictors.str.contains(evidence.model_contains, regex=False)
    if not is_model.any():
        return TierResult(
            evidence.hazard, Tier.T0_UNVALIDATED,
            f"no row matching {evidence.model_contains!r} - the model was "
            "not scored in this artefact",
            evidence.label, source=evidence.source,
        )
    model_row = frame[is_model].iloc[0]
    rivals = frame[~is_model]
    if rivals.empty:
        # The thermal defect, mechanised: a model scored with no bar beside
        # it has not cleared one, however good the number looks.
        return TierResult(
            evidence.hazard, Tier.T0_UNVALIDATED,
            "scored with NO RIVAL in the artefact - a number with no bar "
            "beside it is not a pass",
            evidence.label, float(model_row[evidence.score_col]),
            source=evidence.source,
        )

    # THE BAR IS A DECLARED BASELINE, NOT ANY OTHER COLUMN. Where the
    # artefact carries ``is_baseline`` this restricts the rivals to the
    # rows that claim to be one. Without it, the "best rival" was simply
    # the highest-scoring non-model row - which for drought is
    # ``drought_anomaly``, one of the model's OWN gold columns, so the
    # ladder was comparing drought against a part of itself and calling
    # that a bar. Whether a composite beats its own best component is a
    # real and important question - it is what rejected five composites
    # in this repository - but it is a DIFFERENT question from whether
    # the hazard has been validated against an outcome, which is what
    # this ladder reports.
    declared = (
        rivals[rivals["is_baseline"].astype(bool)]
        if "is_baseline" in rivals.columns else rivals
    )
    bar_note = ""
    if "is_baseline" in rivals.columns and declared.empty:
        return TierResult(
            evidence.hazard, Tier.T0_UNVALIDATED,
            "scored, but every rival in the artefact is flagged "
            "is_baseline=False - there is no declared bar to clear, and a "
            "model's own components are not one",
            evidence.label, float(model_row[evidence.score_col]),
            source=evidence.source,
        )
    if "is_baseline" not in rivals.columns:
        bar_note = " (artefact declares no baselines; best rival used)"
    rivals = declared
    best = rivals.loc[rivals[evidence.score_col].idxmax()]
    model_score = float(model_row[evidence.score_col])
    rival_score = float(best[evidence.score_col])
    margin = model_score - rival_score
    spread = (
        float(model_row[evidence.spread_col])
        if evidence.spread_col and evidence.spread_col in frame.columns
        and pd.notna(model_row.get(evidence.spread_col))
        else None
    )
    rival_name = str(best[evidence.predictor_col])

    # The paired cluster bootstrap, where one has been computed. It is the
    # statistic that answers "can this sample tell them apart", and it
    # OVERRIDES the fold spread, which includes the variation the two
    # predictors share and is therefore too conservative: drought's
    # +0.0586 sits inside a 0.0815 by-state spread while the paired
    # interval resolves it at [+0.0080, +0.1329].
    paired = _paired(evidence, root, rival_name)
    ci_low = ci_high = None
    clusters = needed = None
    if paired is not None:
        ci_low = float(paired["ci_low"])
        ci_high = float(paired["ci_high"])
        clusters = int(paired["clusters"]) if pd.notna(paired.get("clusters")) else None
        needed = (
            int(paired["clusters_needed"])
            if pd.notna(paired.get("clusters_needed")) else None
        )

    def result(tier: Tier, reason: str) -> TierResult:
        return TierResult(
            evidence.hazard, tier, reason, evidence.label, model_score,
            rival_name, rival_score, margin, spread, evidence.source,
            ci_low=ci_low, ci_high=ci_high, clusters=clusters,
            clusters_needed=needed,
        )

    robust = (
        "" if spread is None
        else (" - gap exceeds the fold spread" if abs(margin) > spread
              else f" - but the gap is INSIDE the fold spread of {spread:.4f}, "
                   "so it is one fold from reversing")
    )
    if margin <= 0.0:
        return result(
            Tier.T0_UNVALIDATED,
            f"scored and beaten: {rival_name} reaches {rival_score:.4f} "
            f"against {model_score:.4f} ({margin:+.4f}){robust}",
        )

    # AHEAD IS NOT THE SAME AS RESOLVED. This used to promote on the SIGN
    # of the margin alone, which put wind at T2 on +0.0013 against a
    # 0.0379 fold spread while the reason string beside it said the gap
    # was "one fold from reversing". ``_tier_from_json`` already refused
    # an unresolved pass for tropical cyclone; this is the same rule
    # applied to the nine hazards scored from CSV.
    if ci_low is not None and ci_high is not None and ci_low <= 0.0 <= ci_high:
        shortfall = (
            "" if needed is None
            else f"; ~{needed:,} clusters would be needed to resolve it"
        )
        return result(
            Tier.T0_UNVALIDATED,
            f"ahead of {rival_name} by {margin:+.4f} but UNRESOLVED: the "
            f"paired 95% interval [{ci_low:+.4f}, {ci_high:+.4f}] spans "
            f"zero on {clusters} clusters{shortfall}",
        )

    reached = (
        Tier.T3_MEASURED if evidence.label is LabelKind.MEASURED
        else Tier.T2_CORRELATED
    )
    cap = "" if evidence.label is LabelKind.MEASURED else " (proxy label caps at T2)"
    resolution = (
        "" if ci_low is None
        else f", paired interval [{ci_low:+.4f}, {ci_high:+.4f}] excludes zero"
    )
    # No paired evidence means the fold spread is all there is, so say
    # which bar was actually cleared rather than letting the two read alike.
    if ci_low is None:
        resolution = (
            f" - on the fold spread alone; no paired interval was measured "
            f"against {rival_name}"
        )
    return result(
        reached,
        f"beats {rival_name} by {margin:+.4f} on a blocked "
        f"statistic{cap}{bar_note}{robust}{resolution}",
    )


def tier_table(
    hazards: tuple[str, ...] | None = None, root: Path | None = None,
) -> pd.DataFrame:
    """Every hazard's computed tier, one row each.

    Hazards with no :data:`EVIDENCE` entry appear at T0. That is the point:
    absence of evidence produces the lowest tier automatically, so a hazard
    cannot be omitted into looking better.
    """
    declared = {e.hazard: e for e in EVIDENCE}
    keys = hazards if hazards is not None else tuple(sorted(declared))
    rows = []
    for key in keys:
        evidence = declared.get(key)
        result = (
            compute_tier(evidence, root) if evidence is not None
            else TierResult(
                key, Tier.TX_NO_EVIDENCE,
                "no evidence declared for this hazard", LabelKind.NONE,
            )
        )
        rows.append({
            "hazard": result.hazard,
            "tier": int(result.tier),
            "tier_name": result.tier.label,
            "label": result.label.value,
            "model_score": result.model_score,
            "rival": result.rival,
            "rival_score": result.rival_score,
            "margin": result.margin,
            "spread": result.spread,
            "margin_exceeds_spread": result.margin_exceeds_spread,
            "reason": result.reason,
            "source": result.source,
        })
    return pd.DataFrame(rows)
