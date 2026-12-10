"""Validation tiers must be computed from evidence, never asserted.

The defect this replaces: thermal carried the free-text status
``validated`` for three weeks on the strength of 0.885 and 0.846 with no
baseline beside them. Both baselines were declared and neither was ever
scored. A hand-written status cannot catch that, because the thing it
asserts is the thing nobody checked.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import ClassVar

import pandas as pd
import pytest

from hazard_platform.validation.tiers import (
    EVIDENCE,
    Evidence,
    LabelKind,
    Tier,
    TierResult,
    compute_tier,
    tier_table,
)


def _write(tmp_path: Path, name: str, frame: pd.DataFrame) -> Path:
    path = tmp_path / name
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    return path


@pytest.mark.unit
class TestTheLadderIsOrdered:
    def test_tiers_compare_as_they_read(self) -> None:
        assert Tier.T0_UNVALIDATED < Tier.T1_CONFORMANCE < Tier.T2_CORRELATED
        assert Tier.T2_CORRELATED < Tier.T3_MEASURED < Tier.T4_CALIBRATED

    def test_every_tier_has_a_name(self) -> None:
        assert {t.label for t in Tier} == {
            "NO EVIDENCE", "unvalidated", "conformance", "correlated",
            "measured", "calibrated",
        }

    def test_only_the_absence_sentinel_is_not_a_rung(self) -> None:
        assert [t for t in Tier if not t.is_rung] == [Tier.TX_NO_EVIDENCE]


@pytest.mark.unit
class TestBeatenIsNotARung:
    """A model scored and losing has measured something, not achieved a tier."""

    def _beaten(self, tmp_path) -> TierResult:
        _write(tmp_path, "s.csv", pd.DataFrame({
            "predictor": ["x__hazard_index", "precipitation"],
            "auc_by_state_mean": [0.70, 0.90],
            "auc_by_state_std": [0.01, 0.01],
        }))
        return compute_tier(
            Evidence("x", "s.csv", LabelKind.MEASURED,
                     model_contains="hazard_index"),
            root=tmp_path,
        )

    def test_a_beaten_model_is_T0(self, tmp_path) -> None:
        assert self._beaten(tmp_path).tier is Tier.T0_UNVALIDATED

    def test_the_reason_names_the_rival_and_the_margin(self, tmp_path) -> None:
        reason = self._beaten(tmp_path).reason
        assert "precipitation" in reason
        assert "-0.2000" in reason

    def test_the_scores_survive_on_the_result(self, tmp_path) -> None:
        """Losing is recorded, not discarded - it is a measurement."""
        result = self._beaten(tmp_path)
        assert result.model_score == pytest.approx(0.70)
        assert result.rival_score == pytest.approx(0.90)


@pytest.mark.unit
class TestAModelWithNoRivalCannotPass:
    """Thermal's defect, mechanised."""

    def test_a_lone_model_row_is_T0_however_good(self, tmp_path) -> None:
        _write(tmp_path, "s.csv", pd.DataFrame({
            "predictor": ["x__hazard_index"],
            "auc_by_state_mean": [0.99],
            "auc_by_state_std": [0.001],
        }))
        result = compute_tier(
            Evidence("x", "s.csv", LabelKind.MEASURED,
                     model_contains="hazard_index"),
            root=tmp_path,
        )
        assert result.tier is Tier.T0_UNVALIDATED
        assert "NO RIVAL" in result.reason
        assert result.model_score == pytest.approx(0.99)

    def test_a_model_absent_from_its_own_artefact_is_T0(self, tmp_path) -> None:
        _write(tmp_path, "s.csv", pd.DataFrame({
            "predictor": ["precipitation"], "auc_by_state_mean": [0.9],
        }))
        result = compute_tier(
            Evidence("x", "s.csv", LabelKind.MEASURED,
                     model_contains="hazard_index"),
            root=tmp_path,
        )
        assert result.tier is Tier.T0_UNVALIDATED
        assert "not scored" in result.reason


@pytest.mark.unit
class TestTheLabelCapsTheTier:
    def _winner(self, tmp_path, label: LabelKind) -> TierResult:
        _write(tmp_path, "s.csv", pd.DataFrame({
            "predictor": ["x__hazard_index", "precipitation"],
            "auc_by_state_mean": [0.90, 0.70],
            "auc_by_state_std": [0.01, 0.01],
        }))
        return compute_tier(
            Evidence("x", "s.csv", label, model_contains="hazard_index"),
            root=tmp_path,
        )

    def test_a_measured_label_can_reach_T3(self, tmp_path) -> None:
        assert self._winner(tmp_path, LabelKind.MEASURED).tier is Tier.T3_MEASURED

    def test_a_proxy_label_caps_at_T2(self, tmp_path) -> None:
        """Beating a rival on a stand-in is not the same claim as beating
        one on an instrument reading."""
        result = self._winner(tmp_path, LabelKind.PROXY)
        assert result.tier is Tier.T2_CORRELATED
        assert "proxy label caps at T2" in result.reason


@pytest.mark.unit
class TestConformance:
    def test_full_agreement_is_T1(self, tmp_path) -> None:
        _write(tmp_path, "c.csv", pd.DataFrame({
            "environment": list("abcde"), "agrees": [True] * 5,
        }))
        result = compute_tier(
            Evidence("x", "c.csv", LabelKind.STANDARD, kind="conformance"),
            root=tmp_path,
        )
        assert result.tier is Tier.T1_CONFORMANCE
        assert "5" in result.reason

    def test_one_disagreement_drops_to_T0(self, tmp_path) -> None:
        _write(tmp_path, "c.csv", pd.DataFrame({
            "environment": list("abcde"), "agrees": [True, True, False, True, True],
        }))
        result = compute_tier(
            Evidence("x", "c.csv", LabelKind.STANDARD, kind="conformance"),
            root=tmp_path,
        )
        assert result.tier is Tier.T0_UNVALIDATED
        assert "1 of 5" in result.reason


@pytest.mark.unit
class TestTheGapIsComparedWithTheNoise:
    """Symmetrically, which the first version got wrong."""

    def _result(self, tmp_path, model: float, spread: float) -> TierResult:
        _write(tmp_path, "s.csv", pd.DataFrame({
            "predictor": ["x__hazard_index", "rival"],
            "auc_by_state_mean": [model, 0.80],
            "auc_by_state_std": [spread, 0.01],
        }))
        return compute_tier(
            Evidence("x", "s.csv", LabelKind.MEASURED,
                     model_contains="hazard_index"),
            root=tmp_path,
        )

    def test_a_wide_win_is_robust(self, tmp_path) -> None:
        assert self._result(tmp_path, 0.95, 0.01).margin_exceeds_spread is True

    def test_a_narrow_win_is_flagged_not_counted_silently(self, tmp_path) -> None:
        result = self._result(tmp_path, 0.82, 0.10)
        assert result.tier is Tier.T3_MEASURED          # it is still a win
        assert result.margin_exceeds_spread is False     # but a fragile one
        assert "INSIDE the fold spread" in result.reason

    def test_a_WIDE_LOSS_is_also_robust(self, tmp_path) -> None:
        """The bug: comparing ``margin > spread`` made every loss read as
        ambiguous however large. Snow's -0.177 against a 0.118 spread is a
        robust loss and was reported as an inconclusive one."""
        result = self._result(tmp_path, 0.50, 0.05)
        assert result.margin < 0
        assert result.margin_exceeds_spread is True

    def test_no_spread_reported_is_None_not_False(self, tmp_path) -> None:
        """Absent is not the same as narrow."""
        _write(tmp_path, "s.csv", pd.DataFrame({
            "predictor": ["x__hazard_index", "rival"],
            "auc_per_gauge_mean": [0.9, 0.8],
        }))
        result = compute_tier(
            Evidence("x", "s.csv", LabelKind.MEASURED,
                     score_col="auc_per_gauge_mean", spread_col=None,
                     model_contains="hazard_index"),
            root=tmp_path,
        )
        assert result.margin_exceeds_spread is None


@pytest.mark.unit
class TestAbsenceOfEvidenceIsNotARung:
    """An absent artefact must NOT read as "scored and beaten".

    These asserted ``T0_UNVALIDATED`` - the same value a hazard gets for
    being measured against its rival and losing. Then a history rewrite
    deleted this module's evidence files and ten of seventeen hazards
    silently became "unvalidated": salt spray fell from calibrated to
    unvalidated, drought and flood from measured, and the ladder printed
    ``T0=12 T1=5`` as though it were a finding. Nothing had been
    remeasured; the files were simply gone.

    So absence now has its own value BELOW the ladder, and these tests pin
    the distinction rather than the old conflation.
    """

    def test_a_missing_artefact_is_not_on_the_ladder(self, tmp_path) -> None:
        result = compute_tier(
            Evidence("x", "nope.csv", LabelKind.MEASURED), root=tmp_path,
        )
        assert result.tier is Tier.TX_NO_EVIDENCE
        assert not result.tier.is_rung

    def test_an_empty_artefact_is_not_on_the_ladder(self, tmp_path) -> None:
        """A file that exists and says nothing is still no evidence."""
        _write(tmp_path, "empty.csv", pd.DataFrame({"predictor": []}))
        result = compute_tier(
            Evidence("x", "empty.csv", LabelKind.MEASURED), root=tmp_path,
        )
        assert result.tier is Tier.TX_NO_EVIDENCE

    def test_absence_sorts_below_being_beaten(self, tmp_path) -> None:
        """The ordering is the point, not just the label.

        A hazard that was scored and lost has MEASURED something, and that
        is recorded. One with no artefact has not. Any ``>=`` comparison or
        ``min`` over tiers has to put them in that order.
        """
        assert Tier.TX_NO_EVIDENCE < Tier.T0_UNVALIDATED
        _write(tmp_path, "s.csv", pd.DataFrame({
            "predictor": ["x__hazard_index", "precipitation"],
            "auc_by_state_mean": [0.70, 0.90],
            "auc_by_state_std": [0.01, 0.01],
        }))
        beaten = compute_tier(
            Evidence("x", "s.csv", LabelKind.MEASURED,
                     model_contains="hazard_index"),
            root=tmp_path,
        )
        assert beaten.tier is Tier.T0_UNVALIDATED
        assert Tier.TX_NO_EVIDENCE < beaten.tier
        assert beaten.tier.is_rung

    def test_a_hazard_with_no_declaration_is_not_on_the_ladder(self) -> None:
        """A hazard cannot be omitted into looking better."""
        # ``galloping`` stood here until it was declared with physics
        # conformance evidence. The test needs a name nothing declares, or
        # it stops testing absence and starts testing galloping.
        table = tier_table(hazards=("not_a_hazard",))
        assert int(table["tier"].iloc[0]) == -1
        assert "no evidence declared" in table["reason"].iloc[0]

    def test_a_pooled_only_artefact_refuses_to_score(self, tmp_path) -> None:
        """A blocked statistic is required; pooled can be earned by
        learning which units are habitually hazardous."""
        _write(tmp_path, "s.csv", pd.DataFrame({
            "predictor": ["x__hazard_index", "rival"], "auc_pooled": [0.9, 0.8],
        }))
        result = compute_tier(
            Evidence("x", "s.csv", LabelKind.MEASURED,
                     model_contains="hazard_index"),
            root=tmp_path,
        )
        assert result.tier is Tier.T0_UNVALIDATED
        assert "blocked statistic" in result.reason


@pytest.mark.unit
class TestTheRealRepositoryState:
    """The committed evidence, so a regression in it fails here."""

    @pytest.fixture(scope="class")
    def table(self) -> pd.DataFrame:
        return tier_table().set_index("hazard")

    def test_every_declared_evidence_file_exists(self) -> None:
        """Every hazard is ON the ladder - no evidence gaps.

        Matched on the REASON STRING until a history rewrite deleted ten of
        these files: the string still matched, so this test did fire, but
        every OTHER test and every summary saw only "T0 unvalidated" and
        read the gap as a result. The tier itself now carries the
        distinction, so this asserts on that rather than on prose that a
        reworded message would slip past.
        """
        gaps = [
            (e.hazard, e.source) for e in EVIDENCE
            if not compute_tier(e).tier.is_rung
        ]
        assert not gaps, (
            f"{len(gaps)} declared artefacts are absent, so these hazards "
            f"have no evidence rather than a low tier: {gaps}"
        )

    def test_no_hazard_claims_T4_right_now(self, table) -> None:
        """Salt spray held T4 and lost it to a MEASUREMENT, not a rewrite.

        The magnitude branch used to return T4 as soon as its artefact
        parsed, so the rung recorded that a calibration had been RUN. Its
        total chloride flux is 0.0279 of TDep's - 35.9x low - because an
        upstream wind-exposure fix removed a 2.39x gain from a quantity
        the whitecap law raises to the 3.41 power, and nothing re-solved
        the deposition maxima afterwards.

        If a future calibration earns it back this test is the thing to
        change, deliberately, with the ratio quoted.
        """
        fours = table.index[table["tier"] == 4].tolist()
        assert not fours, (
            f"{fours} claim T4; the last hazard to do so was salt spray, "
            "and it lost the rung at a measured 35.9x magnitude miss"
        )

    def test_salt_spray_records_why_it_lost_the_rung(self, table) -> None:
        """A dropped tier has to say what dropped it, or it reads as an
        absent artefact - which is a different claim entirely."""
        row = table.loc["salt_spray"]
        assert int(row["tier"]) == 0
        assert "off the measured deposition" in row["reason"]
        assert row["model_score"] is not None

    def test_the_T4_path_is_not_dead_code(self) -> None:
        """A rung nothing can reach is not a standard, it is decoration.

        Salt spray's own artefact is the fixture: hand it a ratio inside
        the tolerance and the branch must award the rung and quote the
        number it used.
        """
        import pandas as pd

        evidence = next(e for e in EVIDENCE if e.kind == "magnitude")
        root = Path(tempfile.mkdtemp())
        target = root / evidence.source
        target.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([{evidence.magnitude_col: 0.8}]).to_csv(
            target, index=False,
        )
        result = compute_tier(evidence, root=root)
        assert int(result.tier) == 4
        assert "within" in result.reason
        assert "0.8" in result.reason

    def test_a_zero_magnitude_is_not_a_calibration(self) -> None:
        """A model producing nothing matches no observation.

        Without this the ``1 / ratio`` in the tolerance check divides by
        zero, and the hazard whose chain was hard-zeroed on 73 % of cells
        is exactly the one that would have hit it.
        """
        import pandas as pd

        evidence = next(e for e in EVIDENCE if e.kind == "magnitude")
        root = Path(tempfile.mkdtemp())
        target = root / evidence.source
        target.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([{evidence.magnitude_col: 0.0}]).to_csv(
            target, index=False,
        )
        result = compute_tier(evidence, root=root)
        assert int(result.tier) == 0
        assert "produces nothing" in result.reason

    def test_drought_and_flood_reach_T3(self, table) -> None:
        assert int(table.loc["drought", "tier"]) == 3
        assert int(table.loc["flood", "tier"]) == 3

    def test_snow_is_the_only_proxy_hazard_to_reach_T2(self, table) -> None:
        """SNOW REACHED T2 on 2026-10-21, and it is still the only one.

        The measurement that moved it: every strong term in its composite
        was multiplied by a wet-snow adhesion band,
        ``exp(-(T-0.5)^2/(2*1.5^2))``, which is 0.0012 at -5 C - while 28 %
        of reported snow events occur below -5 C and
        ``wet_snow_precipitation`` was exactly zero on 30 % of event days.
        That band is right for snow STICKING to a conductor and wrong for
        snow LOAD, which is mass.

        Feeding the phase partition the daily MINIMUM temperature instead
        of the mean - same kernel, same thresholds, no fitted parameters -
        moved the index from 0.706 to 0.948 pooled and beat the
        ``cold_and_wet`` baseline by +0.0324 [+0.0228, +0.0432] pooled and
        +0.0196 [+0.0143, +0.0250] per county, resolved on both, in 9 of 9
        yearly folds.

        T2 rather than T3 because the label is a PROXY: a damage report is
        hazard x population x reporting practice. A measured snow label -
        SNODAS, SNOTEL SWE - is what could promote it further.
        """
        proxies = table[table["label"] == "proxy"]
        assert len(proxies) >= 5
        reached = set(proxies[proxies["tier"] >= 2].index)
        assert reached == {"snow"}, (
            f"proxy hazards at T2 or above are {sorted(reached)}; if that "
            "changed, name the measurement that moved it"
        )
        assert int(table.loc["snow", "tier"]) == 2

    def test_droughts_win_is_inside_its_own_fold_spread(self, table) -> None:
        """The single acceptance is marginal, and must be quoted that way.

        +0.0586 against a by-state spread of 0.0815: one fold from
        reversing. Pinned so the claim 'one composite beats its baseline'
        cannot be repeated without this qualifier attached.
        """
        row = table.loc["drought"]
        assert row["margin"] > 0
        assert row["margin_exceeds_spread"] is False

    def test_the_robust_gaps_are_named(self, table) -> None:
        """Which comparisons the fold spread can resolve at all.

        This asserted ``{"snow"}`` - snow's -0.1768 LOSS was the only gap
        wider than its own fold spread. Snow now WINS by +0.0303, which is
        inside its spread, so no gap on this artefact is robust by the
        fold-spread test.

        That is a weakness of the fold spread, not of the models, and it is
        why ``validation/power.py`` exists: the spread of one predictor
        includes the variation it SHARES with its rival, which cancels in
        the paired difference. Measured paired, snow's win IS resolved -
        +0.0324 [+0.0228, +0.0432] - while the fold spread calls it
        ambiguous. Prefer ``resolution.csv`` over this column.
        """
        scored = table[table["margin"].notna() & table["spread"].notna()]
        robust = set(scored[scored["margin_exceeds_spread"]].index)
        assert robust == set(), (
            f"fold-spread-robust gaps are {sorted(robust)}; if that changed, "
            "name the measurement that moved it - and prefer the paired "
            "interval in resolution.csv, which is the better statistic"
        )


@pytest.mark.unit
class TestTheLegacyStatusStringCannotOutRunTheEvidence:
    """The registry's free-text status must not claim more than is proven.

    The two are not required to be identical. ``validated-with-caveats`` is
    a weaker claim than the evidence may support - flood reaches T3 on
    gauges while carrying that label because it loses on the other of its
    two headline numbers, and being conservative is allowed.

    What is NOT allowed is the reverse. ``validated`` is the strong claim
    and requires T3 or better. Thermal carried exactly that string while
    its computed tier was T0, because its declared baselines were never
    scored - this test is what would have caught it.
    """

    #: Minimum computed tier each legacy string is permitted to assert.
    FLOOR: ClassVar[dict[str, Tier]] = {
        "validated": Tier.T3_MEASURED,
        "validated-with-caveats": Tier.T0_UNVALIDATED,
        "conformance-only": Tier.T1_CONFORMANCE,
        "no-observed-proxy": Tier.T0_UNVALIDATED,
        "unvalidated": Tier.T0_UNVALIDATED,
    }

    @pytest.fixture(scope="class")
    def registry(self):
        import sys
        from pathlib import Path

        sys.path.insert(
            0, str(Path(__file__).resolve().parents[3] / "examples"),
        )
        import generate_all_hazards as module

        return module

    def test_every_status_string_is_known(self, registry) -> None:
        unknown = {
            spec.validation for spec in registry.HAZARDS
            if spec.validation not in self.FLOOR
        }
        assert not unknown, f"unmapped status strings: {sorted(unknown)}"

    def test_no_status_claims_more_than_the_evidence(self, registry) -> None:
        computed = tier_table().set_index("hazard")["tier"].to_dict()
        offenders = []
        for spec in registry.HAZARDS:
            floor = self.FLOOR[spec.validation]
            actual = Tier(computed.get(spec.key, 0))
            if actual < floor:
                offenders.append(
                    f"{spec.key}: says {spec.validation!r} (needs "
                    f"{floor.label}) but evidence supports {actual.label}"
                )
        assert not offenders, "\n".join(offenders)

    def test_the_strong_claim_is_reserved_for_measured_evidence(
        self, registry,
    ) -> None:
        """Only a measured label can carry a bare 'validated'."""
        computed = tier_table().set_index("hazard")
        for spec in registry.HAZARDS:
            if spec.validation != "validated":
                continue
            assert spec.key in computed.index, (
                f"{spec.key} claims 'validated' with no declared evidence"
            )
            assert computed.loc[spec.key, "label"] == "measured", (
                f"{spec.key} claims 'validated' on a "
                f"{computed.loc[spec.key, 'label']} label"
            )

    def test_a_hazard_claiming_validated_on_T0_fails_this_check(self) -> None:
        """The thermal defect, reproduced against the rule that now bans it."""
        floor = self.FLOOR["validated"]
        assert Tier.T0_UNVALIDATED < floor
