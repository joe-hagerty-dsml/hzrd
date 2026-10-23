"""Tests for the physics-conformance harness.

This harness exists because seven hazards had no outcome label and were
therefore never scored at all. "No outcome data" is not "no evidence
possible": the alternative is to ask whether the implementation reproduces
the orderings its published physics requires, which is the same kind of
evidence corrosion is held to against ISO 9223.

What it found is the reason to test it carefully: every required ordering
holds for the hazards' PHYSICAL quantities while several of the composite
indices built from them fail, and two INVERT. A harness that reported that
backwards would be worse than none.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "examples"))

import validate_physics_conformance as P


@pytest.mark.unit
class TestTheClaimsAreWellFormed:
    """A claim that cannot fail is not evidence."""

    def test_every_suite_declares_a_physical_column(self) -> None:
        """The index alone cannot distinguish the two failure modes.

        If the physical term obeys the ordering and the composite does
        not, the physics is right and the blend is burying it. Without the
        physical column every failure looks like broken physics.
        """
        for suite in P.SUITES:
            assert suite.physical_col, suite.hazard

    def test_every_claim_names_regimes_that_exist(self) -> None:
        """A typo'd regime name would raise at run time, not silently pass,
        but it would raise halfway through a long run rather than here."""
        for suite in P.SUITES:
            names = {r.name for r in suite.regimes}
            for claim in suite.claims:
                assert claim.stronger in names, (suite.hazard, claim.stronger)
                assert claim.weaker in names, (suite.hazard, claim.weaker)

    def test_every_claim_states_its_physical_basis(self) -> None:
        """An ordering with no stated reason is an assertion, and this
        harness exists because seven statuses were assertions."""
        for suite in P.SUITES:
            for claim in suite.claims:
                assert len(claim.because) > 40, (suite.hazard, claim.because)

    def test_no_claim_compares_a_regime_with_itself(self) -> None:
        for suite in P.SUITES:
            for claim in suite.claims:
                assert claim.stronger != claim.weaker, suite.hazard

    def test_required_ratios_are_at_least_one(self) -> None:
        """A ratio below 1.0 would ask for the ordering to be REVERSED."""
        for suite in P.SUITES:
            for claim in suite.claims:
                assert claim.ratio >= 1.0, (suite.hazard, claim.ratio)


@pytest.mark.unit
class TestTheRatioArithmetic:
    """The zero cases, which are where a necessary condition shows up."""

    @staticmethod
    def _suite(strong: float, weak: float, ratio: float = 1.0) -> pd.DataFrame:
        suite = P.Suite(
            hazard="probe", index_col="idx", physical_col="phys",
            regimes=(P.Regime("a"), P.Regime("b")),
            claims=(P.Claim("a", "b", "a necessary condition for the probe "
                            "hazard, stated at length to pass the guard"),),
        )
        suite.claims[0].ratio = ratio
        scores = {"a": {"idx": strong, "phys": strong},
                  "b": {"idx": weak, "phys": weak}}
        import unittest.mock as mock
        with mock.patch.object(
            P, "_run_regime", side_effect=lambda s, r: scores[r.name],
        ):
            return P.evaluate(suite)

    def test_a_zero_weaker_side_satisfies_any_ratio(self) -> None:
        """Which is the right answer for a NECESSARY condition.

        Sand does not swell at all, so ``swell_strain`` is exactly zero
        there and the clay/sand ratio is infinite. Treating that as a
        division error - or as a failure - would discard the cleanest
        evidence in the suite.
        """
        table = self._suite(0.4, 0.0, ratio=5.0)
        assert table["agrees"].all()
        assert (table["observed_ratio"] == float("inf")).all()

    def test_both_zero_fails(self) -> None:
        """Nothing happening everywhere is not the ordering holding."""
        table = self._suite(0.0, 0.0)
        assert not table["agrees"].any()

    def test_a_zero_stronger_side_fails(self) -> None:
        table = self._suite(0.0, 0.3)
        assert not table["agrees"].any()

    def test_a_ratio_below_the_requirement_fails(self) -> None:
        """Galloping's ice claim is the live case: the index puts ice at
        1.78x where an on/off condition needs 3x, and it must read as a
        failure rather than as an ordering that held."""
        table = self._suite(1.78, 1.0, ratio=3.0)
        assert not table["agrees"].any()
        assert table["observed_ratio"].iloc[0] == pytest.approx(1.78)

    def test_the_index_and_the_physical_term_are_reported_separately(
        self,
    ) -> None:
        table = self._suite(0.4, 0.2)
        assert set(table["quantity"]) == {"index", "physical"}


@pytest.mark.unit
class TestTheBlockedArtefacts:
    """Two hazards no weather regime can reach, recorded as a fact."""

    def test_both_blocked_hazards_name_the_wiring_gap(self) -> None:
        """An absent file reads as "nobody got round to it"; these two are
        a specific, fixable gap - the runners never read ctx.met."""
        assert len(P.STRUCTURALLY_BLOCKED) == 2
        for hazard, reason in P.STRUCTURALLY_BLOCKED:
            assert "never reads ctx.met" in reason, hazard
            assert hazard in {"snow_shedding", "line_slap"}

    def test_a_blocked_artefact_is_not_read_as_a_failed_test(
        self, tmp_path,
    ) -> None:
        """The tier ladder must distinguish "could not be tested" from
        "was tested and disagreed with the physics"."""
        from hazard_platform.validation.tiers import (
            Evidence,
            LabelKind,
            compute_tier,
        )

        target = tmp_path / "probe_validation"
        target.mkdir()
        pd.DataFrame([{
            "hazard": "probe", "quantity": "structural", "because":
            "the runner never reads ctx.met", "agrees": False,
            "blocked": True,
        }]).to_csv(target / "conformance.csv", index=False)
        result = compute_tier(
            Evidence("probe", "probe_validation/conformance.csv",
                     LabelKind.NONE, kind="conformance"),
            root=tmp_path,
        )
        assert int(result.tier) == 0
        assert "NOT TESTABLE AS WIRED" in result.reason
        assert "disagree" not in result.reason


@pytest.mark.unit
class TestTheTierReadsTheSplit:
    """Physics-conforms-composite-does-not is its own verdict."""

    @staticmethod
    def _write(tmp_path, physical_ok: bool, index_ok: bool) -> Path:
        target = tmp_path / "probe_validation"
        target.mkdir(exist_ok=True)
        rows = [
            {"hazard": "probe", "quantity": "physical", "agrees": physical_ok,
             "because": "x"},
            {"hazard": "probe", "quantity": "index", "agrees": index_ok,
             "because": "x"},
        ]
        pd.DataFrame(rows).to_csv(target / "conformance.csv", index=False)
        return tmp_path

    def _tier(self, tmp_path, physical_ok, index_ok):
        from hazard_platform.validation.tiers import (
            Evidence,
            LabelKind,
            compute_tier,
        )

        root = self._write(tmp_path, physical_ok, index_ok)
        return compute_tier(
            Evidence("probe", "probe_validation/conformance.csv",
                     LabelKind.STANDARD, kind="conformance"),
            root=root,
        )

    def test_physics_right_composite_wrong_is_named_as_such(
        self, tmp_path,
    ) -> None:
        """The live finding for frost heave, galloping and wet-dry: every
        physical ordering holds and the index fails. Reporting that as
        plain non-conformance would send someone to fix the physics."""
        result = self._tier(tmp_path, physical_ok=True, index_ok=False)
        assert int(result.tier) == 0
        assert "PHYSICS CONFORMS, COMPOSITE DOES NOT" in result.reason

    def test_both_right_reaches_T1(self, tmp_path) -> None:
        result = self._tier(tmp_path, physical_ok=True, index_ok=True)
        assert int(result.tier) == 1

    def test_physics_wrong_is_plain_non_conformance(self, tmp_path) -> None:
        """If the physical term fails too, the physics itself is wrong and
        must NOT be reported as a composite problem."""
        result = self._tier(tmp_path, physical_ok=False, index_ok=True)
        assert int(result.tier) == 0
        assert "PHYSICS CONFORMS" not in result.reason
