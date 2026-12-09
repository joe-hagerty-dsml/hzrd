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
from pyspark.sql.types import StructType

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

        # one_run=False on purpose: these tests exercise the RATIO
        # arithmetic, and the separate-run path is the one that takes a
        # per-regime score dict. The default flipped to one_run when the
        # shared-normalisation comparison was shown to be the only valid
        # one for a min-maxed index, which silently stopped these mocks
        # being called at all.
        with mock.patch.object(
            P, "_run_regime", side_effect=lambda s, r: scores[r.name],
        ):
            return P.evaluate(suite, one_run=False)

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

    def test_nothing_is_structurally_blocked_any_more(self) -> None:
        """Snow shedding and line slap stood here until they were wired.

        This test asserted there were exactly TWO blocked hazards, naming
        the gap - their runners never read ``ctx.met``, so their forcing
        came from a mock generator and no weather scenario could reach
        them. Both are wired now and tested like every other hazard, so
        the list is empty and that is the assertion worth keeping: a new
        entry here means a hazard has become unreachable again.
        """
        assert P.STRUCTURALLY_BLOCKED == ()

    def test_both_wired_hazards_are_now_tested(self) -> None:
        """And they are tested, not merely runnable.

        Being reachable is not the same as being held to anything: the
        point of the wiring was to put them under the same ordering claims
        as everything else, which is where both turned out to FAIL the
        load requirement - on the physical probability as well as the
        index, so in the physics rather than the blend.
        """
        tested = {s.hazard for s in P.SUITES}
        assert {"snow_shedding", "line_slap"} <= tested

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


@pytest.mark.unit
class TestTheConfoundsThatHadToComeOut:
    """Three confounds each produced a confident wrong answer first.

    They are pinned because every one of them is invisible in the output:
    a confounded comparison returns a plausible number, not an error.
    """

    def test_the_shared_normalisation_run_is_the_default(self) -> None:
        """A min-maxed index cannot be compared across separate runs.

        Each run stretches its own narrow spread across [0, 1], so two
        separately-run regimes are incomparable however severe one is.
        Measured, that alone turned six holding orderings into failures -
        and it is the reason an earlier commit wrongly concluded that
        three composites were inverting their own physics.
        """
        import inspect

        signature = inspect.signature(P.evaluate)
        assert signature.parameters["one_run"].default is True

    def test_the_support_sweep_is_flattened_in_one_run_mode(self) -> None:
        """The demo builders linspace assets across cells on purpose.

        So one regime per cell hands each a different span, clearance and
        current. Measured: thermal sag failed all three orderings on its
        own PHYSICAL quantity because the cell holding the hot regime also
        held the shortest span - a weather conclusion drawn from an asset
        gradient.

        THIS USED TO GREP THE SOURCE for ``template = frame.iloc[0]``, and
        broke the moment that line became ``_pinned_template(...)`` - while
        the flattening it was guarding was not merely intact but stronger.
        A source-text assertion tests the spelling of an implementation,
        not its behaviour, so it fails on a refactor and passes on a
        rewrite that silently drops the property.

        Pinning made the property STRUCTURAL rather than procedural: the
        fixture is a column -> SCALAR map, and the harness assigns that one
        scalar to every cell, so a per-cell sweep cannot survive whatever
        the builder did. What has to be guarded is therefore that the pin
        really is one scalar per column - not a list, not a per-cell array,
        which is the only shape that could reintroduce the gradient.

        Deliberately does NOT call the support builders: they end in
        ``_with_real()``, which reaches for 3DEP/SSURGO/NLCD, and a unit
        test that reads the network is a unit test that fails for reasons
        unrelated to what it asserts.
        """
        import json

        pin = json.loads(P.SUPPORT_PIN.read_text())
        assert pin, "the pinned fixture is empty"
        for hazard, values in pin.items():
            assert values, hazard
            for column, value in values.items():
                assert not isinstance(value, (list, tuple, dict)), (
                    f"{hazard}.{column} is {type(value).__name__}; a "
                    "non-scalar pin could carry a per-cell gradient back in"
                )
        # And the flatten site must consume the pin rather than the frame's
        # own first row, which is what made it environment-dependent.
        source = Path(P.__file__).read_text()
        assert "_pinned_template(suite.hazard, frame)" in source

    def test_no_regime_overrides_a_driver_its_own_shape_sets(self) -> None:
        """An exact x1.00 means a regime was compared with itself.

        Overrides are applied AFTER the time shape, so a regime carrying
        both ``met=_steady(3.0)`` and ``shape=_gusty`` had the steady wind
        put back and became identical to the steady regime. It failed at
        exactly 1.00, which reads as "the model cannot discriminate" and
        was really "there is nothing to discriminate".
        """
        shaped_drivers = {
            "_gusty": {"wind_speed_mps", "gust_speed_mps"},
            "_wet_dry_cycles": {"precipitation_mm",
                                "relative_humidity_mean_pct"},
            "_always_wet": {"precipitation_mm",
                            "relative_humidity_mean_pct"},
            "_always_dry": {"precipitation_mm",
                            "relative_humidity_mean_pct"},
        }
        for suite in P.SUITES:
            for regime in suite.regimes:
                if regime.shape is None:
                    continue
                clobbered = shaped_drivers.get(regime.shape.__name__, set())
                overlap = clobbered & set(regime.met)
                assert not overlap, (
                    f"{suite.hazard}/{regime.name} overrides {overlap}, "
                    f"which {regime.shape.__name__} sets - the override "
                    "wins and cancels the regime"
                )


@pytest.mark.unit
class TestTheScopedAndUnrequiredClaims:
    """``column`` and ``index_required``, added with the thaw-arm claims.

    Both narrow what a claim asserts, so both could be used to make a
    failing ordering disappear. These tests pin the ways they must not.
    """

    def test_a_scoped_claim_names_a_column_the_gold_frame_has(self) -> None:
        """A renamed column must raise, not turn the claim into a no-op.

        ``_wanted_columns`` raises on an absent column precisely so a
        scoped claim cannot silently stop being read. Checked here against
        the hazard's own schema rather than at run time.
        """
        import importlib
        for suite in P.SUITES:
            scoped = [c.column for c in suite.claims if c.column]
            if not scoped:
                continue
            module = importlib.import_module(
                f"hazard_platform.hazards.{suite.hazard}.schemas"
            )
            fields = {
                name
                for value in vars(module).values()
                if isinstance(value, StructType)
                for name in value.fieldNames()
            }
            # Guard the guard: an empty set would pass every column below.
            assert fields, f"{suite.hazard}: found no schema fields to check"
            for column in scoped:
                assert column in fields, (suite.hazard, column)

    def test_wanted_columns_includes_every_scoped_column(self) -> None:
        for suite in P.SUITES:
            wanted = P._wanted_columns(suite)
            assert suite.index_col in wanted
            for claim in suite.claims:
                if claim.column:
                    assert claim.column in wanted, (suite.hazard, claim.column)

    def test_wanted_columns_does_not_repeat(self) -> None:
        """A duplicated column would score the same claim twice and make a
        tier count disagree with the number of claims."""
        for suite in P.SUITES:
            wanted = P._wanted_columns(suite)
            assert len(wanted) == len(set(wanted)), suite.hazard

    def test_an_unrequired_claim_must_be_scoped_and_justified(self) -> None:
        """Exempting the composite is only legitimate for a claim that is
        a statement about some OTHER quantity, and it must say why.

        Without this, ``index_required=False`` is a way to delete an
        inconvenient failure.
        """
        for suite in P.SUITES:
            for claim in suite.claims:
                if claim.index_required:
                    continue
                assert claim.column, (suite.hazard, claim.stronger)
                assert "composite" in claim.because.lower(), (
                    suite.hazard, claim.stronger,
                )

    def test_exemptions_stay_rare(self) -> None:
        """One claim, in one hazard, with a structural reason.

        If this count grows, the mechanism is being used to manage results
        rather than to describe the model.
        """
        exempt = [
            (s.hazard, c.stronger, c.weaker)
            for s in P.SUITES for c in s.claims if not c.index_required
        ]
        assert exempt == [
            ("frost_heave", "silt_freeze_water", "silt_freeze_nothaw"),
        ], exempt

    @staticmethod
    def _tier(rows: list[dict], tmp_path: Path):
        from hazard_platform.validation.tiers import (
            Evidence,
            LabelKind,
            compute_tier,
        )

        target = tmp_path / "probe_validation"
        target.mkdir()
        pd.DataFrame(rows).to_csv(target / "conformance.csv", index=False)
        return compute_tier(
            Evidence("probe", "probe_validation/conformance.csv",
                     LabelKind.STANDARD, kind="conformance"),
            root=tmp_path,
        )

    def test_a_diagnostic_row_does_not_lower_the_tier(self, tmp_path) -> None:
        """It keeps its real ``agrees`` of False and is still not a failure.

        This is the whole mechanism: the composite is not held to an
        ordering it does not claim, and the number is recorded anyway.
        """
        result = self._tier([
            {"quantity": "physical", "agrees": True, "observed_ratio": 9.0,
             "because": "x"},
            {"quantity": "index", "agrees": True, "observed_ratio": 4.0,
             "because": "x"},
            {"quantity": "index-diagnostic", "agrees": False,
             "observed_ratio": 0.66,
             "because": "the composite makes no such claim"},
        ], tmp_path)
        assert result.tier.name.startswith("T1"), result.reason

    def test_a_genuine_index_failure_still_lowers_the_tier(
        self, tmp_path,
    ) -> None:
        """The exemption must not generalise to ordinary index rows.

        Same frame, with the failing row marked ``index`` instead of
        ``index-diagnostic``: it must read as the composite burying its
        own physics.
        """
        result = self._tier([
            {"quantity": "physical", "agrees": True, "observed_ratio": 9.0,
             "because": "x"},
            {"quantity": "index", "agrees": True, "observed_ratio": 4.0,
             "because": "x"},
            {"quantity": "index", "agrees": False, "observed_ratio": 0.66,
             "because": "x"},
        ], tmp_path)
        assert result.tier.name.startswith("T0"), result.reason
        assert "COMPOSITE DOES NOT" in result.reason

    def test_an_all_diagnostic_artefact_is_not_a_pass(self, tmp_path) -> None:
        """Marking every row diagnostic must not buy a tier for free."""
        result = self._tier([
            {"quantity": "index-diagnostic", "agrees": True,
             "observed_ratio": 9.0, "because": "x"},
        ], tmp_path)
        assert result.tier.name.startswith("T0"), result.reason
        assert "no required ordering" in result.reason


@pytest.mark.unit
class TestThePinnedSupportFrame:
    """The conformance artefacts must not depend on a cache.

    Every support builder ends in ``_with_real()``, which overlays measured
    3DEP/SSURGO/NLCD values wherever a reader reaches. So the artefacts
    moved with the environment: the committed frost-heave numbers did not
    reproduce (-4.6 % on the index) while two consecutive runs here were
    byte-identical, and hazards nothing had touched moved too (thermal
    sag 1.954 -> 1.864). ``validation.tiers`` computes a RUNG from these
    files, so the fixture is pinned.
    """

    def test_the_pin_exists(self) -> None:
        assert P.SUPPORT_PIN.exists(), (
            f"{P.SUPPORT_PIN} is missing; the conformance run would fall "
            "back to live readers"
        )

    def test_the_pin_covers_every_suite_that_takes_support(self) -> None:
        """Snow shedding and line slap take no support frame; the rest do."""
        import json

        import generate_all_hazards as G

        pin = json.loads(P.SUPPORT_PIN.read_text())
        for suite in P.SUITES:
            if getattr(G, f"_{suite.hazard}_support", None) is None:
                continue
            assert suite.hazard in pin, suite.hazard
            assert pin[suite.hazard], suite.hazard

    def test_a_missing_column_raises_rather_than_falling_back(self) -> None:
        """A silent fallback is how the cache dependence would return.

        If a support builder grows a column the pin does not cover, the run
        must stop and ask for a deliberate refresh - not quietly take that
        one column from whatever the readers happen to return.
        """
        frame = pd.DataFrame([{
            "h3_index_res9": "x", "slope_deg": 1.0,
            "a_column_the_pin_has_never_heard_of": 2.0,
        }])
        with pytest.raises(KeyError, match="refresh-support-pin"):
            P._pinned_template("frost_heave", frame)

    def test_identity_columns_are_never_pinned(self) -> None:
        """Each regime needs its own cell, so these must stay per-row.

        Flattening or pinning them would put every regime in one cell and
        the whole comparison would collapse onto a single series.
        """
        import json

        pin = json.loads(P.SUPPORT_PIN.read_text())
        for hazard, values in pin.items():
            for column in P.IDENTITY:
                assert column not in values, (hazard, column)

    def test_the_pin_is_plain_json_scalars(self) -> None:
        """It is committed evidence, so it has to diff readably and must
        not carry numpy types that serialise differently per version."""
        import json

        pin = json.loads(P.SUPPORT_PIN.read_text())
        for hazard, values in pin.items():
            for column, value in values.items():
                assert isinstance(value, (int, float, str, bool, type(None))), (
                    hazard, column, type(value),
                )


@pytest.mark.unit
class TestTheUntestableClaims:
    """``Claim.untestable`` removes a test, so it needs the tightest guards.

    It exists because snow shedding's load claim asks a question its
    fixture cannot pose: ``shedding_support_builder`` calls
    ``generate_mock_antecedent_snow`` unconditionally, outside the
    ``met is None`` branch, so the antecedent load is a day-of-year
    Gaussian times a correlated random field and no weather reaches it.
    Measured, the ``precipitation_mm=0.0`` regime carried the HIGHEST load
    of the three. 6df9b58 reported that claim as failing "in the PHYSICS,
    not the blend"; the physics was never asked.
    """

    def test_an_untestable_claim_names_the_unwired_input(self) -> None:
        """Not a free-text excuse: it has to name what is not wired."""
        for suite in P.SUITES:
            for claim in suite.claims:
                if not claim.untestable:
                    continue
                assert len(claim.untestable) > 60, (suite.hazard, claim.untestable)
                assert "_support" in claim.untestable or "mock" in claim.untestable, (
                    suite.hazard, claim.untestable,
                )

    def test_nothing_is_marked_untestable_any_more(self) -> None:
        """Snow shedding's load claim stood here until the load was wired.

        ``shedding_support_builder`` now derives the antecedent sleeve from
        the Snow hazard - SWE times a collection efficiency, run forward
        with degree-day ablation - so a weather scenario reaches it and the
        claim can be posed. The mechanism stays, because the next unwired
        input will need it; an entry appearing here means a claim has
        become unanswerable again rather than merely failing.
        """
        marked = [
            (s.hazard, c.stronger, c.weaker)
            for s in P.SUITES for c in s.claims if c.untestable
        ]
        assert marked == [], marked

    def test_marking_a_claim_untestable_cannot_promote_a_hazard(
        self, tmp_path,
    ) -> None:
        """THE GUARD THAT MAKES THE MECHANISM SAFE.

        Every other claim passing, one claim not testable: the hazard must
        be held at T0 and told why. If this could reach T1, declaring a
        claim untestable would be the cheapest way to buy a tier in the
        whole module.
        """
        from hazard_platform.validation.tiers import (
            Evidence,
            LabelKind,
            Tier,
            compute_tier,
        )

        target = tmp_path / "probe_validation"
        target.mkdir()
        pd.DataFrame([
            {"quantity": "physical", "agrees": True, "observed_ratio": 9.0,
             "because": "a passing ordering"},
            {"quantity": "index", "agrees": True, "observed_ratio": 4.0,
             "because": "a passing ordering"},
            {"quantity": "not-testable", "agrees": False,
             "observed_ratio": 0.78,
             "because": "NOT TESTABLE - some_input_support is mocked"},
        ]).to_csv(target / "conformance.csv", index=False)
        result = compute_tier(
            Evidence("probe", "probe_validation/conformance.csv",
                     LabelKind.STANDARD, kind="conformance"),
            root=tmp_path,
        )
        assert result.tier is Tier.T0_UNVALIDATED
        assert "NOT TESTABLE AS WIRED" in result.reason
        assert "some_input_support" in result.reason

    def test_the_antecedent_load_is_driven_by_the_snow_hazard(self) -> None:
        """The inverse of the test that used to stand here.

        It asserted the mock call was UNCONDITIONAL - the code fact behind
        the untestable claim - and fired the moment the load was wired,
        with the message to clear the flag. Now it guards the wiring: if
        the derived path is removed, the load silently becomes a
        day-of-year Gaussian again and every load claim stops meaning
        anything, which is how this hazard spent two commits being
        reported as a physics failure.
        """
        source = (
            Path(P.__file__).resolve().parents[1]
            / "src" / "hazard_platform" / "features" / "snow_shedding_support"
            / "shedding_support_builder.py"
        ).read_text()
        assert "_antecedent_snow_from_hazard(wet_snow_hazard" in source
        # The mock remains as the fallback, but only inside the else.
        line = next(
            ln for ln in source.splitlines()
            if "generate_mock_antecedent_snow(" in ln and "def " not in ln
            and "tables[" not in ln
        )
        indent = len(line) - len(line.lstrip())
        assert indent > 8, (
            "the mock antecedent-snow call is unconditional again; the "
            "antecedent load is no longer driven by the met frame"
        )


@pytest.mark.unit
class TestTheClaimStatistic:
    """``Claim.statistic`` picks mean or p95, and could be used to fit.

    It exists because a release is an EVENT. Snow shedding's two loading
    regimes accumulate identically and then diverge: the thawing one spikes
    and is bare afterwards, the never-thawing one holds a capped sleeve at a
    moderate probability for four months. Measured on the same model and
    the same regimes, mean gives 0.602 and inverts the claim while p95
    gives 1.138 and max 1.443 - so the statistic decides the verdict, which
    is exactly why it needs fencing.
    """

    def test_the_default_is_the_mean(self) -> None:
        """A quantile must be opted into, never inherited."""
        import inspect

        assert inspect.signature(P.Claim).parameters["statistic"].default == "mean"

    def test_only_known_statistics_are_used(self) -> None:
        for suite in P.SUITES:
            for claim in suite.claims:
                assert claim.statistic in {"mean", "p95"}, (
                    suite.hazard, claim.statistic,
                )

    def test_a_non_default_statistic_must_justify_itself(self) -> None:
        """And specifically as an EVENT, which is the only reason that
        licenses a quantile over an average here."""
        for suite in P.SUITES:
            for claim in suite.claims:
                if claim.statistic == "mean":
                    continue
                assert "event" in claim.because.lower(), (
                    suite.hazard, claim.stronger, claim.because,
                )

    def test_the_non_default_list_is_pinned(self) -> None:
        """One claim, in one hazard. Growth here is the signature of
        picking whichever statistic passes."""
        picked = [
            (s.hazard, c.stronger, c.weaker, c.statistic)
            for s in P.SUITES for c in s.claims if c.statistic != "mean"
        ]
        assert picked == [
            ("snow_shedding", "load_then_thaw", "load_stays_cold", "p95"),
        ], picked

    def test_p95_was_chosen_over_max_deliberately(self) -> None:
        """``max`` is a single day and gave the FLATTERING 1.443.

        Nothing uses it, and this records why: a one-sample statistic is
        not robust, and where two defensible choices both pass, taking the
        less flattering one is the right way to resolve it.
        """
        assert all(
            c.statistic != "max"
            for s in P.SUITES for c in s.claims
        )
