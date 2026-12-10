"""Guards on what the dashboards CLAIM about model validation.

The failure mode this exists for is specific and worse than a broken figure: a
dashboard that says a model is validated when it is not. Everything else on
these pages is regenerated from data, but the validation status is written by
hand in two places - ``HazardSpec.validation`` in the hazard registry and
``ROSTER`` in the validation dashboard - and hand-written claims drift.

So these tests enforce three things. The two lists agree with each other. Every
claim of validation is backed by an artefact that was actually measured. And the
honest caveats that make the numbers readable - that the indices are
domain-relative and uncalibrated - are present on the pages rather than only in
a commit message.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "examples"))

DEMO = REPO / "examples" / "demo_outputs"
VALID_STATUSES = {
    "validated", "validated-with-caveats", "conformance-only", "unvalidated",
    # A claim of ABSENCE, distinct from "not yet tested". Six models describe
    # conductor-mechanical or chronic-chemical processes that no public network
    # records, and one - frost heave - has a candidate proxy that measurement
    # showed to be anti-phase with it. Calling those "unvalidated" implies the
    # test exists and was skipped.
    "no-observed-proxy",
}

#: A claim of validation has to be backed by a measured artefact. Keyed by the
#: hazard key, valued by the file the validation script wrote.
EVIDENCE = {
    "drought": DEMO / "drought_validation" / "scores.csv",
    "ice": DEMO / "ice_validation" / "scores.csv",
    "corrosion": DEMO / "corrosion_validation" / "conformance.csv",
    "wind": DEMO / "storm_events_validation" / "scores.csv",
    "snow": DEMO / "storm_events_validation" / "scores.csv",
    "soil": DEMO / "storm_events_validation" / "scores.csv",
    "thermal": DEMO / "storm_events_validation" / "scores.csv",
    "salt_spray": DEMO / "salt_spray_nadp_validation" / "scores.csv",
    "flood": DEMO / "flood_streamflow_validation" / "scores.csv",
    "tropical_cyclone": DEMO / "tropical_cyclone_validation" / "scores.json",
}

#: Statuses that assert an absence and therefore cannot have a measured
#: artefact behind them. Kept explicit so it cannot be used as an escape hatch:
#: a model may only sit here if no observed target exists, and the note has to
#: say which target was considered and why it does not work.
STATUSES_WITHOUT_EVIDENCE = {"unvalidated", "no-observed-proxy"}


@pytest.fixture(scope="module")
def registry():
    import generate_all_hazards as mod

    return mod


@pytest.fixture(scope="module")
def dashboard():
    import render_validation_dashboard as mod

    return mod


@pytest.mark.integration
class TestStatusesAreWellFormed:
    def test_every_hazard_declares_a_known_status(self, registry) -> None:
        for spec in registry.HAZARDS:
            assert spec.validation in VALID_STATUSES, (
                f"{spec.key} declares an unknown status {spec.validation!r}"
            )

    def test_every_status_has_a_badge(self, registry) -> None:
        for spec in registry.HAZARDS:
            assert spec.validation in registry.VALIDATION_BADGES

    def test_every_hazard_carries_a_note(self, registry) -> None:
        """A bare status is not enough - "validated" against what, and how
        well, is the part a reader needs."""
        for spec in registry.HAZARDS:
            assert spec.validation_note.strip(), f"{spec.key} has no note"
            assert len(spec.validation_note) > 25, (
                f"{spec.key}'s note is too short to say anything useful"
            )


@pytest.mark.integration
class TestTheTwoHandWrittenListsAgree:
    def test_the_roster_covers_every_hazard(self, registry, dashboard) -> None:
        """The validation dashboard must not omit a model.

        An omitted hazard reads as "not applicable" rather than
        "unvalidated", which is the more flattering of the two.
        """
        roster = {label for label, _status, _note in dashboard.ROSTER}
        registry_labels = {spec.label for spec in registry.HAZARDS}
        missing = registry_labels - roster
        assert not missing, f"the validation dashboard omits {sorted(missing)}"

    def test_the_roster_invents_no_hazards(self, registry, dashboard) -> None:
        roster = {label for label, _s, _n in dashboard.ROSTER}
        registry_labels = {spec.label for spec in registry.HAZARDS}
        # The roster uses fuller names for the support models, so only flag
        # entries that share no word with any registered label.
        registry_words = {
            word.lower() for label in registry_labels for word in label.split()
        }
        for label in roster - registry_labels:
            assert any(word.lower() in registry_words for word in label.split()), (
                f"the roster lists {label!r}, which matches no hazard"
            )

    def test_no_hazard_is_called_validated_in_only_one_place(
        self, registry, dashboard,
    ) -> None:
        """The claim has to match wherever it is made."""
        roster = {label: status for label, status, _n in dashboard.ROSTER}
        for spec in registry.HAZARDS:
            if spec.label in roster:
                assert roster[spec.label] == spec.validation, (
                    f"{spec.label}: registry says {spec.validation!r}, the "
                    f"validation dashboard says {roster[spec.label]!r}"
                )


@pytest.mark.integration
class TestClaimsAreBacked:
    def test_a_claim_of_validation_has_a_measured_artefact(
        self, registry,
    ) -> None:
        """Nothing may claim to be validated on the strength of a docstring."""
        for spec in registry.HAZARDS:
            if spec.validation in STATUSES_WITHOUT_EVIDENCE:
                continue
            evidence = EVIDENCE.get(spec.key)
            assert evidence is not None, (
                f"{spec.key} claims {spec.validation!r} but no evidence file is "
                f"registered for it"
            )
            if not evidence.exists():
                pytest.skip(f"{evidence.name} not generated in this checkout")

    def test_the_status_composition_is_exactly_as_declared(
        self, registry,
    ) -> None:
        """A tripwire, not a target.

        This began as "thirteen of sixteen are untested" and is now the full
        composition, because a single count only catches drift in one direction.
        Any status change in any direction fails here and has to be made
        deliberately, with the measurement that justifies it.

        The 2026-09-30 round moved eight models: wind, wet snow, soil and
        thermal against NOAA Storm Events, salt spray against NADP wet chloride,
        flood against USGS high-flow exceedance, and six to no-observed-proxy
        once Storm Events' 51 event types were enumerated and found to carry no
        code for conductor-mechanical processes.
        """
        from collections import Counter

        got = Counter(spec.validation for spec in registry.HAZARDS)
        expected = {
            # thermal LEFT this bucket on 2026-10-21: scored against the two
            # baselines it had always declared and never been given - 0.906
            # against temperature_max_c's 0.979 on heat, 0.765 against
            # -temperature_min_c's 0.899 on cold. It had been the only
            # composite in that harness to appear to clear its bar, and it
            # appeared to because the bar was absent.
            # SALT SPRAY LEFT this bucket on 2026-12-10, and drought is now
            # the only composite in it. Fixing the upwind open-water
            # semantics - the source term's necessary factor had been the
            # WITHIN-CELL water fraction, zero on 73.3 % of real cells -
            # let the model be re-scored against TDep for the first time
            # since an upstream wind fix, and its total chloride flux is
            # 0.0279 of observed, 35.9x low, where it had been calibrated
            # to 1.00. The tier ladder reads that ratio now rather than the
            # artefact's existence, so the hazard is T0.
            "validated": 1,                 # drought
            # ice, wind, snow, soil, flood, tropical_cyclone - each beaten by
            # a trivial baseline or by one of their own inputs on at least one
            # headline metric, which is what the badge says. Tropical cyclone
            # joined them in the 2026-10 round: its composite scores Spearman
            # +0.237 against property damage while its own integrated wind
            # energy term scores +0.254.
            "validated-with-caveats": 8,
            "conformance-only": 1,          # corrosion
            "no-observed-proxy": 7,
        }
        assert dict(got) == expected, (
            f"status composition is {dict(got)}, expected {expected}. A change "
            f"here must be deliberate: name the measurement that moved it."
        )

    def test_every_no_proxy_note_names_what_was_considered(
        self, registry,
    ) -> None:
        """"No proxy exists" is a strong claim and must show its work.

        Without this, the status is a more comfortable place to park a model
        than "unvalidated" while saying less.
        """
        for spec in registry.HAZARDS:
            if spec.validation != "no-observed-proxy":
                continue
            note = spec.validation_note
            assert "No observed proxy exists" in note, spec.key
            assert len(note) > 90, (
                f"{spec.key}: the note must say which dataset was considered "
                f"and why it does not work, not merely that none does"
            )


@pytest.mark.integration
class TestThePagesCarryTheCaveats:
    PAGES = (
        DEMO / "validation_dashboard" / "index.html",
        DEMO / "all_hazards" / "index.html",
    )

    @pytest.mark.parametrize("page", PAGES, ids=lambda p: p.parent.name)
    def test_the_domain_relative_caveat_is_on_the_page(self, page) -> None:
        """The single most load-bearing caveat: an index value is a ranking
        within one run, not a measurement."""
        if not page.exists():
            pytest.skip(f"{page.parent.name} not generated in this checkout")
        text = page.read_text()
        assert "domain-relative" in text, (
            f"{page.parent.name}/index.html does not say the indices are "
            f"domain-relative"
        )

    @pytest.mark.parametrize("page", PAGES, ids=lambda p: p.parent.name)
    def test_the_page_says_nothing_is_calibrated(self, page) -> None:
        if not page.exists():
            pytest.skip(f"{page.parent.name} not generated in this checkout")
        assert "calibrated" in page.read_text()

    def test_the_validation_dashboard_reports_the_failures(self) -> None:
        """A validation page that omitted where the models fail would be
        advertising, not validation."""
        page = DEMO / "validation_dashboard" / "index.html"
        if not page.exists():
            pytest.skip("validation dashboard not generated")
        text = page.read_text()
        for probe, why in (
            ("0.551", "California, where drought has no skill"),
            ("0.934", "the baseline that beats the ice model"),
            ("BLOCKED", "the four models blocked by mock asset attributes"),
            # Replaced the old "UNVALIDATED" probe when the last untested model
            # was measured. The disclosure that matters now is the opposite
            # one: that seven models have no observed target in existence, which
            # must not be allowed to read as a clean bill of health.
            ("NO OBSERVED PROXY EXISTS", "the seven with no observed target"),
            ("0.748", "the flood model's pooled score, which a baseline beats"),
        ):
            assert probe in text, f"the page omits {why}"
