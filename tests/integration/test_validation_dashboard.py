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
}

#: A claim of validation has to be backed by a measured artefact. Keyed by the
#: hazard key, valued by the file the validation script wrote.
EVIDENCE = {
    "drought": DEMO / "drought_validation" / "scores.csv",
    "ice": DEMO / "ice_validation" / "scores.csv",
    "corrosion": DEMO / "corrosion_validation" / "conformance.csv",
}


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
            if spec.validation == "unvalidated":
                continue
            evidence = EVIDENCE.get(spec.key)
            assert evidence is not None, (
                f"{spec.key} claims {spec.validation!r} but no evidence file is "
                f"registered for it"
            )
            if not evidence.exists():
                pytest.skip(f"{evidence.name} not generated in this checkout")

    def test_the_unvalidated_majority_is_not_quietly_shrinking(
        self, registry,
    ) -> None:
        """A tripwire, not a target.

        Thirteen of sixteen models are untested. If that number falls, it should
        fall because a validation was run and this test was updated
        deliberately - not because a status was edited to look better.
        """
        unvalidated = sum(
            1 for spec in registry.HAZARDS if spec.validation == "unvalidated"
        )
        assert unvalidated == 13, (
            f"{unvalidated} models are marked unvalidated, expected 13. If a "
            f"model was genuinely validated, update this count and say so."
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
            ("UNVALIDATED", "the untested majority"),
        ):
            assert probe in text, f"the page omits {why}"
