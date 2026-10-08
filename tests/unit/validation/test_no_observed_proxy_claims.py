"""The "no observed proxy exists" claims, checked rather than asserted.

Seven hazards carry ``validation="no-observed-proxy"``, and the justification
is an enumeration: NOAA Storm Events has no code for conductor galloping, line
slap, snow shedding, aeolian fatigue, thermal sag or soil shrink-swell cycling.
That enumeration is a fact about an external dataset, written into prose, and
prose does not re-check itself. If NOAA adds an event type the claim should be
revisited, and nothing would otherwise say so.

These tests read the Storm Events archive from the validation cache when it is
present and skip when it is not, so they never reach the network.

The sharpest check here is not the keyword scan - it is
``test_every_targeted_event_type_exists``. A typo in a ``Target``'s
``event_types`` yields **zero events with no error**: the label column comes
back all-False, the target prints "no events in the sample; not scored", and a
hazard silently drops out of the validation round while the dashboard goes on
describing it as scored.
"""

from __future__ import annotations

import glob
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "examples"))

CACHE_GLOB = str(
    ROOT / "examples" / "demo_outputs" / "cache" / "validation"
    / "storm_events_*.csv.gz"
)

#: Measured across the cached 2010-2020 archive. Pinned so a change in the
#: dataset surfaces as a failing test rather than as prose that has quietly
#: gone stale - the shipped notes said 51 until this was actually counted.
EXPECTED_EVENT_TYPES = 54

#: The mechanisms the seven no-proxy hazards model. If a Storm Events type
#: ever matches one of these, that hazard has a candidate label.
CONDUCTOR_MECHANISMS = (
    "galloping", "gallop",
    "slap", "clash", "conductor",
    "shed", "sloughing", "unloading",
    "aeolian", "vibration", "fatigue",
    "sag", "clearance",
    "shrink", "swell", "heave", "subsidence",
)


def _event_types() -> set[str]:
    """Distinct ``EVENT_TYPE`` across the cached archive."""
    import pandas as pd

    files = sorted(glob.glob(CACHE_GLOB))
    if not files:
        pytest.skip("no cached Storm Events archive; run the validation first")
    types: set[str] = set()
    for path in files:
        frame = pd.read_csv(path, usecols=["EVENT_TYPE"], low_memory=False)
        types |= set(frame["EVENT_TYPE"].dropna().unique())
    return types


@pytest.mark.unit
class TestTheEnumerationIsReal:
    def test_the_documented_count_matches_the_archive(self) -> None:
        types = _event_types()
        assert len(types) == EXPECTED_EVENT_TYPES, (
            f"Storm Events now has {len(types)} event types, not "
            f"{EXPECTED_EVENT_TYPES}. The no-observed-proxy notes in "
            "examples/generate_all_hazards.py quote this count and the new "
            "types need checking against the seven blocked hazards."
        )

    def test_no_event_type_records_a_conductor_mechanism(self) -> None:
        """The substantive claim. A match means a blocked hazard just became
        scoreable, which is a reason to score it rather than to loosen this."""
        types = _event_types()
        hits = {
            event: mechanism
            for event in types
            for mechanism in CONDUCTOR_MECHANISMS
            if mechanism in event.lower()
        }
        assert not hits, (
            f"Storm Events types now match conductor mechanisms: {hits}. "
            "Re-examine the no-observed-proxy status of the matching hazards."
        )

    def test_the_archive_does_carry_the_types_that_ARE_used(self) -> None:
        """A sanity check on the reader itself: a parse that returned nothing
        would make every claim above pass vacuously."""
        types = _event_types()
        assert {"High Wind", "Flood", "Heavy Snow", "Excessive Heat"} <= types


@pytest.mark.unit
class TestTheTargetedTypesAreSpelledRight:
    """A typo'd event type yields zero events and no error."""

    def test_every_targeted_event_type_exists(self) -> None:
        from validate_hazards_storm_events import TARGETS

        types = _event_types()
        wrong = {
            target.tag: [e for e in target.event_types if e not in types]
            for target in TARGETS
        }
        wrong = {k: v for k, v in wrong.items() if v}
        assert not wrong, (
            f"these targeted event types are not in Storm Events: {wrong}. "
            "A type that does not exist contributes no events and no error, "
            "so the target scores on a smaller label or drops out entirely."
        )

    def test_no_target_claims_a_hazard_that_is_marked_blocked(self) -> None:
        """The two lists must not contradict each other: a hazard cannot both
        be scored against Storm Events and have no proxy in it."""
        from generate_all_hazards import HAZARDS
        from validate_hazards_storm_events import TARGETS

        blocked = {
            spec.key for spec in HAZARDS
            if spec.validation == "no-observed-proxy"
        }
        scored = {target.key for target in TARGETS}
        assert not (blocked & scored), (
            f"{blocked & scored} is both scored and marked no-observed-proxy"
        )

    def test_frost_heave_is_blocked_despite_having_been_measured(self) -> None:
        """The one deliberate subtlety. Frost/Freeze WAS scored and returned
        AUC 0.362 - below chance - because the warning is in seasonal
        anti-phase with soil heave. So the hazard stays no-observed-proxy and
        the harness keeps it out of TARGETS. A future reader who finds
        Frost/Freeze in the archive and 'fixes' the omission would be
        reintroducing a known-bad label."""
        from generate_all_hazards import HAZARDS
        from validate_hazards_storm_events import TARGETS

        specs = {spec.key: spec for spec in HAZARDS}
        assert specs["frost_heave"].validation == "no-observed-proxy"
        assert "Frost/Freeze" in _event_types()
        assert "frost_heave" not in {t.key for t in TARGETS}
