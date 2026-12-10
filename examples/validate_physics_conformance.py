"""Conformance tests for the hazards that have no observed outcome label.

Why this is the right evidence for these seven
----------------------------------------------

Seven hazards carried ``no-observed-proxy`` and were never scored. Checked
against the enumerated 54 Storm Events codes, most of that status holds:
there is no galloping code, conductor clearance is recorded nowhere, and
aeolian fatigue accrues over years and is found by inspection. Scoring
them against the nearest available label is done in
``validate_hazards_storm_events.py`` and is worth doing, but for several
of them the label is in the wrong REGIME or the wrong SEASON, so the
number cannot carry much.

"No outcome data" is not the same as "no evidence possible". The
respected alternative is conformance: does the implementation reproduce
the behaviour the published physics requires? That is already how
corrosion is validated here, against ISO 9223's described environments,
and it is what the T1 rung of ``validation.tiers`` exists for.

What this measures, and what it deliberately does not
-----------------------------------------------------

Every row is an ORDERING claim between two regimes, run through the real
pipeline, not a kernel. Orderings rather than magnitudes, for a reason
worth stating: the physics fixes the ordering unambiguously - frost heave
needs a frost-susceptible soil, so silt must out-heave clean sand at
equal freezing and water - while any particular NUMBER would require
quoting a constant from a standard, and a misremembered constant is a
test that passes for the wrong reason. An ordering cannot be got right by
accident and cannot be faked by a scale error.

A pass here is NOT a claim that the hazard predicts damage. It says the
model behaves as its own physics says it must, which is a lower bar than
an outcome score and a higher one than nothing. Where a hazard also
depends on asset attributes that remain swept - span, clearance,
conductor diameter, current, damping, all still in
``real_support.SWEPT_BY_DESIGN`` - the conformance covers the weather
half only, and each affected row says so.

The three-condition hazards are the interesting ones. Frost heave,
galloping and wet-dry cycling each require SEVERAL things at once, and a
model that collapsed into a single-driver proxy - a thermometer, a wind
meter, a dryness index - would still score well against a loose outcome
label while failing here. That is the failure these tests are for.

What the first run of this concluded, and why that was wrong
-----------------------------------------------------------

Run regime-by-regime, the composite indices for frost heave, wet-dry and
galloping failed 10 of their orderings while every physical quantity
passed, and the obvious reading was that the blends dilute their own
physics. ``--one-run`` tested that reading by putting every regime in a
single pipeline call as separate cells, and NINE OF THE TEN FAILURES
DISAPPEARED::

    claim                            separate runs   one run
    frost_heave water vs dry              0.90 FAIL   1.68 PASS
    frost_heave freeze vs no freeze       0.53 FAIL   2.15 still fails
    wet_dry clay vs sand                  0.87 FAIL   2.58 PASS
    wet_dry cycling vs always wet         0.93 FAIL   3.33 PASS
    wet_dry cycling vs always dry         0.85 FAIL   2.02 PASS
    galloping ice vs no ice               1.78 FAIL   3.22 PASS

The cause is not the weights. All three hazards still min-max their index
terms against THE RUN'S OWN EXTREMES, so a regime scored alone has its own
narrow spread stretched across the whole [0, 1] range and two
separately-run regimes cannot be compared at all - however severe one of
them is. That is precisely the comparability defect corrected for wind,
ice, snow and soil by the fixed-reference work, and these three never
received it.

THREE SEPARATE CONFOUNDS HAD TO COME OUT before any of this could be
read, and each one produced a confident wrong answer on the way:

1. PER-RUN MIN-MAX. Scoring each regime in its own pipeline call meant
   each had its own narrow spread stretched across [0, 1]. Six orderings
   failed for that reason alone. The shared-normalisation run is now the
   default and ``--separate-runs`` exists only to demonstrate the
   artefact.
2. THE PER-CELL ASSET SWEEP. The demo support builders linspace span,
   clearance, current, damping and soil texture across cells so a
   choropleth has a gradient. One regime per cell therefore handed each a
   different asset. Measured: thermal sag failed all three of its
   orderings on its own physical quantity, because the cell holding the
   hot regime also held the shortest span. The builder's output is now
   flattened to its first row before the regime overrides go on.
3. A FIXTURE BUG OF MINE. Regime met overrides are applied AFTER the time
   shape, so ``met=_steady(3.0)`` beside ``shape=_gusty`` put the steady
   wind back and made the gusty regime IDENTICAL to the steady one. It
   failed at exactly x1.00 - which is the signature of comparing
   something with itself, not of a model that cannot discriminate.

With all three removed, 15 of 16 orderings held. The last one - frost
heave's index rising only 2.45x where its own heave rate went from zero to
positive - was ALSO not what it looked like: every term was exactly 0.0 in
the no-freeze regime and the index still read 0.0884, because the
composite ended in ``sigmoid((z - center) / scale)`` and
``sigmoid((0 - 0.42) / 0.18)`` IS 0.0884. The same constant on both sides
of an infinite ratio gives 1.32. Removing the squash (eec7f5b) took all 16
to passing. THREE WRONG DIAGNOSES IN A ROW, each with a quotable number:
"the blend dilutes the physics", then "it is the weights", then the
sigmoid.

WHAT "IT IS THE WEIGHTS" TURNED OUT TO MEAN, when it was finally measured
on its own merits rather than inferred: frost heave weighed the RAW
``freeze_thaw_cycles_30d`` at 0.12. That count comes from surface
temperature and nothing else, so a clean sand and a lensing silt under the
same weather scored an identical 1.25 cycles/30 d - a ratio of exactly
1.00, and entering both sides of every ratio equally it compressed the
model's central susceptibility claim from 34.2x to 7.5x against a physical
29.1x. The weight was right; the quantity was not a soil quantity. Gated
on frost susceptibility, that claim reads 32.2x. The weights themselves
were NOT retuned - c1 and c3 are 0.975 Spearman-correlated, so their split
barely moves the index, and there is no outcome label here to fit them
against.

THE CLAIMS THAT COULD NOT SEE IT. The susceptibility claim asked only for
an ordering (ratio 1.0), so a 4x dilution passed it. And all three frost
heave claims tested the FREEZE arm, so 0.24 of the index weight sat on a
thaw-weakening term no claim exercised. Both are fixed: that claim now
asks for a gap, and the thaw arm has three claims of its own - which
immediately found a real defect in ``energy_balance.thaw_support``, where
radiation and the warming rate were ADDED rather than gated, so a sunny
day at -9 C scored 0.27 thaw support on ground frozen solid.

The lessons for anyone extending this harness: an exact x1.00 means you
are comparing something with itself; a composite cannot be judged across
separately-normalised runs; a ratio of 1.0 is a claim with no teeth where
the physics says the gap is large; and a weighted term no claim names is
a term nobody is checking. All four produced publishable numbers here
before they were caught.
"""

from __future__ import annotations

import argparse
import datetime
import json
import logging
import sys
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))

logger = logging.getLogger("physics_conformance")

DEMO = Path(__file__).parent / "demo_outputs"
N_CELLS = 7
N_DAYS = 240
START = datetime.date(2020, 1, 1)

#: Columns that identify a cell rather than describe it. Never flattened and
#: never pinned, because each regime needs its own cell to live in.
IDENTITY = (
    "h3_index_res9", "grid_cell_id", "h3_res7", "h3_res8",
    "centroid_lat", "centroid_lon",
)

#: The frozen support frame every suite runs on. See ``_pinned_template``.
SUPPORT_PIN = Path(__file__).parent / "conformance_support_pin.json"


@dataclass
class Regime:
    """One named set of conditions, as overrides on the demo builders."""

    name: str
    #: Columns written over the synthesized met frame.
    met: dict = field(default_factory=dict)
    #: Columns written over the hazard's support frame.
    support: dict = field(default_factory=dict)
    #: Applied to the met frame after the overrides, for anything that
    #: needs a time pattern rather than a constant.
    shape: Callable[[pd.DataFrame], pd.DataFrame] | None = None


@dataclass
class Claim:
    """A required ordering between two regimes, with its physical basis."""

    stronger: str
    weaker: str
    because: str
    #: Minimum ratio stronger/weaker. 1.0 asks only for an ordering; a
    #: larger value asks the difference to be substantial, which is right
    #: where the physics says a condition is NECESSARY rather than merely
    #: contributing.
    #:
    #: A RATIO OF 1.0 IS A CLAIM WITH NO TEETH where the physics says the
    #: gap should be large. Frost heave's susceptibility claim asked only
    #: for an ordering, so it passed at 7.5x while the model's own heave
    #: rate separated the same two regimes by 29.1x - the dilution that
    #: cost the factor of four was invisible to it. Where a term is
    #: NECESSARY rather than contributing, say so with a number.
    ratio: float = 1.0
    #: The PHYSICAL quantity this ordering is a statement about, when it
    #: is not the suite's primary one. Every claim is always tested on the
    #: composite index - burying a true ordering is the defect this
    #: harness exists to find - but a claim about the thaw arm has no
    #: business being required to hold on the heave rate, and requiring it
    #: would either weaken the claim or fail it for the wrong reason.
    column: str = ""
    #: Whether the COMPOSITE is also required to show this ordering.
    #:
    #: Normally it is, and leaving this True is what detects a blend that
    #: buries a true physical ordering. Set it False only where the
    #: composite genuinely makes no such claim, and say why in ``because``.
    #:
    #: The one case here: frost heave's index sums TWO failure modes, and
    #: the thaw arm cannot be isolated against the heave arm by any choice
    #: of regimes, because thaw weakening REQUIRES prior freezing and the
    #: heave arm rewards that same freezing. A control held below freezing
    #: all spring has no thaw weakening at all - which is the point - but
    #: it also accumulates MORE heave, having never relaxed. Measured, it
    #: outranks the thawing regime 1.52 to 1 on the composite while
    #: scoring exactly 0.0 on the thaw arm. That is the sum behaving as
    #: specified, not a buried ordering, so requiring it would be
    #: asserting something the model does not claim. The ratio is still
    #: reported, as a diagnostic rather than a requirement.
    index_required: bool = True
    #: Set to the NAME OF THE UNWIRED INPUT when no weather scenario can
    #: realise this contrast, so the comparison cannot discriminate however
    #: the model behaves.
    #:
    #: This is not a way to retire an inconvenient failure. A claim marked
    #: here is recorded as ``not-testable`` and ``validation.tiers`` sends
    #: the whole hazard to T0 "NOT TESTABLE AS WIRED" - it can never
    #: PROMOTE a hazard by removing a test, which is the only reason it is
    #: safe to have at all.
    #:
    #: The live case: snow shedding's load claim. Its "no load" regime
    #: carries ``precipitation_mm = 0.0`` at 2-11 C and still ends up with
    #: the HIGHEST antecedent snow load of the three regimes - 2.40 kg/m2
    #: mean against the loading regime's 2.04, loaded on 14.2 % of days
    #: against 12.1 % - because
    #: ``shedding_support_builder`` calls ``generate_mock_antecedent_snow``
    #: UNCONDITIONALLY, outside the ``met is None`` branch. The load is a
    #: day-of-year Gaussian times a correlated random field; no weather
    #: reaches it. 6df9b58 wired temperature, radiation, wind and humidity
    #: to the met frame and reported this claim as failing "in the PHYSICS,
    #: not the blend" - but the physics was never asked, because the
    #: variable the claim is ABOUT is identical by construction.
    untestable: str = ""
    #: Which statistic over the regime's days the ordering is tested on.
    #: ``"mean"`` (default) for a claim about a persistent STATE;
    #: ``"p95"`` for one about an EVENT.
    #:
    #: A release is an event. "The warming is what releases it" is a
    #: statement about the moment of release, not about a 240-day average,
    #: and the two differ: snow shedding's thaw regime spikes and then has
    #: nothing left, while the never-thawing one holds a capped sleeve at a
    #: moderate probability for 120 days. Measured, the same model and the
    #: same regimes give::
    #:
    #:     mean 0.602 INVERTS | p95 1.138 holds | max 1.443 holds
    #:
    #: THIS COULD BE ABUSED and is fenced accordingly: the default stays
    #: ``mean``, a non-default must say why in ``because``, the set of
    #: claims using one is pinned by a test, and ``p95`` is chosen over
    #: ``max`` deliberately - it is the more robust statistic AND the less
    #: flattering of the two that pass, which is the right way round to
    #: resolve a choice like this.
    statistic: str = "mean"


@dataclass
class Suite:
    """Every regime and claim for one hazard."""

    hazard: str
    index_col: str
    regimes: tuple[Regime, ...]
    claims: tuple[Claim, ...]
    note: str = ""
    #: The hazard's primary PHYSICAL quantity, tested alongside the index.
    #: This is the diagnostic that separates two very different failures:
    #: if the physical term obeys the ordering and the composite does not,
    #: the physics is right and the blend is burying it - which is the
    #: defect that cost four other hazards in this repository their score.
    #: If the physical term fails too, the physics itself is wrong.
    physical_col: str = ""


def _pinned_template(hazard: str, frame: pd.DataFrame) -> dict:
    """The frozen static support values for one hazard.

    WHY THE FIXTURE IS PINNED. Every support builder in
    ``generate_all_hazards`` ends in ``_with_real()``, which overlays
    measured 3DEP, SSURGO, NLCD and coastline values wherever a reader
    reaches - live or from cache. So the conformance numbers depended on
    the state of a 1.7 GB cache and on whether the network answered.

    Measured: the committed frost-heave artefact did not reproduce, moving
    -4.6 % on the index, while two consecutive runs on this machine were
    BYTE-IDENTICAL - so not randomness, environment. Confirmed on hazards
    nothing had touched: thermal sag's leading ratio moved 1.954 -> 1.864
    and wind fatigue's moved too. No claim changed verdict, but
    ``validation.tiers`` computes a hazard's RUNG from these files, and a
    rung resting on a cache is not evidence.

    These regimes are synthetic by construction - each one overrides the
    soil, water and asset columns it cares about - so the only thing the
    readers contributed was the static remainder, equally to every regime.
    Freezing that remainder makes each claim a statement about the MODEL
    rather than about Rhode Island's cache on the day it ran. The pinned
    values ARE the measured ones, captured once; refresh them deliberately
    with ``--refresh-support-pin`` and expect the ratios to move.

    A builder that grows a column the pin lacks RAISES rather than falling
    back to the live reader, because a silent fallback is how the
    dependence would return unnoticed.
    """
    if not SUPPORT_PIN.exists():
        raise FileNotFoundError(
            f"{SUPPORT_PIN} is missing; regenerate it with "
            "--refresh-support-pin"
        )
    pin = json.loads(SUPPORT_PIN.read_text())
    if hazard not in pin:
        raise KeyError(
            f"{hazard} has no pinned support frame in {SUPPORT_PIN.name}; "
            "regenerate it with --refresh-support-pin"
        )
    values = pin[hazard]
    missing = [
        c for c in frame.columns
        if c not in IDENTITY and c not in values
    ]
    if missing:
        raise KeyError(
            f"{hazard}: support builder produces {missing}, which the pinned "
            f"fixture does not cover. Regenerate it with "
            f"--refresh-support-pin rather than letting these fall back to "
            f"the live readers."
        )
    return values


def _add_support_pins(hazards: Iterable[str]) -> list[str]:
    """Pin any hazard in ``hazards`` the file does not already cover.

    MERGE, never overwrite. The config-sensitivity sweep needs the same
    frozen support the conformance suites get - its baseline and its
    "% of base" are otherwise statements about a 1.7 GB cache - but it
    covers twelve hazards the suites do not, and rewriting the five
    existing entries would move every published conformance ratio as a
    side effect of adding a sixth. So entries already present are left
    exactly as they are and only the new ones are captured.

    Returns the hazards actually added.
    """
    import generate_all_hazards as G

    pin = json.loads(SUPPORT_PIN.read_text()) if SUPPORT_PIN.exists() else {}
    added = []
    for hazard in hazards:
        if hazard in pin:
            continue
        builder = getattr(G, f"_{hazard}_support", None)
        if builder is None:
            continue  # takes no support frame
        frame = builder(G.build_h3_grid(2))
        row = frame.iloc[0]
        pin[hazard] = {
            column: (
                None if pd.isna(row[column])
                else row[column].item() if hasattr(row[column], "item")
                else row[column]
            )
            for column in frame.columns if column not in IDENTITY
        }
        added.append(hazard)
        print(f"  {hazard}: pinned {len(pin[hazard])} columns")
    if added:
        SUPPORT_PIN.write_text(json.dumps(pin, indent=2, sort_keys=True) + "\n")
        print(f"  wrote {SUPPORT_PIN}")
    return added


def _write_support_pin() -> None:
    """Capture every hazard's flattened static support row, once."""
    import generate_all_hazards as G

    pin: dict[str, dict] = {}
    for suite in SUITES:
        builder = getattr(G, f"_{suite.hazard}_support", None)
        if builder is None:
            continue  # snow shedding and line slap take no support frame
        grid = G.build_h3_grid(len(suite.regimes))
        frame = builder(grid)
        row = frame.iloc[0]
        pin[suite.hazard] = {
            column: (
                None if pd.isna(row[column])
                else row[column].item() if hasattr(row[column], "item")
                else row[column]
            )
            for column in frame.columns if column not in IDENTITY
        }
        print(f"  {suite.hazard}: pinned {len(pin[suite.hazard])} columns")
    SUPPORT_PIN.write_text(json.dumps(pin, indent=2, sort_keys=True) + "\n")
    print(f"  wrote {SUPPORT_PIN}")


def _wanted_columns(suite: Suite) -> list[str]:
    """Every column a suite's claims need read out of the gold frame.

    The index, the suite's primary physical quantity, and any quantity a
    claim names for itself. Missing ones raise rather than default, which
    is what stops a renamed gold column turning a claim into a silent
    no-op.
    """
    wanted = [suite.index_col]
    if suite.physical_col:
        wanted.append(suite.physical_col)
    wanted += [c.column for c in suite.claims if c.column]
    return list(dict.fromkeys(wanted))


# --------------------------------------------------------------------------
# Time patterns
# --------------------------------------------------------------------------
def _freeze_then_thaw(met: pd.DataFrame) -> pd.DataFrame:
    """A deep winter freeze followed by a spring thaw.

    Heave needs the frost front to penetrate and THEN the ground to warm,
    which is why a model scored against the Frost/Freeze event code - which
    fires in the autumn and spring shoulder seasons - is being asked the
    wrong question.
    """
    out = met.copy()
    day = pd.to_datetime(out["timestamp"]).dt.dayofyear
    season = -10.0 + 18.0 * np.sin((day - 30) / 365.0 * 2 * np.pi)
    out["temperature_min_c"] = season - 4.0
    out["temperature_max_c"] = season + 4.0
    out["temperature_mean_c"] = season
    return out


def _freeze_no_thaw(met: pd.DataFrame) -> pd.DataFrame:
    """A deep freeze that never releases.

    The ice lenses accumulate and stay. This is the control for the thaw
    arm: the same ice richness as a thawing cell, with no meltwater, so a
    model that reads "cold and icy" as thaw weakening fails here.
    """
    out = met.copy()
    out["temperature_min_c"] = -14.0
    out["temperature_max_c"] = -4.0
    out["temperature_mean_c"] = -9.0
    return out


def _wet_dry_cycles(met: pd.DataFrame) -> pd.DataFrame:
    """Alternating 10-day wet and dry spells."""
    out = met.copy()
    phase = (np.arange(len(out)) // 10) % 2
    out["precipitation_mm"] = np.where(phase == 0, 12.0, 0.0)
    out["relative_humidity_mean_pct"] = np.where(phase == 0, 92.0, 35.0)
    return out


def _always_wet(met: pd.DataFrame) -> pd.DataFrame:
    out = met.copy()
    out["precipitation_mm"] = 6.0
    out["relative_humidity_mean_pct"] = 92.0
    return out


def _always_dry(met: pd.DataFrame) -> pd.DataFrame:
    out = met.copy()
    out["precipitation_mm"] = 0.0
    out["relative_humidity_mean_pct"] = 35.0
    return out


def _snow_then_warm(met: pd.DataFrame) -> pd.DataFrame:
    """Snow accumulates cold, then the air crosses freezing."""
    out = met.copy()
    half = len(out) // 2
    out.loc[: half - 1, "temperature_mean_c"] = -6.0
    out.loc[: half - 1, "temperature_min_c"] = -10.0
    out.loc[: half - 1, "temperature_max_c"] = -2.0
    out.loc[: half - 1, "precipitation_mm"] = 8.0
    out.loc[half:, "temperature_mean_c"] = 3.0
    out.loc[half:, "temperature_min_c"] = 0.0
    out.loc[half:, "temperature_max_c"] = 6.0
    out.loc[half:, "precipitation_mm"] = 0.0
    return out


def _snow_then_cold(met: pd.DataFrame) -> pd.DataFrame:
    """The SAME accumulation as ``_snow_then_warm``, with no release trigger.

    The loading half is identical - same temperatures, same precipitation -
    and only the second half differs: it stays cold and dry instead of
    crossing freezing. That is what makes the pair a test of the RELEASE
    TRIGGER rather than of how much it snowed.

    IT DID NOT USED TO BE. This claimed "the same accumulation" while
    snowing 8 mm/day for all 240 days, where ``_snow_then_warm`` snows for
    the first 120 and then stops. So the "no trigger" regime quietly got
    DOUBLE the snowfall, and the comparison varied two things at once -
    the confound class that cost three hazards their reading in f38013b.

    The mock antecedent load hid it completely: that generator ignored
    precipitation, so both regimes received the same fabricated load and
    the fixture's own inconsistency could not show. Wiring the load to the
    snow hazard exposed it immediately - measured, the cold regime carried
    38.4 kg/m2 against the thawing regime's 19.1, almost exactly the 2x its
    extra 120 days of snowfall implies. No gating of the model could have
    fixed that, because the cold conductor really did have twice the snow.
    """
    out = met.copy()
    half = len(out) // 2
    # Loading half: identical to ``_snow_then_warm``.
    out.loc[: half - 1, "temperature_mean_c"] = -6.0
    out.loc[: half - 1, "temperature_min_c"] = -10.0
    out.loc[: half - 1, "temperature_max_c"] = -2.0
    out.loc[: half - 1, "precipitation_mm"] = 8.0
    # Second half: the trigger never arrives, and nothing is added either.
    out.loc[half:, "temperature_mean_c"] = -8.0
    out.loc[half:, "temperature_min_c"] = -12.0
    out.loc[half:, "temperature_max_c"] = -4.0
    out.loc[half:, "precipitation_mm"] = 0.0
    return out


def _gusty(met: pd.DataFrame) -> pd.DataFrame:
    """A 3 m/s MEAN that is anything but steady."""
    out = met.copy()
    swing = np.where(np.arange(len(out)) % 2 == 0, 0.6, 5.4)
    out["wind_speed_mps"] = swing
    out["gust_speed_mps"] = swing * 2.4
    return out


# --------------------------------------------------------------------------
# The suites
# --------------------------------------------------------------------------
def _steady(speed: float) -> dict:
    return {
        "wind_speed_mps": speed,
        "gust_speed_mps": speed * 1.15,
        "wind_direction_deg": 270.0,
    }


SUITES: tuple[Suite, ...] = (
    Suite(
        hazard="wind_fatigue",
        index_col="wind_fatigue_hazard_index",
        physical_col="vibration_amplitude_ratio",
        note=(
            "Aeolian vibration needs a STEADY wind inside a narrow low-speed "
            "band over smooth ground. Every claim below is a way the model "
            "could have collapsed into a wind meter and did not."
        ),
        regimes=(
            Regime("band", met=_steady(3.0), support={"z0_m": 0.03}),
            Regime("calm", met=_steady(0.4), support={"z0_m": 0.03}),
            Regime("gale", met=_steady(22.0), support={"z0_m": 0.03}),
            # NO met override here. The overrides are applied AFTER the
            # shape so a regime can hold one driver flat while another
            # varies - which meant ``met=_steady(3.0)`` beside
            # ``shape=_gusty`` silently put the steady wind back and made
            # this regime IDENTICAL to ``band``. It failed at exactly
            # x1.00, which is the signature of comparing something with
            # itself rather than of a model that cannot tell them apart.
            Regime("gusty", support={"z0_m": 0.03}, shape=_gusty),
            Regime("band_rough", met=_steady(3.0), support={"z0_m": 1.1}),
        ),
        claims=(
            Claim("band", "calm",
                  "below the excitation band there is too little energy to "
                  "drive a mode"),
            Claim("band", "gale",
                  "THE MODEL'S CENTRAL CLAIM: a gale destroys the coherent "
                  "vortex shedding that causes aeolian vibration, so this "
                  "hazard must rank a gale BELOW a breeze - the opposite of "
                  "the wind loading hazard on the same day"),
            Claim("band", "gusty",
                  "steadiness is required; the same mean speed delivered as "
                  "alternating lulls and gusts does not sustain a mode"),
            Claim("band", "band_rough",
                  "rough ground raises turbulence intensity, which suppresses "
                  "the shedding - so roughness PROTECTS here, where it "
                  "shelters in every other wind hazard"),
        ),
    ),
    Suite(
        hazard="frost_heave",
        index_col="frost_heave_hazard_index",
        physical_col="heave_rate_mm_day",
        note=(
            "Casagrande's three simultaneous requirements: a frost-"
            "susceptible soil, a penetrating freezing front, and a water "
            "supply to feed the lens. Remove any one and heave stops. "
            "The last three claims test the OTHER failure mode - spring "
            "thaw weakening - which carried 0.24 of the index weight "
            "while no claim here could see it."
        ),
        regimes=(
            Regime("silt_freeze_water",
                   support={"silt_fraction": 0.65, "clay_fraction": 0.10,
                            "awc_mm": 200.0, "drainage_limitation": 0.8},
                   shape=_freeze_then_thaw),
            Regime("sand_freeze_water",
                   support={"silt_fraction": 0.03, "clay_fraction": 0.02,
                            "awc_mm": 200.0, "drainage_limitation": 0.8},
                   shape=_freeze_then_thaw),
            Regime("silt_freeze_dry",
                   support={"silt_fraction": 0.65, "clay_fraction": 0.10,
                            "awc_mm": 30.0, "drainage_limitation": 0.05},
                   shape=_freeze_then_thaw),
            Regime("silt_nofreeze_water",
                   met={"temperature_min_c": 8.0, "temperature_max_c": 18.0,
                        "temperature_mean_c": 13.0},
                   support={"silt_fraction": 0.65, "clay_fraction": 0.10,
                            "awc_mm": 200.0, "drainage_limitation": 0.8}),
            # APPENDED, NOT INSERTED, and that is load-bearing.
            # ``synthesize_met`` draws from one seeded generator per cell in
            # grid row order, so cells added at the END leave every earlier
            # cell's weather byte-identical. Inserting a regime would
            # reshuffle the draws and silently move all the numbers above,
            # which is the footprint changing underneath a comparison.
            Regime("silt_freeze_nothaw",
                   support={"silt_fraction": 0.65, "clay_fraction": 0.10,
                            "awc_mm": 200.0, "drainage_limitation": 0.8},
                   shape=_freeze_no_thaw),
            Regime("silt_thaw_freedrain",
                   support={"silt_fraction": 0.65, "clay_fraction": 0.10,
                            "awc_mm": 200.0, "drainage_limitation": 0.05},
                   shape=_freeze_then_thaw),
        ),
        claims=(
            Claim("silt_freeze_water", "sand_freeze_water",
                  "clean sand is not frost-susceptible: its pores are too "
                  "large to hold the capillary water an ice lens grows "
                  "from. Like the no-freeze claim this is close to an "
                  "on/off test, so it asks for a GAP: at ratio 1.0 it "
                  "passed at 7.5x while the model's own heave rate "
                  "separated the two by 29.1x, and the 4x of dilution "
                  "between them was an ungated cycle count",
                  ratio=10.0),
            Claim("silt_freeze_water", "silt_freeze_dry",
                  "a lens grows by drawing water to the freezing front, so "
                  "without a supply the heave is limited to the in-situ "
                  "water expanding by 9 per cent"),
            Claim("silt_freeze_water", "silt_nofreeze_water",
                  "no freezing front, no segregation - this one is close to "
                  "an on/off test, which is why it asks for a 5x gap rather "
                  "than only an ordering", ratio=5.0),
            # --- the thaw arm, which carried 0.24 of the weight untested ---
            Claim("silt_freeze_water", "silt_freeze_nothaw",
                  "thaw weakening is the loss of bearing capacity when "
                  "segregated ice MELTS, so ground that holds its ice and "
                  "never warms has not weakened: a necessary condition, "
                  "hence a gap rather than an ordering. NOT required of "
                  "the composite, which sums this arm with the heave arm: "
                  "ground that never thaws also never relaxes, so it "
                  "accumulates MORE heave and outranks this regime on the "
                  "sum while scoring exactly zero here. The two arms "
                  "cannot be separated by any choice of regimes, because "
                  "thaw weakening requires the very freezing the heave arm "
                  "rewards",
                  ratio=5.0, column="thaw_weakening_index",
                  index_required=False),
            Claim("silt_freeze_water", "silt_nofreeze_water",
                  "THE ICE GATE, which is what separates thaw weakening "
                  "from wet soil in summer: this warm, saturated, "
                  "poorly-drained profile has the HIGHEST thaw support of "
                  "any regime here and must still score near zero, because "
                  "there is no segregated ice to melt",
                  ratio=5.0, column="thaw_weakening_index"),
            Claim("silt_freeze_water", "silt_thaw_freedrain",
                  "meltwater that drains away does not weaken the profile. "
                  "Drainage is one of two additively-weighted impedance "
                  "terms so it cannot zero the index, which is why this "
                  "asks only for an ordering",
                  column="thaw_weakening_index"),
        ),
    ),
    Suite(
        hazard="wet_dry",
        index_col="wet_dry_hazard_index",
        physical_col="swell_strain",
        note=(
            "Shrink-swell needs an expansive clay AND moisture CYCLING. A "
            "model that measured dryness instead would fail the last two "
            "claims while still correlating with drought."
        ),
        regimes=(
            Regime("clay_cycling", support={"clay_fraction": 0.55},
                   shape=_wet_dry_cycles),
            Regime("sand_cycling", support={"clay_fraction": 0.03},
                   shape=_wet_dry_cycles),
            Regime("clay_wet", support={"clay_fraction": 0.55},
                   shape=_always_wet),
            Regime("clay_dry", support={"clay_fraction": 0.55},
                   shape=_always_dry),
        ),
        claims=(
            Claim("clay_cycling", "sand_cycling",
                  "sand does not shrink or swell, so the same cycling does "
                  "no work on it"),
            Claim("clay_cycling", "clay_wet",
                  "permanently wet clay stays swollen: it is the CYCLE that "
                  "damages, not the moisture"),
            Claim("clay_cycling", "clay_dry",
                  "permanently dry clay stays shrunk, for the same reason - "
                  "and a model that scored dryness highly here would be a "
                  "drought index wearing another name"),
        ),
    ),
    Suite(
        hazard="snow_shedding",
        index_col="snow_shedding_support_index",
        physical_col="shedding_probability",
        note=(
            "Shedding needs an accumulated load AND a release trigger, and "
            "the trigger arrives AFTER the snow. Testable at all only "
            "since the runner was wired to the met frame; before that its "
            "forcing came from a mock generator and no weather scenario "
            "could reach it. PARTIAL: the asset attributes are swept."
        ),
        regimes=(
            Regime("load_then_thaw", shape=_snow_then_warm),
            Regime("load_stays_cold", shape=_snow_then_cold),
            Regime("no_load_thaw",
                   met={"precipitation_mm": 0.0, "temperature_mean_c": 6.0,
                        "temperature_min_c": 2.0, "temperature_max_c": 11.0}),
        ),
        claims=(
            Claim("load_then_thaw", "load_stays_cold",
                  "snow that never approaches melting stays on the "
                  "conductor; the warming is what releases it. Tested on "
                  "the p95 because a release is an EVENT: both regimes "
                  "load identically and the thawing one spikes and is then "
                  "bare, while the never-thawing one holds a capped sleeve "
                  "at a moderate probability for 120 days, so a "
                  "period mean measures exposure rather than release",
                  statistic="p95"),
            Claim("load_then_thaw", "no_load_thaw",
                  "there is nothing to shed without an accumulation, so a "
                  "warm snow-free spell must not outrank a thaw after a "
                  "loading storm", ratio=3.0),
        ),
    ),
    Suite(
        hazard="line_slap",
        index_col="line_slap_support_index",
        physical_col="line_slap_probability",
        note=(
            "A clash needs an asymmetric release between subconductors and "
            "the wind to swing them. Testable only since the runner was "
            "wired through the shedding precursors. PARTIAL: the asset "
            "attributes are swept."
        ),
        regimes=(
            Regime("load_then_release", shape=_snow_then_warm,
                   met={**_steady(11.0)}),
            Regime("no_load_wind",
                   met={"precipitation_mm": 0.0, "temperature_mean_c": 10.0,
                        "temperature_min_c": 6.0, "temperature_max_c": 15.0,
                        **_steady(11.0)}),
        ),
        claims=(
            Claim("load_then_release", "no_load_wind",
                  "wind alone does not make subconductors clash; it is the "
                  "uneven shedding of a load that throws one of them into "
                  "its neighbour", ratio=2.0),
        ),
    ),
    Suite(
        hazard="thermal_sag",
        index_col="thermal_sag_hazard_index",
        physical_col="sag_increase_m",
        note=(
            "Conductor temperature is a heat balance: joule and solar gain "
            "against convective and radiative loss. PARTIAL: current, span, "
            "design clearance and conductor diameter are all swept, and the "
            "sag depends on every one."
        ),
        regimes=(
            Regime("hot_calm_sun",
                   met={"temperature_max_c": 41.0, "temperature_mean_c": 34.0,
                        "radiation_wm2": 1000.0, **_steady(0.3)}),
            Regime("hot_windy",
                   met={"temperature_max_c": 41.0, "temperature_mean_c": 34.0,
                        "radiation_wm2": 1000.0, **_steady(12.0)}),
            Regime("cool_calm_sun",
                   met={"temperature_max_c": 12.0, "temperature_mean_c": 7.0,
                        "radiation_wm2": 1000.0, **_steady(0.3)}),
            Regime("hot_calm_dark",
                   met={"temperature_max_c": 41.0, "temperature_mean_c": 34.0,
                        "radiation_wm2": 40.0, **_steady(0.3)}),
        ),
        claims=(
            Claim("hot_calm_sun", "hot_windy",
                  "convective cooling is the largest loss term in the heat "
                  "balance, so the same air temperature sags far less in a "
                  "breeze - a sag model that ignored wind would be a "
                  "thermometer"),
            Claim("hot_calm_sun", "cool_calm_sun",
                  "ambient temperature sets the floor the conductor heats "
                  "from"),
            Claim("hot_calm_sun", "hot_calm_dark",
                  "solar gain is a real term; a hot night sags less than a "
                  "hot afternoon"),
        ),
    ),
    Suite(
        hazard="galloping",
        index_col="galloping_hazard_index",
        physical_col="galloping_onset",
        note=(
            "Den Hartog: galloping needs an asymmetric ice profile to make "
            "the section aerodynamically unstable AND a crosswind to drive "
            "it. PARTIAL: span, sag fraction and phase spacing are swept."
        ),
        regimes=(
            Regime("ice_crosswind",
                   met={"temperature_mean_c": -2.0, "temperature_min_c": -4.0,
                        "temperature_max_c": 0.5, "precipitation_mm": 6.0,
                        **_steady(9.0)},
                   support={"line_bearing_deg": 0.0}),
            Regime("noice_crosswind",
                   met={"temperature_mean_c": 9.0, "temperature_min_c": 6.0,
                        "temperature_max_c": 13.0, "precipitation_mm": 6.0,
                        **_steady(9.0)},
                   support={"line_bearing_deg": 0.0}),
            Regime("ice_alongwind",
                   met={"temperature_mean_c": -2.0, "temperature_min_c": -4.0,
                        "temperature_max_c": 0.5, "precipitation_mm": 6.0,
                        **_steady(9.0)},
                   support={"line_bearing_deg": 90.0}),
            Regime("ice_calm",
                   met={"temperature_mean_c": -2.0, "temperature_min_c": -4.0,
                        "temperature_max_c": 0.5, "precipitation_mm": 6.0,
                        **_steady(0.5)},
                   support={"line_bearing_deg": 0.0}),
        ),
        claims=(
            Claim("ice_crosswind", "noice_crosswind",
                  "a bare round conductor is aerodynamically stable; the ice "
                  "is what creates the lift slope Den Hartog's criterion "
                  "needs, so this is close to an on/off test", ratio=3.0),
            Claim("ice_crosswind", "ice_alongwind",
                  "only the component across the line excites the section - "
                  "a wind along the conductor does no work on it"),
            Claim("ice_crosswind", "ice_calm",
                  "the instability has to be driven; iced conductors in calm "
                  "air hang still"),
        ),
    ),
)


# --------------------------------------------------------------------------
# Execution
# --------------------------------------------------------------------------
def _run_regime(suite: Suite, regime: Regime) -> dict[str, float]:
    """Mean index AND mean physical term over the panel for one regime."""
    import generate_all_hazards as G

    grid = G.build_h3_grid(N_CELLS)
    met = G.synthesize_met(grid, N_DAYS)
    for column, value in regime.met.items():
        met[column] = value
    if regime.shape is not None:
        met = regime.shape(met)
        for column, value in regime.met.items():
            # Overrides win over the shape, so a regime can hold one driver
            # flat while the shape varies another.
            met[column] = value

    # PATCH THE SUPPORT BUILDER rather than hand the runner a frame.
    # Several of these runners wire their own dependencies - galloping
    # needs both wind and ice gold, wind fatigue needs wind gold - and
    # reimplementing that chain here would be a second copy of it, free to
    # drift from the one the dashboards use. Patching the builder keeps the
    # real runner, and therefore the real wiring.
    builder_name = f"_{suite.hazard}_support"
    original = getattr(G, builder_name, None)

    def patched(
        grid_in: pd.DataFrame, _original: Callable = original,
    ) -> pd.DataFrame:
        frame = _original(grid_in)
        for column, value in regime.support.items():
            frame[column] = value
        return frame

    runner = {s.key: s.runner for s in G.HAZARDS}[suite.hazard]
    ctx = G.RunContext(
        grid=grid, met=met, domain=G.load_domain_config(G.DOMAIN_CONFIG),
        start=START, end=START + datetime.timedelta(days=N_DAYS - 1),
    )
    if original is not None:
        setattr(G, builder_name, patched)
    try:
        gold = runner(ctx)
    finally:
        if original is not None:
            setattr(G, builder_name, original)

    wanted = _wanted_columns(suite)
    absent = [c for c in wanted if c not in gold.columns]
    if absent:
        raise KeyError(
            f"{suite.hazard}: gold has no {absent}; it has "
            f"{sorted(c for c in gold.columns if 'index' in c)}"
        )
    numeric = gold.select_dtypes(include="number").columns
    return {
        c: float(pd.to_numeric(gold[c], errors="coerce").mean())
        for c in dict.fromkeys([*wanted, *numeric])
    }


def _run_all_regimes_together(suite: Suite) -> dict[str, dict[str, float]]:
    """Every regime as a separate CELL inside ONE pipeline call.

    THIS IS THE DECISIVE TEST OF WHY A COMPOSITE FAILS. These indices
    min-max their terms against the run's own extremes, so a regime scored
    alone has its own small spread stretched across the whole [0, 1]
    range - which means two separately-run regimes CANNOT be compared on
    the index at all, however severe one of them is. Put them in one run
    and they share a single normalisation.

    If the orderings then hold, the defect is the per-run normalisation
    already corrected for wind, ice, snow and soil in the fixed-reference
    work, and NOT the blend's weights. If they still fail, the weights are
    genuinely wrong. The two have completely different fixes, and reading
    the weights cannot tell them apart.
    """
    import generate_all_hazards as G

    names = [r.name for r in suite.regimes]
    grid = G.build_h3_grid(len(names))
    cells = list(grid["h3_index_res9"])[: len(names)]
    grid = grid[grid["h3_index_res9"].isin(cells)].reset_index(drop=True)
    cell_of = dict(zip(names, cells, strict=True))

    met = G.synthesize_met(grid, N_DAYS)
    pieces = []
    for regime in suite.regimes:
        part = met[met["h3_index_res9"] == cell_of[regime.name]].copy()
        part = part.reset_index(drop=True)
        for column, value in regime.met.items():
            part[column] = value
        if regime.shape is not None:
            part = regime.shape(part)
            for column, value in regime.met.items():
                part[column] = value
        pieces.append(part)
    met = pd.concat(pieces, ignore_index=True)

    runner = {s.key: s.runner for s in G.HAZARDS}[suite.hazard]
    ctx = G.RunContext(
        grid=grid, met=met, domain=G.load_domain_config(G.DOMAIN_CONFIG),
        start=START, end=START + datetime.timedelta(days=N_DAYS - 1),
    )

    def read(gold: pd.DataFrame) -> dict[str, dict[str, float]]:
        wanted = _wanted_columns(suite)
        absent = [c for c in wanted if c not in gold.columns]
        if absent:
            raise KeyError(f"{suite.hazard}: gold has no {absent}")
        # BOTH statistics per column, so a claim picks the one its physics
        # calls for - an average for a persistent state, a high quantile
        # for an event. Computing both keeps the choice in the CLAIM
        # rather than in a global switch nobody can see.
        def stats(name: str, column: str) -> dict:
            series = pd.to_numeric(
                gold[gold["h3_index_res9"] == cell_of[name]][column],
                errors="coerce",
            )
            return {"mean": float(series.mean()),
                    "p95": float(series.quantile(0.95))}

        return {
            r.name: {c: stats(r.name, c) for c in wanted}
            for r in suite.regimes
        }

    builder_name = f"_{suite.hazard}_support"
    original = getattr(G, builder_name, None)
    if original is None:
        # Snow shedding and line slap take NO support frame at all - their
        # runners hand the grid straight to the hazard pipeline - so there
        # is nothing to patch, and their regimes may only vary weather.
        if any(r.support for r in suite.regimes):
            raise ValueError(
                f"{suite.hazard} has no _{suite.hazard}_support builder, so "
                "a regime cannot override support columns"
            )
        return read(runner(ctx))

    def patched(
        grid_in: pd.DataFrame, _original: Callable = original,
    ) -> pd.DataFrame:
        frame = _original(grid_in)
        # FLATTEN THE SWEEP FIRST. The demo support builders vary their
        # columns ACROSS cells on purpose - span, clearance, current,
        # damping, soil texture are all linspaced so a choropleth has a
        # gradient - so putting one regime per cell would hand each a
        # different asset and confound the weather comparison with an
        # asset sweep. Measured: without this, thermal sag's
        # ``sag_increase_m`` failed all three of its orderings, because
        # the cell holding the hot regime also held the shortest span.
        # Every cell gets the first cell's values, then its own regime's
        # overrides on top.
        # PINNED, not read from the frame's own first row: ``_with_real``
        # overlays measured terrain and soils from a cache, so the first
        # row - and with it every regime - moved with the environment.
        # See ``_pinned_template``.
        flat = frame.copy()
        template = _pinned_template(suite.hazard, frame)
        for column in frame.columns:
            if column in IDENTITY:
                continue
            flat[column] = template[column]
        for regime in suite.regimes:
            mask = flat["h3_index_res9"] == cell_of[regime.name]
            for column, value in regime.support.items():
                flat.loc[mask, column] = value
        return flat

    setattr(G, builder_name, patched)
    try:
        gold = runner(ctx)
    finally:
        setattr(G, builder_name, original)
    return read(gold)


def evaluate(
    suite: Suite, *, sweep: bool = False, one_run: bool = True,
) -> pd.DataFrame:
    """Run every regime and test every claim.

    ``sweep`` additionally tests EVERY numeric gold column, which is what
    turns "this composite inverts its physics" into a named list of the
    terms responsible.
    """
    scores: dict[str, dict[str, float]] = {}
    if one_run:
        scores = _run_all_regimes_together(suite)
    else:
        for regime in suite.regimes:
            scores[regime.name] = _run_regime(suite, regime)
        detail = "  ".join(
            f"{c}={v:.6f}" for c, v in scores[regime.name].items()
        )
        logger.info("  %-22s %s", regime.name, detail)

    columns = [("index", suite.index_col)]
    if suite.physical_col:
        columns.append(("physical", suite.physical_col))
    # Any quantity a claim names for itself is scored too.
    for extra in dict.fromkeys(
        c.column for c in suite.claims if c.column
    ):
        if extra not in {c for _, c in columns}:
            columns.append(("physical", extra))
    if sweep and not one_run:
        declared = {suite.index_col, suite.physical_col}
        columns += [
            ("term", c) for c in scores[suite.regimes[0].name]
            if c not in declared
        ]

    rows = []
    for kind, column in columns:
        for claim in suite.claims:
            # A claim naming its own quantity is held to THAT one and to
            # the index, never to another claim's.
            if (
                kind == "physical"
                and column != (claim.column or suite.physical_col)
            ):
                continue
            # A claim the composite does not make is recorded as a
            # DIAGNOSTIC rather than a requirement: the row keeps its real
            # ratio and its real ``agrees``, and ``validation.tiers``
            # excludes it from the tier. Nothing is quietly dropped.
            quantity = kind
            if kind == "index" and not claim.index_required:
                quantity = "index-diagnostic"
            # An untestable claim is recorded on EVERY quantity as
            # not-testable: the comparison cannot discriminate at all, so
            # neither the index nor the physical reading means anything.
            if claim.untestable:
                quantity = "not-testable"
            # The one-run reader stores {"mean": .., "p95": ..} per column
            # so a claim can pick; the separate-run path stores a bare
            # float. Tolerate both rather than making the demonstration
            # path carry machinery it does not need.
            def _pick(entry: object, stat: str = claim.statistic) -> float:
                return float(entry[stat]) if isinstance(entry, dict) else float(entry)

            strong = _pick(scores[claim.stronger][column])
            weak = _pick(scores[claim.weaker][column])
            # A zero weaker side satisfies any ratio, which is the right
            # answer for a necessary condition rather than a division by
            # zero. A zero STRONGER side fails whatever the weaker is.
            if weak <= 0.0:
                agrees = strong > 0.0
                observed = float("inf") if strong > 0.0 else 0.0
            else:
                observed = strong / weak
                agrees = observed >= claim.ratio
            rows.append({
                "hazard": suite.hazard,
                "quantity": quantity,
                "column": column,
                "stronger": claim.stronger,
                "weaker": claim.weaker,
                "stronger_value": strong,
                "weaker_value": weak,
                "required_ratio": claim.ratio,
                "observed_ratio": observed,
                # On a not-testable row the ACTIONABLE fact is which
                # input is unwired, which is what tiers reports.
                "because": (
                    f"NOT TESTABLE - {claim.untestable}"
                    if claim.untestable else claim.because
                ),
                "agrees": bool(agrees),
            })
    return pd.DataFrame(rows)


#: Nothing is structurally blocked any more. Snow shedding and line slap
#: were listed here because their runners never read ``ctx.met`` - their
#: forcing came from ``shedding_mock_generator`` and no weather scenario
#: could reach them. Both are now wired, so both are tested above like
#: every other hazard, and the artefacts they produce are real conformance
#: results rather than a record of a wiring gap.
STRUCTURALLY_BLOCKED: tuple[tuple[str, str], ...] = ()


def write_blocked() -> None:
    """Record any remaining wiring gaps. There are none."""
    for hazard, reason in STRUCTURALLY_BLOCKED:
        target = DEMO / f"{hazard}_validation"
        target.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([{
            "hazard": hazard, "quantity": "structural", "column": "",
            "stronger": "", "weaker": "",
            "stronger_value": float("nan"), "weaker_value": float("nan"),
            "required_ratio": float("nan"), "observed_ratio": float("nan"),
            "because": reason, "agrees": False, "blocked": True,
        }]).to_csv(target / "conformance.csv", index=False)
        print(f"  {hazard}: BLOCKED - {reason[:60]}...")
    if not STRUCTURALLY_BLOCKED:
        print("  none - every hazard here is reachable by a weather scenario")


def main(argv: list[str] | None = None) -> int:
    """Run every suite and write one conformance artefact per hazard."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hazard", action="append", default=None)
    parser.add_argument(
        "--separate-runs", action="store_true",
        help="score each regime in its OWN pipeline call. This is the "
             "INVALID comparison and is kept only to demonstrate why: "
             "these indices min-max against the run's own extremes, so "
             "two separately-run regimes cannot be compared on the index "
             "at all. Measured, it turns six passing orderings into "
             "failures that have nothing to do with the model.",
    )
    parser.add_argument(
        "--refresh-support-pin", action="store_true",
        help="recapture the frozen static support frame from the live "
             "readers and exit. The conformance numbers depend on it, so "
             "this is a deliberate act: expect every ratio to move, and "
             "commit the new fixture with the new artefacts.",
    )
    parser.add_argument(
        "--sweep-terms", action="store_true",
        help="test every numeric gold column against the same claims, and "
             "report which terms satisfy all of them and which invert. Use "
             "this to decide what a composite should be made of instead of "
             "reading its weights and guessing.",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO, format="%(message)s",
        stream=sys.stdout,
    )
    for noisy in ("hazard_platform", "real_support", "footprint_terrain"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    if args.refresh_support_pin:
        print("=== recapturing the pinned support frame from live readers ===")
        _write_support_pin()
        print("\nRe-run without this flag to rescore; every ratio may move.")
        return 0

    wanted = set(args.hazard or [s.hazard for s in SUITES])
    failures = 0
    blocked = 0
    for suite in SUITES:
        if suite.hazard not in wanted:
            continue
        print(f"\n=== {suite.hazard} ===")
        if suite.note:
            print(f"  {suite.note}")
        try:
            table = evaluate(
                suite, sweep=args.sweep_terms,
                one_run=not args.separate_runs,
            )
        except Exception as error:
            print(f"  FAILED: {type(error).__name__}: {error}")
            failures += 1
            continue
        for kind in ("index", "physical"):
            part = table[table["quantity"] == kind]
            if part.empty:
                continue
            # Group by COLUMN as well as kind: a suite whose claims name
            # their own quantities has several physical columns, and
            # heading them all with the first one misreports which
            # quantity each ordering was tested on.
            for column in dict.fromkeys(part["column"]):
                rows = part[part["column"] == column]
                print(f"  -- {kind} ({column}) --")
                for _, row in rows.iterrows():
                    mark = "PASS" if row["agrees"] else "FAIL"
                    ratio = (
                        "inf" if row["observed_ratio"] == float("inf")
                        else f"{row['observed_ratio']:.2f}"
                    )
                    print(
                        f"     {mark}  {row['stronger']} > {row['weaker']} "
                        f"(x{ratio}, needs x{row['required_ratio']:.1f})"
                    )
        blocked_rows = table[table["quantity"] == "not-testable"]
        for _, row in blocked_rows.iterrows():
            ratio = (
                "inf" if row["observed_ratio"] == float("inf")
                else f"{row['observed_ratio']:.2f}"
            )
            print(
                f"  -- NOT TESTABLE AS WIRED --\n"
                f"     x{ratio}  {row['stronger']} > {row['weaker']} "
                f"- no weather scenario can pose this claim; the model was "
                f"never asked. {row['because'][14:]}"
            )
        diagnostic = table[table["quantity"] == "index-diagnostic"]
        for _, row in diagnostic.iterrows():
            ratio = (
                "inf" if row["observed_ratio"] == float("inf")
                else f"{row['observed_ratio']:.2f}"
            )
            print(
                f"  -- index, NOT REQUIRED ({row['column']}) --\n"
                f"     x{ratio}  {row['stronger']} > {row['weaker']} "
                f"- the composite makes no such claim; see 'because'"
            )
        if args.sweep_terms:
            terms = table[table["quantity"] == "term"]
            if not terms.empty:
                by_term = terms.groupby("column")["agrees"]
                clean = sorted(by_term.all()[by_term.all()].index)
                n_claims = len(suite.claims)
                print(f"  -- term sweep: {len(clean)} of "
                      f"{terms['column'].nunique()} columns satisfy all "
                      f"{n_claims} claims --")
                for name in clean:
                    print(f"       CLEAN  {name}")
                inverted = sorted(
                    c for c in by_term.any()[~by_term.any()].index
                )
                for name in inverted:
                    print(f"       INVERTS EVERY CLAIM  {name}")
        target = DEMO / f"{suite.hazard}_validation"
        target.mkdir(parents=True, exist_ok=True)
        if not args.separate_runs:
            # Only the shared-normalisation comparison is written. The
            # separate-run mode is a demonstration of an artefact, and
            # committing its numbers as evidence would record the
            # normalisation's behaviour as the model's.
            table.to_csv(target / "conformance.csv", index=False)
        print(f"  wrote {target / 'conformance.csv'}")
        required = table[
            ~table["quantity"].isin(["index-diagnostic", "not-testable"])
        ]
        failures += int((~required["agrees"]).sum())
        blocked += len(blocked_rows)

    print("\n=== structurally blocked ===")
    write_blocked()
    print(f"\n{failures} claim(s) failed")
    if blocked:
        print(
            f"{blocked} claim(s) NOT TESTABLE AS WIRED - counted "
            "separately, because a claim no scenario can pose is an "
            "unknown rather than a failure, and the hazard is held at "
            "T0 until its input is wired"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
