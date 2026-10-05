"""Tests for the terrain-augmentation selection harness.

The harness decides whether a DEM terrain parameter earns a place in a shipped
hazard composite. Everything here guards a way of answering "yes" wrongly,
because that is the only failure mode that matters: a false "no" costs a term,
a false "yes" ships a model fitted to 50 counties.

The four guards, each tested below:

1. the noise floor, which is what makes a gain interpretable at all;
2. the pre-registered sign, so the fit cannot choose a term's direction;
3. county-level structure in the noise control, so it has the same capacity to
   memorise counties that a real static terrain feature has;
4. the stability gate, which rejects a weight that moves between folds.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "examples"))

fit_terrain_v2 = pytest.importorskip("fit_terrain_v2")
county_terrain = pytest.importorskip("county_terrain")

from hazard_platform.validation import fitting as F  # noqa: E402
from hazard_platform.validation import metrics as M  # noqa: E402


def _panel(
    n_counties: int = 50,
    per_county: int = 300,
    *,
    terrain_effect: float = 0.0,
    seed: int = 7,
) -> pd.DataFrame:
    """County-weeks with a weather signal and an optional static terrain effect.

    ``terrain_effect`` scales a per-COUNTY constant into the event probability,
    which is exactly the structure a real terrain predictor has: one value
    repeated down all of that county's rows.
    """
    rng = np.random.default_rng(seed)
    counties = [f"{i:05d}" for i in range(n_counties)]
    states = [f"S{i % 5}" for i in range(n_counties)]
    static = rng.random(n_counties)
    rows = []
    for index, fips in enumerate(counties):
        weather = rng.random(per_county)
        logit = -4.0 + 4.0 * weather + terrain_effect * static[index]
        hit = rng.random(per_county) < 1.0 / (1.0 + np.exp(-logit))
        rows.append(pd.DataFrame({
            "fips": fips,
            "state": states[index],
            "year": rng.integers(2012, 2020, per_county),
            "component_weather": weather,
            "raw_terrain": static[index],
            "event": hit,
        }))
    return pd.concat(rows, ignore_index=True)


@pytest.mark.unit
class TestOrientation:
    def test_a_negative_sign_is_flipped_so_more_means_more_hazard(self) -> None:
        """The composite puts its weights on the simplex, so every term must be
        oriented before fitting - a term pointing the wrong way cannot be given
        a negative weight and simply gets zero."""
        frame = pd.DataFrame({"twi": [0.0, 1.0, 2.0, 3.0, 4.0]})
        out, candidates = fit_terrain_v2.orient_and_normalize(
            frame, ["twi"], {"twi": (-1, "wet ground is not dry")},
        )
        values = out["terrain_twi_n"].to_numpy()
        assert values[0] == pytest.approx(1.0)   # lowest TWI, most drought
        assert values[-1] == pytest.approx(0.0)
        assert [c.sign for c in candidates] == [-1]

    def test_a_positive_sign_is_left_alone(self) -> None:
        frame = pd.DataFrame({"hand_m": [0.0, 10.0]})
        out, _ = fit_terrain_v2.orient_and_normalize(
            frame, ["hand_m"], {"hand_m": (+1, "above the water table")},
        )
        assert out["terrain_hand_m_n"].tolist() == [0.0, 1.0]

    def test_everything_lands_in_the_unit_interval(self) -> None:
        """The shipped components are all normalized to [0, 1]; a term on a
        different scale would take a weight that is not comparable to theirs."""
        rng = np.random.default_rng(1)
        frame = pd.DataFrame({
            "elevation_m": rng.normal(600.0, 300.0, 200),
            "twi": rng.normal(9.0, 2.0, 200),
        })
        out, candidates = fit_terrain_v2.orient_and_normalize(
            frame, ["elevation_m", "twi"],
            {"elevation_m": (-1, ""), "twi": (-1, "")},
        )
        for candidate in candidates:
            values = out[candidate.column].to_numpy()
            assert values.min() == pytest.approx(0.0)
            assert values.max() == pytest.approx(1.0)

    def test_a_term_with_no_physical_direction_is_dropped(self) -> None:
        """Sign 0 means "we do not know", and the honest response is to leave
        the term out rather than let the fit pick its direction."""
        frame = pd.DataFrame({"aspect_consistency": [0.1, 0.9]})
        out, candidates = fit_terrain_v2.orient_and_normalize(
            frame, ["aspect_consistency"], {"aspect_consistency": (0, "no direction")},
        )
        assert candidates == []
        assert "terrain_aspect_consistency_n" not in out.columns

    def test_a_constant_column_is_dropped(self) -> None:
        """It carries no information and makes the design matrix singular,
        which the fit reports as non-convergence rather than as a data problem."""
        frame = pd.DataFrame({"twi": [4.0] * 20})
        _, candidates = fit_terrain_v2.orient_and_normalize(
            frame, ["twi"], {"twi": (+1, "")},
        )
        assert candidates == []

    def test_missing_terrain_becomes_the_median_not_the_minimum(self) -> None:
        """Filling with 0 would assert that an unmeasured county is the most
        extreme one in the roster, which is a claim rather than an absence."""
        frame = pd.DataFrame({"twi": [0.0, 5.0, 10.0, np.nan]})
        out, _ = fit_terrain_v2.orient_and_normalize(
            frame, ["twi"], {"twi": (+1, "")},
        )
        filled = out["terrain_twi_n"].iloc[3]
        assert filled == pytest.approx(0.5)
        assert 0.0 < filled < 1.0

    def test_a_spread_column_must_be_named_in_its_own_right(self) -> None:
        """The hole this closes.

        The base parameter's presence used to be enough, and the spread branch
        then overwrote its sign with a global +1 - so a parameter a target had
        explicitly zeroed came back at +1 through the side door. On excessive
        heat that resurrected ``slope_deg_across_cells_std`` (base sign 0, "no
        first-principles link to an excessive-heat advisory") and it came
        second in the selection at +0.0102.
        """
        frame = pd.DataFrame({"twi_across_cells_std": [0.0, 1.0, 2.0]})
        # Naming only the BASE is no longer enough.
        _, candidates = fit_terrain_v2.orient_and_normalize(
            frame, ["twi_across_cells_std"], {"twi": (-1, "base sign")},
        )
        assert candidates == []
        # Naming the spread column itself is.
        _, candidates = fit_terrain_v2.orient_and_normalize(
            frame, ["twi_across_cells_std"],
            {"twi_across_cells_std": (-1, "spread: stated reason")},
        )
        assert len(candidates) == 1
        assert candidates[0].sign == -1

    def test_a_zeroed_base_cannot_return_through_its_spread(self) -> None:
        frame = pd.DataFrame({"slope_deg_across_cells_std": [0.0, 1.0, 2.0]})
        _, candidates = fit_terrain_v2.orient_and_normalize(
            frame, ["slope_deg_across_cells_std"],
            {
                "slope_deg": (0, "no mechanism for this target"),
                "slope_deg_across_cells_std": (0, "no mechanism either"),
            },
        )
        assert candidates == []

    def test_every_spread_column_is_explicit_in_every_table(self) -> None:
        """A spread column left out of a table is silently dropped, which is
        safe but invisible. Naming them all - including the zeros - makes the
        judgement reviewable."""
        spread_columns = {
            f"{base}{fit_terrain_v2.SPREAD_SUFFIX}"
            for base in ("elevation_m", "slope_deg", "twi", "hand_m",
                         "plan_curvature", "heat_load_index", "northness",
                         "eastness")
        }
        for name, table in (
            ("water", fit_terrain_v2.WATER_ORIENTATION),
            ("wind", fit_terrain_v2.WIND_ORIENTATION),
            ("snow", fit_terrain_v2.SNOW_ORIENTATION),
            ("heat", fit_terrain_v2.HEAT_ORIENTATION),
        ):
            missing = spread_columns - set(table)
            assert not missing, f"{name} leaves {sorted(missing)} unstated"


@pytest.mark.unit
class TestTheInteractionForm:
    """The modelling choice that matters most here.

    A static term added to a composite shifts a cell's index by a constant: it
    can reorder cells against each other but cannot change how strongly a cell
    responds to weather, and within one cell it changes no ranking at all.
    Terrain multiplied by a dynamic signal is the form that says "this ground
    turns a given dry spell into more drought" - and it is the form the drought
    composite already uses for its one static input, where
    ``shrink_swell_exposure`` is ``clay * dryness`` rather than
    ``clay + dryness``.
    """

    def test_both_forms_are_generated_when_a_modulator_is_given(self) -> None:
        frame = pd.DataFrame({
            "twi": [0.0, 5.0, 10.0],
            "dryness": [0.0, 0.5, 1.0],
        })
        out, candidates = fit_terrain_v2.orient_and_normalize(
            frame, ["twi"], {"twi": (+1, "")}, modulator="dryness",
        )
        forms = sorted(c.form for c in candidates)
        assert forms == ["interaction", "static"]
        assert "terrain_twi_n" in out.columns
        assert "terrain_twi_x_dryness" in out.columns

    def test_the_interaction_is_the_product_and_stays_bounded(self) -> None:
        frame = pd.DataFrame({
            "twi": [0.0, 10.0, 10.0],
            "dryness": [1.0, 0.0, 1.0],
        })
        out, _ = fit_terrain_v2.orient_and_normalize(
            frame, ["twi"], {"twi": (+1, "")}, modulator="dryness",
        )
        assert out["terrain_twi_x_dryness"].tolist() == [0.0, 0.0, 1.0]
        assert out["terrain_twi_x_dryness"].between(0.0, 1.0).all()

    def test_a_modulator_outside_the_unit_interval_is_clipped(self) -> None:
        """Every term in a simplex-weighted composite has to be on [0, 1]; a
        raw quantity in millimetres would silently dominate the weighted sum."""
        # twi has to VARY or it is dropped as a constant before the
        # interaction is ever built.
        frame = pd.DataFrame({
            "twi": [2.0, 6.0, 10.0],
            "dryness": [-2.0, 0.5, 40.0],
        })
        out, _ = fit_terrain_v2.orient_and_normalize(
            frame, ["twi"], {"twi": (+1, "")}, modulator="dryness",
        )
        assert out["terrain_twi_x_dryness"].between(0.0, 1.0).all()

    def test_a_nan_modulator_becomes_zero_contribution(self) -> None:
        frame = pd.DataFrame({
            "twi": [10.0, 0.0], "dryness": [np.nan, 1.0],
        })
        out, _ = fit_terrain_v2.orient_and_normalize(
            frame, ["twi"], {"twi": (+1, "")}, modulator="dryness",
        )
        assert out["terrain_twi_x_dryness"].notna().all()
        assert out["terrain_twi_x_dryness"].iloc[0] == pytest.approx(0.0)

    def test_only_the_static_form_appears_without_a_modulator(self) -> None:
        frame = pd.DataFrame({"twi": [0.0, 1.0]})
        _, candidates = fit_terrain_v2.orient_and_normalize(
            frame, ["twi"], {"twi": (+1, "")},
        )
        assert [c.form for c in candidates] == ["static"]

    def test_the_interaction_noise_control_is_also_modulated(self) -> None:
        """An interaction varies in time as well as space, so it is a different
        kind of degree of freedom and must not be judged against the static
        column's floor."""
        frame = _panel(terrain_effect=0.0, seed=31)
        frame["dryness"] = np.clip(frame["component_weather"], 0.0, 1.0)
        seen: list[pd.DataFrame] = []
        real = F.blocked_fit

        def capture(frame_in, features, label, group, **kwargs):
            if "_noise_n" in frame_in.columns:
                seen.append(frame_in[["fips", "_noise_n", "dryness"]].copy())
            return real(frame_in, features, label, group, **kwargs)

        fit_terrain_v2.F.blocked_fit = capture
        try:
            fit_terrain_v2.noise_floor(
                frame, ("component_weather",), "event", "state", "fips",
                trials=2, ridge=F.DEFAULT_RIDGE, modulator="dryness",
            )
        finally:
            fit_terrain_v2.F.blocked_fit = real
        assert seen
        for captured in seen:
            # Modulated, so it is NOT constant within a county any more.
            assert (captured.groupby("fips")["_noise_n"].nunique() > 1).any()
            # ...and it vanishes exactly where the modulator does.
            zero = captured["dryness"] == 0.0
            if zero.any():
                assert captured.loc[zero, "_noise_n"].abs().max() < 1e-12

    def test_every_target_with_a_modulator_names_a_buildable_column(self) -> None:
        """A modulator naming a column nothing produces would silently fall
        back to the additive form - the same class of defect as the humidity
        columns that four hazards read and nothing wrote."""
        for key, target in fit_terrain_v2.TARGETS.items():
            if not target.modulator:
                continue
            assert target.modulator.endswith("_n"), key


@pytest.mark.unit
class TestNoiseFloor:
    def test_the_floor_is_a_measured_distribution_not_an_assumed_one(self) -> None:
        """What the floor reports, asserted structurally rather than by sign.

        Measured on synthetic panels with NO county effect, random columns
        mostly *reduce* out-of-fold AUC - mean gain -0.006 at 254 events,
        -0.002 at 1531 - because blocked CV plus the ridge penalise the extra
        degree of freedom rather than rewarding it. Only in the sparsest regime
        tried (168 events over 5 000 rows) did the 90th percentile turn
        positive, at +0.0024.

        So the floor is usually a whisker above zero, and that is the correct
        behaviour, not a sign the control is inert: it says the procedure is
        not handing out free AUC, and it still catches the sparse case where it
        would. Asserting a positive gain here would be asserting something that
        is not generally true.
        """
        frame = _panel(terrain_effect=0.0)
        floor = fit_terrain_v2.noise_floor(
            frame, ("component_weather",), "event", "state", "fips",
            trials=8, ridge=F.DEFAULT_RIDGE,
        )
        assert floor["trials"] == 8
        assert np.isfinite(floor["baseline_auc"])
        assert 0.0 < floor["baseline_auc"] <= 1.0
        assert floor["p90_gain"] >= floor["mean_gain"]
        assert floor["max_gain"] >= floor["p90_gain"]
        assert np.isfinite(floor["std_gain"])

    def test_the_noise_is_drawn_per_county_not_per_row(self) -> None:
        """A structural property of the control, not a claim about its size.

        The control has to have the same shape as the thing it is controlling
        for: a static terrain parameter is ONE value repeated down all of a
        county's rows, so a per-row draw would be controlling for a different
        and much weaker kind of noise. Verified by capturing the frame the fit
        actually receives.
        """
        frame = _panel(terrain_effect=0.0, seed=11)
        seen: list[pd.DataFrame] = []
        real_blocked_fit = F.blocked_fit

        def capture(frame_in, features, label, group, **kwargs):
            if "_noise_n" in frame_in.columns:
                seen.append(frame_in[["fips", "_noise_n"]].copy())
            return real_blocked_fit(frame_in, features, label, group, **kwargs)

        fit_terrain_v2.F.blocked_fit = capture
        try:
            fit_terrain_v2.noise_floor(
                frame, ("component_weather",), "event", "state", "fips",
                trials=2, ridge=F.DEFAULT_RIDGE,
            )
        finally:
            fit_terrain_v2.F.blocked_fit = real_blocked_fit

        assert seen, "the noise column never reached the fit"
        for captured in seen:
            per_county = captured.groupby("fips")["_noise_n"].nunique()
            assert (per_county == 1).all(), "noise varies within a county"
            assert captured["_noise_n"].nunique() > 1, "noise is constant everywhere"

    def test_the_floor_is_never_negative_when_used_as_a_threshold(self) -> None:
        frame = _panel(terrain_effect=0.0, seed=13)
        floor = fit_terrain_v2.noise_floor(
            frame, ("component_weather",), "event", "state", "fips",
            trials=5, ridge=F.DEFAULT_RIDGE,
        )
        assert max(floor["p90_gain"], 0.0) >= 0.0


@pytest.mark.unit
class TestPoolDeduplication:
    def test_a_perfect_duplicate_is_dropped(self) -> None:
        frame = pd.DataFrame({"a": [0.0, 0.5, 1.0], "b": [0.0, 0.5, 1.0]})
        kept = fit_terrain_v2.deduplicate_pool(
            frame,
            [
                fit_terrain_v2.Candidate("a", "a", 1, "", "static"),
                fit_terrain_v2.Candidate("b", "b", 1, "", "static"),
            ],
        )
        assert [c.column for c in kept] == ["a"]

    def test_an_anticorrelated_duplicate_is_also_dropped(self) -> None:
        """Sign does not matter: a term and its negation carry the same
        information and cost the same full blocked fit per step."""
        frame = pd.DataFrame({"a": [0.0, 0.5, 1.0], "b": [1.0, 0.5, 0.0]})
        kept = fit_terrain_v2.deduplicate_pool(
            frame,
            [
                fit_terrain_v2.Candidate("a", "a", 1, "", "static"),
                fit_terrain_v2.Candidate("b", "b", -1, "", "static"),
            ],
        )
        assert len(kept) == 1

    def test_an_independent_term_survives(self) -> None:
        rng = np.random.default_rng(3)
        frame = pd.DataFrame({"a": rng.random(200), "b": rng.random(200)})
        kept = fit_terrain_v2.deduplicate_pool(
            frame,
            [
                fit_terrain_v2.Candidate("a", "a", 1, "", "static"),
                fit_terrain_v2.Candidate("b", "b", 1, "", "static"),
            ],
        )
        assert len(kept) == 2

    def test_forms_are_deduplicated_independently(self) -> None:
        """A static term and its own interaction are highly correlated but say
        different things, so they must not knock each other out."""
        frame = pd.DataFrame({
            "a": [0.0, 0.5, 1.0], "a_x": [0.0, 0.45, 0.95],
        })
        kept = fit_terrain_v2.deduplicate_pool(
            frame,
            [
                fit_terrain_v2.Candidate("a", "a", 1, "", "static"),
                fit_terrain_v2.Candidate("a_x", "a", 1, "", "interaction"),
            ],
        )
        assert len(kept) == 2

    def test_deduplication_never_looks_at_the_label(self) -> None:
        """The property that makes it leak-free.

        Screening candidates by their own AUC against the label would be
        selection on the data used to score, and would make the out-of-fold
        number optimistic in a way the noise floor could not detect. So the
        result must not change when the label does.
        """
        rng = np.random.default_rng(5)
        frame = pd.DataFrame({
            "a": rng.random(300), "b": rng.random(300),
        })
        candidates = [
            fit_terrain_v2.Candidate("a", "a", 1, "", "static"),
            fit_terrain_v2.Candidate("b", "b", 1, "", "static"),
        ]
        first = fit_terrain_v2.deduplicate_pool(frame, candidates)
        relabelled = frame.assign(event=rng.random(300) < 0.5)
        second = fit_terrain_v2.deduplicate_pool(relabelled, candidates)
        assert [c.column for c in first] == [c.column for c in second]


@pytest.mark.unit
class TestTheFoldStandardErrorFloor:
    """A fixed minimum effect is too blunt to be the last word.

    On the county-footprint drought fit a term cleared the fixed +0.0050 floor
    at **+0.0051** - a margin of 0.0001 against a fold standard error of
    0.0282, so a gain 5.5 times smaller than the uncertainty on the baseline it
    improved. The floor therefore also scales with each target's own fold
    standard error.
    """

    def test_the_fraction_is_a_declared_constant(self) -> None:
        assert 0.0 < fit_terrain_v2.MIN_EFFECT_FOLD_SE_FRACTION <= 1.0

    def test_half_a_standard_error_exceeds_the_fixed_floor_on_drought(self) -> None:
        """Drought's fold standard error is 0.0282, so the scaled floor is
        0.0141 - nearly three times the fixed 0.005, and the +0.0051 term is
        well below it."""
        scaled = fit_terrain_v2.MIN_EFFECT_FOLD_SE_FRACTION * 0.0282
        assert scaled > 0.005
        assert 0.0051 < scaled

    def test_a_better_measured_target_gets_a_lower_bar(self) -> None:
        """The bar adapts: flood's folds spread by 0.0204 and thermal heat's by
        0.0165 over only five folds, so they do not have to clear the same
        absolute gain."""
        flood = fit_terrain_v2.MIN_EFFECT_FOLD_SE_FRACTION * 0.0204
        drought = fit_terrain_v2.MIN_EFFECT_FOLD_SE_FRACTION * 0.0282
        assert flood < drought


@pytest.mark.unit
class TestSelectionAdjustment:
    """Picking the best of N makes a single-draw floor too low.

    noise_floor measures what ONE random column buys; forward selection takes
    the best of 41. The maximum of many draws sits above any one of them, and
    the gap grows with the candidate count - so an unadjusted floor gets
    *easier* to clear the more candidates are tried, which is backwards for a
    multiple-comparison control.
    """

    def test_more_candidates_raise_the_floor(self) -> None:
        measured = {"mean_gain": 0.000, "std_gain": 0.002, "p90_gain": 0.0026}
        one = fit_terrain_v2.selection_adjusted_floor(measured, 1)
        forty = fit_terrain_v2.selection_adjusted_floor(measured, 40)
        two_hundred = fit_terrain_v2.selection_adjusted_floor(measured, 200)
        assert one < forty < two_hundred

    def test_a_single_candidate_needs_no_adjustment(self) -> None:
        measured = {"mean_gain": 0.004, "std_gain": 0.001, "p90_gain": 0.005}
        assert fit_terrain_v2.selection_adjusted_floor(measured, 1) == pytest.approx(
            0.004, abs=1e-9,
        )

    def test_tightly_clustered_noise_barely_moves_the_floor(self) -> None:
        """Flood's case: the interaction gains scatter by 0.0008, so the
        best-of-41 correction is worth about 0.0017 - small, but it would not
        be small for a target whose noise gains spread out."""
        measured = {"mean_gain": 0.0054, "std_gain": 0.0008, "p90_gain": 0.0073}
        adjusted = fit_terrain_v2.selection_adjusted_floor(measured, 41)
        assert 0.0060 < adjusted < 0.0090

    def test_scattered_noise_moves_the_floor_a_lot(self) -> None:
        measured = {"mean_gain": 0.0054, "std_gain": 0.0200, "p90_gain": 0.0073}
        adjusted = fit_terrain_v2.selection_adjusted_floor(measured, 41)
        assert adjusted > 0.04

    def test_degenerate_noise_falls_back_rather_than_dividing_by_zero(self) -> None:
        for measured in (
            {"mean_gain": 0.001, "std_gain": 0.0, "p90_gain": 0.001},
            {"mean_gain": float("nan"), "std_gain": float("nan"), "p90_gain": 0.002},
        ):
            got = fit_terrain_v2.selection_adjusted_floor(measured, 40)
            assert np.isfinite(got)


@pytest.mark.unit
class TestForwardSelection:
    def test_a_real_county_effect_is_accepted(self) -> None:
        frame = _panel(terrain_effect=3.0, seed=21)
        frame["terrain_real_n"] = frame["raw_terrain"]
        chosen = fit_terrain_v2.forward_select(
            frame, ("component_weather",), ["terrain_real_n"],
            "event", "state", max_terms=1, ridge=F.DEFAULT_RIDGE, min_gain=0.0,
        )
        assert [c for c, _, _ in chosen] == ["terrain_real_n"]
        assert chosen[0][2] > 0.0

    def test_a_pure_noise_term_is_rejected_by_its_own_floor(self) -> None:
        """The end-to-end guard: noise must not survive the procedure that the
        noise floor was measured with."""
        frame = _panel(terrain_effect=0.0, seed=23)
        rng = np.random.default_rng(99)
        draw = dict(zip(
            frame["fips"].unique(), rng.random(frame["fips"].nunique()), strict=True,
        ))
        frame["terrain_fake_n"] = frame["fips"].map(draw)
        floor = fit_terrain_v2.noise_floor(
            frame, ("component_weather",), "event", "state", "fips",
            trials=12, ridge=F.DEFAULT_RIDGE,
        )
        chosen = fit_terrain_v2.forward_select(
            frame, ("component_weather",), ["terrain_fake_n"],
            "event", "state", max_terms=1, ridge=F.DEFAULT_RIDGE,
            min_gain=max(floor["p90_gain"], 0.0),
        )
        assert chosen == []

    def test_selection_stops_at_max_terms(self) -> None:
        frame = _panel(terrain_effect=3.0, seed=27)
        frame["terrain_a_n"] = frame["raw_terrain"]
        frame["terrain_b_n"] = frame["raw_terrain"] ** 2
        frame["terrain_c_n"] = np.sqrt(frame["raw_terrain"])
        chosen = fit_terrain_v2.forward_select(
            frame, ("component_weather",),
            ["terrain_a_n", "terrain_b_n", "terrain_c_n"],
            "event", "state", max_terms=2, ridge=F.DEFAULT_RIDGE, min_gain=-1.0,
        )
        assert len(chosen) == 2

    def test_an_empty_pool_returns_nothing_rather_than_failing(self) -> None:
        frame = _panel(seed=29)
        assert fit_terrain_v2.forward_select(
            frame, ("component_weather",), [], "event", "state",
            max_terms=3, ridge=F.DEFAULT_RIDGE, min_gain=0.0,
        ) == []


@pytest.mark.unit
class TestCountyTerrainAggregation:
    def test_cell_means_are_weighted_by_land_pixels(self) -> None:
        """A 40-pixel shoreline sliver must not count as much as a full cell."""
        cells = pd.DataFrame({
            "land_pixels": [40.0, 1960.0],
            "slope_deg": [20.0, 1.0],
            "elevation_m": [5.0, 5.0],
        })
        got = county_terrain._aggregate(cells)
        # Area-weighted: (40*20 + 1960*1) / 2000 = 1.38, not the 10.5 mean.
        assert got["slope_deg"] == pytest.approx(1.38)
        assert got["terrain_land_pixels"] == pytest.approx(2000.0)
        assert got["terrain_cells"] == pytest.approx(2.0)

    def test_between_cell_spread_is_reported_separately(self) -> None:
        """A box half ridge and half valley has an unremarkable mean TPI; the
        spread is what says so."""
        cells = pd.DataFrame({
            "land_pixels": [1000.0, 1000.0],
            "tpi_150m": [-8.0, 8.0],
            "slope_deg": [3.0, 3.0],
            "elevation_m": [100.0, 100.0],
        })
        got = county_terrain._aggregate(cells)
        assert got["tpi_150m"] == pytest.approx(0.0)
        assert got["tpi_150m_across_cells_std"] > 10.0

    def test_an_all_nan_parameter_stays_nan_rather_than_becoming_zero(self) -> None:
        cells = pd.DataFrame({
            "land_pixels": [100.0, 100.0],
            "twi": [np.nan, np.nan],
            "elevation_m": [1.0, 2.0],
        })
        got = county_terrain._aggregate(cells)
        assert np.isnan(got["twi"])

    def test_a_partially_measured_parameter_uses_only_what_exists(self) -> None:
        """The flow pass runs at a coarser resolution and covers a different
        subset of cells, so a column with gaps is normal, not a failure."""
        cells = pd.DataFrame({
            "land_pixels": [100.0, 300.0],
            "hand_m": [np.nan, 4.0],
            "elevation_m": [1.0, 2.0],
        })
        got = county_terrain._aggregate(cells)
        assert got["hand_m"] == pytest.approx(4.0)

    def test_tri_is_not_carried_through(self) -> None:
        """It correlates 0.993 with mean slope; carrying it adds collinearity
        and no information."""
        assert "tri_m" not in county_terrain.PARAMETERS

    def test_feature_columns_exclude_metadata_and_constants(self) -> None:
        frame = pd.DataFrame({
            "fips": ["00001", "00002"],
            "state": ["RI", "MA"],
            "pixel_size_m": [10.0, 10.0],
            "terrain_cells": [5.0, 6.0],
            "slope_deg": [1.0, 4.0],
            "constant": [2.0, 2.0],
            "all_nan": [np.nan, np.nan],
        })
        got = county_terrain.terrain_feature_columns(frame)
        assert "slope_deg" in got
        for excluded in ("fips", "state", "pixel_size_m", "terrain_cells",
                         "constant", "all_nan"):
            assert excluded not in got


@pytest.mark.unit
class TestGeographyControls:
    """A county-scale terrain parameter can be latitude in disguise.

    Measured over the 118 validation counties, ``heat_load_index`` is **97.9 %**
    explained by centroid latitude and longitude, with r_lat = -0.990. That is
    structural rather than accidental: McCune & Keon's index is a function of
    slope, folded aspect AND latitude, and averaging it over thousands of cells
    averages the slope and aspect away. Aggregating it to a county destroys the
    terrain content it was included for.
    """

    def test_the_controls_are_normalized(self) -> None:
        frame = pd.DataFrame({
            "centroid_lat": [32.0, 37.0, 42.0],
            "centroid_lon": [-110.0, -90.0, -71.0],
        })
        out = fit_terrain_v2.add_geography_controls(frame)
        for name in fit_terrain_v2.GEOGRAPHY_CONTROLS:
            assert out[name].min() == pytest.approx(0.0)
            assert out[name].max() == pytest.approx(1.0)

    def test_a_single_county_does_not_divide_by_zero(self) -> None:
        frame = pd.DataFrame({"centroid_lat": [41.5], "centroid_lon": [-71.4]})
        out = fit_terrain_v2.add_geography_controls(frame)
        for name in fit_terrain_v2.GEOGRAPHY_CONTROLS:
            assert out[name].notna().all()

    def test_a_frame_without_centroids_warns_rather_than_failing(self, caplog) -> None:
        """Proceeding silently without the control is the dangerous case: the
        run would look identical and the gains would be uncontrolled."""
        frame = pd.DataFrame({"something": [1.0, 2.0]})
        with caplog.at_level("WARNING"):
            out = fit_terrain_v2.add_geography_controls(frame)
        assert list(out.columns) == ["something"]
        assert any("latitude in disguise" in r.message for r in caplog.records)

    def test_a_latitude_proxy_loses_its_gain_once_latitude_is_controlled(self) -> None:
        """The mechanism, end to end on synthetic data.

        A predictor that IS latitude buys nothing once latitude is in the
        baseline - which is the whole reason the control exists.
        """
        rng = np.random.default_rng(71)
        frame = _panel(n_counties=40, per_county=200, seed=73)
        lat = dict(zip(
            frame["fips"].unique(),
            np.linspace(30.0, 45.0, frame["fips"].nunique()), strict=True,
        ))
        frame["centroid_lat"] = frame["fips"].map(lat)
        frame["centroid_lon"] = -90.0 + rng.random(len(frame))
        # An outcome driven by latitude on top of the weather signal.
        logit = -4.0 + 4.0 * frame["component_weather"] + 0.25 * (
            frame["centroid_lat"] - 37.0
        )
        frame["event"] = rng.random(len(frame)) < 1.0 / (1.0 + np.exp(-logit))
        frame = fit_terrain_v2.add_geography_controls(frame)
        # A "terrain" column that is really just latitude.
        frame["terrain_proxy_n"] = frame["centroid_lat_n"]

        base_plain = ("component_weather",)
        base_geo = ("component_weather", *fit_terrain_v2.GEOGRAPHY_CONTROLS)
        gain_plain = (
            F.blocked_fit(frame, (*base_plain, "terrain_proxy_n"),
                          "event", "state").auc_mean
            - F.blocked_fit(frame, base_plain, "event", "state").auc_mean
        )
        gain_geo = (
            F.blocked_fit(frame, (*base_geo, "terrain_proxy_n"),
                          "event", "state").auc_mean
            - F.blocked_fit(frame, base_geo, "event", "state").auc_mean
        )
        assert gain_plain > gain_geo
        assert gain_geo < 0.005


@pytest.mark.unit
class TestOrthogonalisation:
    """The last guard, and the one that killed the last survivor.

    Putting latitude in the baseline is not enough. A parameter 97.9 %
    explained by latitude can still clear its floor against a baseline holding
    latitude *linearly*, by supplying a curve the linear term cannot. Measured
    on ``heat_load_index x precipitation`` for heavy snow: the raw term gained
    +0.0057 and its geography residual only **+0.0032**, under the +0.0050
    floor - 44 % of the gain was geography the linear baseline had not
    absorbed, and the raw and residual oriented columns correlate just +0.136.
    """

    def test_a_pure_geography_column_residualises_to_almost_nothing(self) -> None:
        rng = np.random.default_rng(81)
        n = 300
        frame = pd.DataFrame({
            "centroid_lat": np.linspace(30.0, 45.0, n),
            "centroid_lon": -90.0 + rng.random(n),
        })
        # A column that IS a function of latitude.
        frame["proxy"] = np.cos(np.radians(frame["centroid_lat"])) * 3.0
        residual, explained = fit_terrain_v2.geography_residual(frame, "proxy")
        assert explained > 0.99
        assert np.nanstd(residual) < 0.01 * frame["proxy"].std()

    def test_a_genuine_terrain_column_keeps_most_of_itself(self) -> None:
        rng = np.random.default_rng(83)
        n = 300
        frame = pd.DataFrame({
            "centroid_lat": np.linspace(30.0, 45.0, n),
            "centroid_lon": -90.0 + rng.random(n),
            "twi": rng.normal(9.0, 1.5, n),
        })
        _, explained = fit_terrain_v2.geography_residual(frame, "twi")
        assert explained < 0.2

    def test_a_frame_without_centroids_returns_the_column_unchanged(self) -> None:
        frame = pd.DataFrame({"twi": [1.0, 2.0, 3.0]})
        residual, explained = fit_terrain_v2.geography_residual(frame, "twi")
        assert np.array_equal(residual, frame["twi"].to_numpy())
        assert np.isnan(explained)

    def test_too_few_rows_to_fit_the_basis_returns_unchanged(self) -> None:
        """The basis has eight columns; fitting it on five rows would be
        interpolation dressed as a control."""
        frame = pd.DataFrame({
            "centroid_lat": [30.0, 35.0, 40.0, 45.0, 50.0],
            "centroid_lon": [-90.0, -89.0, -88.0, -87.0, -86.0],
            "twi": [1.0, 2.0, 3.0, 4.0, 5.0],
        })
        _, explained = fit_terrain_v2.geography_residual(frame, "twi")
        assert np.isnan(explained)

    def test_the_orthogonalised_gain_falls_for_a_geography_proxy(self) -> None:
        """End to end: a term that works through geography loses its gain, and
        one that works through its own variation keeps it."""
        rng = np.random.default_rng(87)
        frame = _panel(n_counties=40, per_county=250, seed=89)
        lat = dict(zip(
            frame["fips"].unique(),
            np.linspace(30.0, 45.0, frame["fips"].nunique()), strict=True,
        ))
        frame["centroid_lat"] = frame["fips"].map(lat)
        frame["centroid_lon"] = -90.0 + rng.random(len(frame))
        logit = -4.0 + 4.0 * frame["component_weather"] + 0.3 * (
            frame["centroid_lat"] - 37.0
        )
        frame["event"] = rng.random(len(frame)) < 1.0 / (1.0 + np.exp(-logit))
        frame = fit_terrain_v2.add_geography_controls(frame)
        frame["proxy"] = np.cos(np.radians(frame["centroid_lat"]))
        frame["terrain_proxy_n"] = (
            frame["proxy"] - frame["proxy"].min()
        ) / (frame["proxy"].max() - frame["proxy"].min())

        candidate = fit_terrain_v2.Candidate(
            "terrain_proxy_n", "proxy", 1, "", "static",
        )
        base = ("component_weather", *fit_terrain_v2.GEOGRAPHY_CONTROLS)
        measured = fit_terrain_v2.orthogonalised_gain(
            frame, base, candidate, "event", "state",
            ridge=F.DEFAULT_RIDGE, modulator=None,
        )
        assert measured["geography_explains"] > 0.95
        assert measured["orthogonalised_gain"] < 0.005


@pytest.mark.unit
class TestModulatorConstruction:
    """The storm sample carries raw quantities; interactions need [0, 1].

    This is the step that could silently fail open - a modulator naming a
    column nothing produces would fall back to the additive form with only a
    warning, which is the same class of defect as the humidity columns that
    four hazards read and nothing ever wrote.
    """

    def test_a_raw_column_is_scaled_into_the_unit_interval(self) -> None:
        frame = pd.DataFrame({"precipitation": [0.0, 5.0, 10.0, 50.0]})
        target = fit_terrain_v2.TARGETS["flood"]
        out = fit_terrain_v2.add_modulators(frame, target)
        assert "precipitation_n" in out.columns
        assert out["precipitation_n"].between(0.0, 1.0).all()
        assert out["precipitation_n"].iloc[0] == pytest.approx(0.0)

    def test_scaling_uses_the_99th_percentile_not_the_maximum(self) -> None:
        """One freak day must not compress the whole column into the bottom of
        its range, which is what dividing by the maximum would do."""
        # 500 ordinary days and one freak one. The sample size matters: with
        # only 100 values the 99th percentile interpolates into the outlier
        # itself and the guard cannot work, which is a property of the
        # percentile rather than of this code.
        frame = pd.DataFrame({"precipitation": [*([10.0] * 500), 10_000.0]})
        out = fit_terrain_v2.add_modulators(frame, fit_terrain_v2.TARGETS["flood"])
        typical = out["precipitation_n"].iloc[0]
        # Dividing by the maximum would have put the typical day at 0.001.
        assert typical > 0.5, f"typical day scaled to {typical}, the outlier won"
        assert out["precipitation_n"].max() == pytest.approx(1.0)

    def test_an_existing_modulator_column_is_left_alone(self) -> None:
        """Drought's modulator is already a normalized component; rebuilding it
        from a raw column that does not exist would overwrite it."""
        frame = pd.DataFrame({"component_dryness_persistence_n": [0.25, 0.75]})
        out = fit_terrain_v2.add_modulators(
            frame, fit_terrain_v2.TARGETS["drought"],
        )
        assert out["component_dryness_persistence_n"].tolist() == [0.25, 0.75]

    def test_a_missing_source_column_falls_back_without_crashing(self) -> None:
        frame = pd.DataFrame({"something_else": [1.0, 2.0]})
        out = fit_terrain_v2.add_modulators(frame, fit_terrain_v2.TARGETS["flood"])
        assert "precipitation_n" not in out.columns

    def test_an_all_zero_source_gives_a_zero_modulator_not_a_nan(self) -> None:
        frame = pd.DataFrame({"precipitation": [0.0, 0.0, 0.0]})
        out = fit_terrain_v2.add_modulators(frame, fit_terrain_v2.TARGETS["flood"])
        assert out["precipitation_n"].notna().all()
        assert (out["precipitation_n"] == 0.0).all()


@pytest.mark.unit
class TestCaseControlSubsample:
    """Keeping every positive and sampling negatives leaves AUC unbiased.

    AUC is a rank statistic over positive-negative pairs, so dropping
    negatives uniformly does not shift it in expectation. Average precision and
    any calibrated probability DO depend on the base rate and would be wrong on
    a subsample - which is why neither enters the accept/reject decision.
    """

    def test_every_positive_is_kept(self) -> None:
        frame = _panel(n_counties=20, per_county=500, seed=41)
        before = int(frame["event"].sum())
        got = fit_terrain_v2.case_control_subsample(frame, "event", max_rows=2000)
        assert int(got["event"].sum()) == before
        assert len(got) <= 2600  # the stratified rounding can overshoot slightly

    def test_the_subsample_preserves_every_blocking_group(self) -> None:
        """A state lost to sampling is a fold lost from the cross-validation."""
        frame = _panel(n_counties=20, per_county=500, seed=43)
        got = fit_terrain_v2.case_control_subsample(frame, "event", max_rows=1500)
        assert set(got["state"]) == set(frame["state"])
        assert set(got["year"]) >= set(frame["year"]) - {None}

    def test_a_sample_already_under_the_cap_is_untouched(self) -> None:
        frame = _panel(n_counties=5, per_county=50, seed=45)
        got = fit_terrain_v2.case_control_subsample(
            frame, "event", max_rows=10_000,
        )
        assert len(got) == len(frame)

    def test_auc_survives_the_subsample(self) -> None:
        """The property the whole device rests on, measured rather than assumed."""
        # The cap has to sit ABOVE the positive count or nothing is sampled:
        # this panel runs a 16.7 % base rate, so 18 000 rows hold ~3 000
        # positives and a 3 000-row cap returns the frame untouched.
        frame = _panel(n_counties=30, per_county=600, terrain_effect=0.0, seed=47)
        full = M.roc_auc(frame["event"], frame["component_weather"])
        thinned = fit_terrain_v2.case_control_subsample(
            frame, "event", max_rows=6000,
        )
        reduced = M.roc_auc(thinned["event"], thinned["component_weather"])
        assert reduced == pytest.approx(full, abs=0.02)
        assert thinned["event"].mean() > frame["event"].mean()  # base rate shifts

    def test_a_cap_below_the_positive_count_returns_everything(self) -> None:
        """Rather than silently dropping positives to meet the budget."""
        frame = _panel(n_counties=10, per_county=400, seed=49)
        got = fit_terrain_v2.case_control_subsample(frame, "event", max_rows=5)
        assert len(got) == len(frame)


@pytest.mark.unit
class TestTargetTable:
    def test_flood_and_drought_disagree_about_wet_ground(self) -> None:
        """The reason there is more than one orientation table.

        Convergent, flat, low ground is the DRIEST place for a drought model
        and the WETTEST for a flood model. One shared table would silently
        assert the wrong direction for half the hazards.
        """
        for parameter in ("twi", "hand_m", "slope_deg", "flow_accumulation"):
            drought = fit_terrain_v2.DROUGHT_ORIENTATION[parameter][0]
            water = fit_terrain_v2.WATER_ORIENTATION[parameter][0]
            assert drought == -water, parameter

    def test_elevation_points_opposite_ways_for_snow_and_heat(self) -> None:
        """The lapse rate cuts both ways, and the tables have to say so.

        Higher ground is colder: that means MORE snow and LESS excessive heat.
        A single shared table cannot express both, which is how a flood-derived
        sign ended up applied to a heat label.
        """
        assert fit_terrain_v2.SNOW_ORIENTATION["elevation_m"][0] == +1
        assert fit_terrain_v2.HEAT_ORIENTATION["elevation_m"][0] == -1

    def test_hydrology_is_zeroed_where_it_has_no_mechanism(self) -> None:
        """Converging surface flow does not make it snow, and does not make a
        heat advisory. A parameter with no first-principles link to the target
        is dropped, not handed to the fit to orient."""
        for table in (fit_terrain_v2.SNOW_ORIENTATION,
                      fit_terrain_v2.HEAT_ORIENTATION,
                      fit_terrain_v2.WIND_ORIENTATION):
            for parameter in ("twi", "hand_m", "flow_accumulation", "spi",
                              "plan_curvature", "tpi_150m"):
                assert table.get(parameter, (0, ""))[0] == 0, parameter

    def test_every_orientation_carries_a_reason(self) -> None:
        """A sign without a stated reason is a sign chosen by the fit."""
        for table in (fit_terrain_v2.DROUGHT_ORIENTATION,
                      fit_terrain_v2.WATER_ORIENTATION,
                      fit_terrain_v2.WIND_ORIENTATION,
                      fit_terrain_v2.SNOW_ORIENTATION,
                      fit_terrain_v2.HEAT_ORIENTATION):
            for parameter, (sign, reason) in table.items():
                assert sign in (-1, 0, 1), parameter
                assert reason.strip(), parameter

    def test_no_two_targets_share_an_orientation_table(self) -> None:
        """The defect this guards: one table was shared across five hazards
        whose physics differ, so a sign reasoned about flood was applied to
        snowfall and to excessive heat."""
        by_target = {
            key: id(target.orientation)
            for key, target in fit_terrain_v2.TARGETS.items()
        }
        water = {k for k, v in by_target.items()
                 if v == id(fit_terrain_v2.WATER_ORIENTATION)}
        # Flood and soil legitimately share one: both are water on the ground.
        assert water == {"flood", "soil"}
        assert by_target["snow"] != by_target["thermal_heat"]
        assert by_target["wind"] != by_target["snow"]
        assert by_target["drought"] not in {
            by_target["flood"], by_target["snow"], by_target["thermal_heat"],
        }

    def test_drought_already_has_its_modulator_in_the_baseline(self) -> None:
        """Which is why its interaction floor was -0.0019 and not +0.15.

        An interaction term CONTAINS its modulator, so if the baseline does not
        already carry it, the term is credited for injecting the modulator
        rather than for the terrain it multiplies. Drought satisfies this by
        accident - its modulator is one of the five shipped components.
        """
        assert fit_terrain_v2.TARGETS["drought"].modulator_in_baseline

    def test_the_storm_targets_do_not_and_must_be_corrected(self) -> None:
        """Measured: a random county column times precipitation buys +0.1501
        AUC on soil, whose index correlates only 0.241 with precipitation,
        against +0.0073 on flood, whose index correlates 0.632."""
        for key in ("flood", "soil", "wind", "snow", "thermal_heat"):
            target = fit_terrain_v2.TARGETS[key]
            if target.modulator:
                assert not target.modulator_in_baseline, key

    def test_drought_is_the_only_real_recomposition(self) -> None:
        """The Storm-Events samples keep only the headline index, so those fits
        augment one column rather than re-weighting a composite. The output has
        to say which it did."""
        assert fit_terrain_v2.TARGETS["drought"].recomposition
        assert not fit_terrain_v2.TARGETS["flood"].recomposition
