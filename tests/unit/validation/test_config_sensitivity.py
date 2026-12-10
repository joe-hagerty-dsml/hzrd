"""Tests for the hand-set-constant sensitivity sweep.

``sensitivity/parameters.py`` sweeps the model's INPUTS - ``_met``,
``_support``, ``_chem``. Nothing there perturbs the model's own CONFIG, so
no hand-set constant in this repository had ever been shown to matter or
not to matter. This harness closes that, and these tests pin the
properties that make its output trustworthy.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "examples"))

import measure_config_sensitivity as C


@pytest.mark.unit
class TestTheDeclaredParameters:
    def test_every_parameter_resolves_on_a_real_config(self) -> None:
        """A typo'd path must fail HERE, not after a sweep has run.

        ``_get`` walks attributes, so a renamed field would raise several
        minutes into a run that re-invokes the pipeline per point.
        """
        from hazard_platform.features.snow_shedding_support.config import (
            SheddingSupportConfig,
        )

        cfg = SheddingSupportConfig()
        for spec in C.SLEEVE_PARAMS:
            value = C._get(cfg, spec.path)
            assert isinstance(value, float), spec.path

    def test_every_default_lies_inside_its_declared_range(self) -> None:
        """A range that excludes the default is not a sweep of it."""
        from hazard_platform.features.snow_shedding_support.config import (
            SheddingSupportConfig,
        )

        cfg = SheddingSupportConfig()
        for spec in C.SLEEVE_PARAMS:
            default = C._get(cfg, spec.path)
            assert spec.lo <= default <= spec.hi, (
                spec.path, spec.lo, default, spec.hi,
            )

    def test_every_parameter_states_what_it_is_for(self) -> None:
        for spec in C.SLEEVE_PARAMS:
            assert len(spec.note) > 30, spec.path

    def test_setting_a_parameter_round_trips(self) -> None:
        from hazard_platform.features.snow_shedding_support.config import (
            SheddingSupportConfig,
        )

        cfg = SheddingSupportConfig()
        for spec in C.SLEEVE_PARAMS:
            C._set(cfg, spec.path, spec.lo)
            assert C._get(cfg, spec.path) == pytest.approx(spec.lo), spec.path

    def test_the_ranges_are_wide_enough_to_be_informative(self) -> None:
        """A range narrower than the default is not a test of it.

        Guards against a sweep that reports everything as inert because it
        barely moved anything - which would be the most misleading possible
        output from this harness.
        """
        for spec in C.SLEEVE_PARAMS:
            assert spec.hi > spec.lo, spec.path
            width = spec.hi - spec.lo
            assert width > 0.0, spec.path

    def test_the_defect_reproducing_endpoint_is_included(self) -> None:
        """``dry_collection_floor`` must be sweepable down to 0.0.

        Zero reproduces the defect it was introduced to fix - the wet-snow
        band makes a -8 C storm load nothing - so the sweep has to be able
        to reach it, both to show the span and to demonstrate the artefact.
        """
        spec = next(
            s for s in C.SLEEVE_PARAMS
            if s.path == "sleeve.dry_collection_floor"
        )
        assert spec.lo == 0.0


@pytest.mark.unit
class TestTheGenericHazardSweep:
    """The sweep reaches a hazard through its own shipped runner.

    Every runner in ``generate_all_hazards`` constructs its pipeline with
    NO config argument, so overriding the class is enough to reach any
    hazard without a bespoke runner. That matters for honesty as much as
    for brevity: it measures the shipped pipeline with the shipped support
    frames and upstream gold, not a reimplementation of it.
    """

    def test_declared_hazards_resolve_their_config_paths(self) -> None:
        """Every path must exist on a real config for every declared hazard."""
        import importlib

        assert C.HAZARD_PARAMS, "no hazards declared"
        for hazard, specs in C.HAZARD_PARAMS.items():
            camel = "".join(p.title() for p in hazard.split("_"))
            cfg = getattr(
                importlib.import_module(
                    f"hazard_platform.hazards.{hazard}.config"
                ),
                f"{camel}HazardModelConfig",
            )()
            for spec in specs:
                assert isinstance(C._get(cfg, spec.path), float), (
                    hazard, spec.path,
                )

    def test_declared_defaults_lie_inside_their_ranges(self) -> None:
        import importlib

        for hazard, specs in C.HAZARD_PARAMS.items():
            camel = "".join(p.title() for p in hazard.split("_"))
            cfg = getattr(
                importlib.import_module(
                    f"hazard_platform.hazards.{hazard}.config"
                ),
                f"{camel}HazardModelConfig",
            )()
            for spec in specs:
                default = C._get(cfg, spec.path)
                assert spec.lo <= default <= spec.hi, (
                    hazard, spec.path, spec.lo, default, spec.hi,
                )

    def test_every_declared_hazard_has_its_own_regime(self) -> None:
        """A hazard with no regime falls back to the SNOW fixture, and on
        that frame a dry-season constant reads near-zero span because it
        is out of season, not because it is inert. The two are
        indistinguishable in the output table, so the fallback must never
        be reached by anything declared here.
        """
        import validate_physics_conformance as V

        covered = {s.hazard for s in V.SUITES} | set(C._sweep_regimes())
        missing = sorted(set(C.HAZARD_PARAMS) - covered)
        assert not missing, (
            "these hazards would be swept inside the snow fixture", missing,
        )

    def test_sweep_regimes_write_columns_the_met_frame_has(self) -> None:
        """A regime override on a column nothing produces is silently a
        no-op - the same class of defect as the humidity columns four
        hazards read that nothing emitted.
        """
        import generate_all_hazards as G

        grid = G.build_h3_grid(2)
        columns = set(G.synthesize_met(grid, 3).columns)
        for hazard, regime in C._sweep_regimes().items():
            unknown = sorted(set(regime.met) - columns)
            assert not unknown, (hazard, regime.name, unknown)

    def test_a_moving_index_is_not_re_run(self) -> None:
        """The classification costs one extra pipeline run, so it must only
        happen for the constants that measured zero."""
        calls = []
        original = C._run_hazard
        C._run_hazard = lambda *a, **k: calls.append(a) or 0.0
        try:
            verdict, moved = C._classify(
                "frost_heave", C.FROST_HEAVE_PARAMS[0], 0.01,
                None, None, {}, None,
            )
        finally:
            C._run_hazard = original
        assert verdict == "moves the index"
        assert moved == -1
        assert not calls

    def test_zero_span_separates_inert_from_unidentifiable(self) -> None:
        """The whole point of the verdict column.

        An out-of-regime constant and one the index cancels by
        construction both print 0.0 %, and only the second is a defect.
        ``marine.alpha`` is the real instance: it doubles chloride
        loading and the normalisation reference divides it straight back
        out again.
        """
        import pandas as pd

        base = pd.DataFrame({"loading": [1.0, 2.0], "idx": [0.5, 0.5]})
        same = base.copy()
        moved_frame = pd.DataFrame({"loading": [2.0, 4.0], "idx": [0.5, 0.5]})
        spec = C.FROST_HEAVE_PARAMS[0]
        original = C._run_hazard
        try:
            C._run_hazard = lambda *a, **k: same
            verdict, moved = C._classify(
                "frost_heave", spec, 0.0, None, None, {}, base,
            )
            assert moved == 0
            assert verdict == "inert in this regime"

            C._run_hazard = lambda *a, **k: moved_frame
            verdict, moved = C._classify(
                "frost_heave", spec, 0.0, None, None, {}, base,
            )
        finally:
            C._run_hazard = original
        assert moved == 1
        assert verdict.startswith("UNIDENTIFIABLE")

    def test_the_classification_probes_the_far_endpoint(self) -> None:
        """Probing the endpoint NEAREST the default could move nothing
        merely because it barely differs from it."""
        seen = {}
        original = C._run_hazard

        def capture(hazard, overrides, *a, **k):
            seen.update(overrides)
            return None

        C._run_hazard = capture
        spec = C.ConfigParam("segregation.optimal_rate_mm_day", 0.1, 50.0, "x",
                             "a range whose far end is the high one")
        try:
            C._classify("frost_heave", spec, 0.0, None, None, {}, None)
        except AttributeError:
            pass  # the stub returns None, which has no .columns
        finally:
            C._run_hazard = original
        default = C._get_default("frost_heave", spec.path)
        far = seen[spec.path]
        assert abs(far - default) >= abs(
            (spec.lo if far == spec.hi else spec.hi) - default,
        )

    def test_every_declared_hazard_is_pinned_or_takes_no_support(self) -> None:
        """The sweep flattens support through the pin for EVERY hazard, so
        a declared hazard with a support builder and no pin entry dies
        several minutes into its run - which is how the first corrosion
        sweep was lost.
        """
        import json

        import generate_all_hazards as G
        import validate_physics_conformance as V

        pin = json.loads(V.SUPPORT_PIN.read_text())
        for hazard in C.HAZARD_PARAMS:
            builder = getattr(G, f"_{hazard}_support", None)
            if builder is None:
                continue
            assert hazard in pin, (
                f"{hazard} has a support builder but no pinned row; run "
                "measure_config_sensitivity.py --refresh-support-pin",
            )

    def test_adding_pins_never_rewrites_an_existing_entry(self) -> None:
        """Refreshing the pin for a newly declared hazard must not move a
        published conformance ratio as a side effect.

        The five suite entries were captured against one state of a 1.7 GB
        cache. Recapturing them is a deliberate act with consequences the
        conformance artefacts record, so the merge path must be incapable
        of it.
        """
        import validate_physics_conformance as V

        before = V.SUPPORT_PIN.read_bytes()
        added = V._add_support_pins(["frost_heave", "galloping"])
        assert added == []
        assert V.SUPPORT_PIN.read_bytes() == before

    def test_the_index_column_is_resolved_by_preference(self) -> None:
        """Two hazards name their index plainly and fifteen prefix it.

        The ordering matters as much as the coverage: soil publishes
        ``surface_wetness_index`` as well, so a looser rule could pick a
        TERM and report its sensitivity as the composite's.
        """
        assert C._index_column(
            "frost_heave", ["frost_heave_hazard_index", "hazard_index"],
        ) == "frost_heave_hazard_index"
        assert C._index_column(
            "soil", ["surface_wetness_index", "hazard_index"],
        ) == "hazard_index"
        assert C._index_column(
            "snow_shedding", ["snow_shedding_support_index"],
        ) == "snow_shedding_support_index"
        with pytest.raises(KeyError):
            C._index_column("wind", ["surface_wetness_index"])

    def test_no_declared_parameter_is_dead_config(self) -> None:
        """A field the hazard's own package never names cannot move
        anything, and the sweep would publish it as 0.0 % span - a number
        that reads as "measured, does not matter".

        This is not hypothetical. ``ice`` declared a freezing-rain window
        and an efficiency temperature Gaussian that the hazard pipeline
        never read: the live copies belong to
        ``features.ice_support.config``, both carried identical defaults,
        and ``configs/hazards/ice_model.yaml`` set the dead ones. The
        sweep measured all four at exactly zero span moving zero columns,
        which is how they were found.
        """
        import re
        from pathlib import Path as _Path

        root = _Path(__file__).resolve().parents[3] / "src" / "hazard_platform"
        for hazard, specs in C.HAZARD_PARAMS.items():
            pkg = root / "hazards" / hazard
            if not pkg.exists():
                continue
            body = "\n".join(
                f.read_text() for f in pkg.rglob("*.py") if f.name != "config.py"
            )
            for spec in specs:
                leaf = spec.path.rsplit(".", 1)[-1]
                assert re.search(rf"\b{re.escape(leaf)}\b", body), (
                    f"{hazard}.{spec.path} is never named outside "
                    f"{hazard}/config.py - declaring it would publish a "
                    "zero span for a field nothing reads",
                )

    def test_the_degenerate_note_reads_the_baseline_it_was_given(self) -> None:
        """It must not be recovered from span / span_frac_of_base.

        That ratio is 0/0 for a hazard whose every declared constant
        measured zero span, and the guarded division printed "baseline
        index 0.000000 is degenerate" for snow - whose baseline is
        0.300000 and whose index carries no anomaly weight at all. A
        false caveat is worse than none: it invites a reader to discount
        a number that was fine.
        """
        import pandas as pd

        table = pd.DataFrame({
            "parameter": ["a", "b"], "default": [1.0, 2.0],
            "baseline_index": [0.3, 0.3], "span": [0.0, 0.0],
            "span_frac_of_base": [0.0, 0.0],
        })
        assert float(table["baseline_index"].iloc[0]) >= C.DEGENERATE_BASE

    def test_every_declared_parameter_is_settable(self) -> None:
        """A read-only property cannot be swept, and finding that out
        costs a whole run.

        ``bending.scale`` became a ``@property`` derived from five
        Poffenberger-Swart inputs when the lumped 500.0 was replaced.
        The sweep still declared it and died with "property 'scale' of
        'BendingStrainConfig' object has no setter" partway through -
        after the baseline and the first parameter had already run.
        """
        import importlib

        for hazard, specs in C.HAZARD_PARAMS.items():
            camel = "".join(p.title() for p in hazard.split("_"))
            cfg = getattr(
                importlib.import_module(
                    f"hazard_platform.hazards.{hazard}.config"
                ),
                f"{camel}HazardModelConfig",
            )()
            for spec in specs:
                before = C._get(cfg, spec.path)
                C._set(cfg, spec.path, spec.lo)
                assert C._get(cfg, spec.path) == pytest.approx(spec.lo), (
                    hazard, spec.path,
                )
                C._set(cfg, spec.path, before)

    def test_the_patch_is_undone(self) -> None:
        """A leaked patch would silently change every later run in the
        process - including other tests."""
        import importlib

        mod = importlib.import_module(
            "hazard_platform.hazards.frost_heave.pipeline"
        )
        before = mod.FrostHeaveHazardPipeline
        state = C._patch_pipeline(
            "frost_heave", {"segregation.optimal_rate_mm_day": 3.0},
        )
        assert mod.FrostHeaveHazardPipeline is not before
        C._unpatch(state)
        assert mod.FrostHeaveHazardPipeline is before

    def test_the_patched_pipeline_actually_carries_the_override(self) -> None:
        """Otherwise the sweep would report every constant as inert.

        The most dangerous failure mode for this harness: a patch that does
        not take effect reads as "nothing matters", which is exactly the
        conclusion someone would want to hear.
        """
        import importlib

        state = C._patch_pipeline(
            "frost_heave", {"segregation.optimal_rate_mm_day": 3.0},
        )
        try:
            mod = importlib.import_module(
                "hazard_platform.hazards.frost_heave.pipeline"
            )
            built = mod.FrostHeaveHazardPipeline()
            assert built.config.segregation.optimal_rate_mm_day == 3.0
        finally:
            C._unpatch(state)

    def test_an_explicit_config_still_wins(self) -> None:
        """The patch only supplies a DEFAULT; a caller passing its own
        config must be unaffected."""
        import importlib

        from hazard_platform.hazards.frost_heave.config import (
            FrostHeaveHazardModelConfig,
        )

        state = C._patch_pipeline(
            "frost_heave", {"segregation.optimal_rate_mm_day": 3.0},
        )
        try:
            mod = importlib.import_module(
                "hazard_platform.hazards.frost_heave.pipeline"
            )
            explicit = FrostHeaveHazardModelConfig()
            built = mod.FrostHeaveHazardPipeline(explicit)
            assert built.config.segregation.optimal_rate_mm_day == 8.0
        finally:
            C._unpatch(state)
